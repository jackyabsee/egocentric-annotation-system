"""Export a serverless static demo bundle (videos, contact sheets, frames, tactile, and benchmarks) for GitHub Pages."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Iterable

import imageio_ffmpeg
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.annotations import ClipRecord, EvidenceFrameRef, SampledFrameMeta
from app.schema.benchmarks import LabelMatchMode
from app.service.benchmark import BenchmarkEvaluationService
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.export_static_demo")

DATA_ROOT = BACKEND_ROOT.parent / "data"
DEFAULT_OUTPUT_DIR = BACKEND_ROOT.parent / "frontend" / "public" / "demo-data"
DEFAULT_SHOWCASE_CLIPS: tuple[str, ...] = ("S1", "S12", "S16", "T3", "T7", "T15")
MATCH_MODES: tuple[LabelMatchMode, ...] = (
    "llm_judge",
    "verb_or_token",
    "strict_verb_hand",
    "temporal_structure_only",
)
MAX_SINGLE_FILE_BYTES = 25 * 1024 * 1024  # Strict <25 MB GitHub safety ceiling


def selectEvenIndices(totalCount: int, maxCount: int) -> list[int]:
    """Select up to maxCount evenly spaced indices preserving start and end anchors."""
    if totalCount <= 0 or maxCount <= 0:
        return []
    if totalCount <= maxCount:
        return list(range(totalCount))
    if maxCount == 1:
        return [0]
    chosen: list[int] = []
    seen: set[int] = set()
    for step in range(maxCount):
        idx = round(step * (totalCount - 1) / (maxCount - 1))
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def sanitizeSuiteDisplayName(name: str) -> str:
    """Replace raw platform branding with neutral descriptive terms in exported JSON."""
    cleaned = name.replace("Lark ", "Multi-Venue ").replace("CyberCap ", "Real Hardware ")
    return cleaned


def resolveLocalAssetPath(rawRelPath: str) -> Path | None:
    """Resolve an assets/... relative path under backend/data."""
    normalized = rawRelPath.replace("\\", "/").lstrip("/")
    if not normalized:
        return None
    for candidate in (DATA_ROOT / normalized, DATA_ROOT / "assets" / normalized):
        if candidate.is_file():
            return candidate
    return None


def transcodeWebMp4(
    ffmpegExe: str,
    srcVideo: Path,
    destVideo: Path,
    durationSeconds: float,
) -> float:
    """Transcode source video into a compact faststart H.264 MP4 strictly under 25 MB."""
    destVideo.parent.mkdir(parents=True, exist_ok=True)
    if not srcVideo.is_file():
        raise FileNotFoundError(f"Source video missing for transcode: {srcVideo}")

    if durationSeconds > 600.0:
        profiles = [
            ("480", "10", "32"),
            ("426", "8", "34"),
            ("384", "6", "35"),
        ]
    else:
        profiles = [
            ("640", "15", "29"),
            ("480", "12", "31"),
        ]

    maxrateKbps = min(700, max(120, int(14 * 8192 / max(1.0, durationSeconds))))

    for scaleWidth, fps, crf in profiles:
        cmd = [
            ffmpegExe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(srcVideo),
            "-t",
            f"{durationSeconds:.3f}",
            "-vf",
            f"fps={fps},scale={scaleWidth}:-2:flags=bilinear",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            crf,
            "-maxrate",
            f"{maxrateKbps}k",
            "-bufsize",
            f"{maxrateKbps * 2}k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(destVideo),
        ]
        subprocess.run(cmd, check=True)
        sizeBytes = destVideo.stat().st_size
        sizeMb = sizeBytes / (1024 * 1024)
        logger.info(
            "Transcoded %s (scale=%s, fps=%s, crf=%s) -> %.2f MB",
            destVideo.name,
            scaleWidth,
            fps,
            crf,
            sizeMb,
        )
        if sizeBytes > 0 and sizeBytes <= 20 * 1024 * 1024:
            return sizeMb
        if sizeBytes < MAX_SINGLE_FILE_BYTES and profiles.index((scaleWidth, fps, crf)) == len(profiles) - 1:
            return sizeMb

    sizeBytes = destVideo.stat().st_size
    if sizeBytes >= MAX_SINGLE_FILE_BYTES or sizeBytes == 0:
        raise RuntimeError(
            f"Transcoded video {destVideo} size {sizeBytes} bytes violates (0, 25 MB) constraint"
        )
    return sizeBytes / (1024 * 1024)


def resizeAndSaveJpeg(srcPath: Path, destPath: Path, maxWidth: int, quality: int) -> None:
    """Re-encode an image to a compact RGB JPEG constrained to maxWidth."""
    destPath.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(srcPath) as img:
        rgb = img.convert("RGB")
        if rgb.width > maxWidth:
            newHeight = max(1, round(rgb.height * (maxWidth / rgb.width)))
            rgb = rgb.resize((maxWidth, newHeight), Image.Resampling.LANCZOS)
        rgb.save(destPath, format="JPEG", quality=quality, optimize=True)


def nearestBundledFramePath(
    timeSeconds: float,
    sortedTimes: list[float],
    sortedFramePaths: list[str],
    fallbackPath: str,
) -> str:
    """Find the bundled frame path closest in timestamp using binary search."""
    if not sortedTimes:
        return fallbackPath
    pos = bisect_left(sortedTimes, timeSeconds)
    if pos == 0:
        return sortedFramePaths[0]
    if pos >= len(sortedTimes):
        return sortedFramePaths[-1]
    beforeDiff = abs(timeSeconds - sortedTimes[pos - 1])
    afterDiff = abs(sortedTimes[pos] - timeSeconds)
    return sortedFramePaths[pos - 1] if beforeDiff <= afterDiff else sortedFramePaths[pos]


def remapEvidenceFrameList(
    frames: Iterable[EvidenceFrameRef],
    sortedTimes: list[float],
    sortedFramePaths: list[str],
    fallbackPath: str,
) -> list[dict[str, object]]:
    """Convert EvidenceFrameRef items to dicts pointing at bundled demo-data frame assets."""
    out: list[dict[str, object]] = []
    for fr in frames:
        d = fr.model_dump(mode="json", by_alias=True)
        d["image"] = nearestBundledFramePath(
            float(d.get("time_s", 0.0)),
            sortedTimes,
            sortedFramePaths,
            fallbackPath,
        )
        out.append(d)
    return out


def exportClipAssetsAndRewriteRecord(
    clip: ClipRecord,
    outputDir: Path,
    ffmpegExe: str,
    maxSheets: int,
    maxFrames: int,
    skipVideos: bool,
) -> dict[str, object]:
    """Bundle compressed media for one clip and return its rewritten JSON dict."""
    cid = clip.clipId
    videoOut = outputDir / "videos" / f"{cid}.mp4"
    if skipVideos and videoOut.is_file() and videoOut.stat().st_size > 0:
        logger.info("Skipping transcode for %s (existing %.2f MB)", cid, videoOut.stat().st_size / 1048576)
    else:
        transcodeWebMp4(
            ffmpegExe=ffmpegExe,
            srcVideo=Path(clip.sourceUri),
            destVideo=videoOut,
            durationSeconds=clip.durationSeconds,
        )

    # Bundle up to maxFrames sampled frames
    validFrames: list[tuple[SampledFrameMeta, Path]] = []
    for fr in clip.sampledFrames:
        resolved = resolveLocalAssetPath(fr.imagePath)
        if resolved is not None:
            validFrames.append((fr, resolved))

    chosenFrameIndices = selectEvenIndices(len(validFrames), maxFrames)
    bundledFrames: list[dict[str, object]] = []
    for idx in chosenFrameIndices:
        frMeta, srcImg = validFrames[idx]
        relDemoImg = f"demo-data/frames/{cid}/f_{frMeta.frameIndex:06d}.jpg"
        resizeAndSaveJpeg(srcImg, outputDir / "frames" / cid / f"f_{frMeta.frameIndex:06d}.jpg", maxWidth=480, quality=75)
        item = frMeta.model_dump(mode="json", by_alias=True)
        item["image"] = relDemoImg
        bundledFrames.append(item)

    bundledFrames.sort(key=lambda x: float(x.get("time_s", 0.0)))
    sortedTimes = [float(x.get("time_s", 0.0)) for x in bundledFrames]
    sortedFramePaths = [str(x.get("image", "")) for x in bundledFrames]

    # Bundle up to maxSheets Contact Sheets
    validSheets = []
    for sh in clip.contactSheets:
        resolved = resolveLocalAssetPath(sh.imagePath)
        if resolved is not None:
            validSheets.append((sh, resolved))

    chosenSheetIndices = selectEvenIndices(len(validSheets), maxSheets)
    bundledSheets: list[dict[str, object]] = []
    firstSheetPath = ""
    for idx in chosenSheetIndices:
        shMeta, srcSheet = validSheets[idx]
        relSheetImg = f"demo-data/sheets/{cid}/sheet_{shMeta.sheetIndex:04d}.jpg"
        resizeAndSaveJpeg(
            srcSheet,
            outputDir / "sheets" / cid / f"sheet_{shMeta.sheetIndex:04d}.jpg",
            maxWidth=1280,
            quality=78,
        )
        if not firstSheetPath:
            firstSheetPath = relSheetImg
        shDict = shMeta.model_dump(mode="json", by_alias=True)
        shDict["image"] = relSheetImg
        shDict["tile_frames"] = remapEvidenceFrameList(
            shMeta.tileFrames,
            sortedTimes,
            sortedFramePaths,
            firstSheetPath,
        )
        bundledSheets.append(shDict)

    fallbackThumb = sortedFramePaths[0] if sortedFramePaths else firstSheetPath

    # Serialize full ClipRecord and sanitize all image & source fields
    clipDict = clip.model_dump(mode="json", by_alias=True)
    clipDict["source"] = f"demo-data/videos/{cid}.mp4"
    clipDict["sampled_frames"] = bundledFrames
    clipDict["contact_sheets"] = bundledSheets

    for run in clipDict.get("runs", []):
        for laneKey in ("subtasks", "actions"):
            for seg in run.get(laneKey, []):
                seg["evidence_frames"] = [
                    {
                        **fr,
                        "image": nearestBundledFramePath(
                            float(fr.get("time_s", 0.0)),
                            sortedTimes,
                            sortedFramePaths,
                            fallbackThumb,
                        ),
                    }
                    for fr in seg.get("evidence_frames", [])
                ]
                for bKey in ("start_boundary", "end_boundary"):
                    bnd = seg.get(bKey)
                    if isinstance(bnd, dict):
                        bnd["evidence_frames"] = [
                            {
                                **fr,
                                "image": nearestBundledFramePath(
                                    float(fr.get("time_s", 0.0)),
                                    sortedTimes,
                                    sortedFramePaths,
                                    fallbackThumb,
                                ),
                            }
                            for fr in bnd.get("evidence_frames", [])
                        ]

    return clipDict


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI arguments for static demo bundle export."""
    parser = argparse.ArgumentParser(
        description="Export compressed showcase clips, benchmarks, and tactile data for static GitHub Pages deployment."
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=list(DEFAULT_SHOWCASE_CLIPS),
        help="Clip IDs to bundle (default: S1 S12 S16 T3 T7 T15).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Target demo-data output folder (default: frontend/public/demo-data).",
    )
    parser.add_argument(
        "--max-sheets",
        type=int,
        default=12,
        help="Maximum evenly spaced Contact Sheets per clip (default: 12).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=36,
        help="Maximum evenly spaced Sampled Frames per clip (default: 36).",
    )
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Reuse existing transcoded MP4s in output-dir/videos when present.",
    )
    return parser


def writeMinifiedJson(path: Path, payload: object) -> None:
    """Serialize payload as compact UTF-8 JSON without local disk bloat."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def runCli(argv: list[str] | None = None) -> int:
    """Execute full static showcase bundle generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)
    outputDir = args.output_dir.resolve()

    if not args.skip_videos and outputDir.exists():
        shutil.rmtree(outputDir)
    outputDir.mkdir(parents=True, exist_ok=True)

    ffmpegExe = imageio_ffmpeg.get_ffmpeg_exe()
    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        tactileRepo = TactileRepository(session)
        benchRepo = BenchmarkRepository(session)
        tactileService = TactileSignalService(clipRepository=clipRepo, tactileRepository=tactileRepo)
        benchService = BenchmarkEvaluationService(clipRepository=clipRepo, benchmarkRepository=benchRepo)

        # 1. Clips + Videos + Sheets + Sampled Frames
        exportedClips: list[dict[str, object]] = []
        tactileClipIds: list[str] = []
        for cid in args.clips:
            clip = clipRepo.getClipById(cid)
            if clip is None:
                raise KeyError(f"Showcase clip '{cid}' not found in SQLite database.")
            rewritten = exportClipAssetsAndRewriteRecord(
                clip=clip,
                outputDir=outputDir,
                ffmpegExe=ffmpegExe,
                maxSheets=args.max_sheets,
                maxFrames=args.max_frames,
                skipVideos=args.skip_videos,
            )
            exportedClips.append(rewritten)

            # 2. Tactile stream (2x11, 600 samples)
            stream = tactileService.getStreamForClip(clipId=cid, maxSamples=600)
            if stream is not None:
                writeMinifiedJson(
                    outputDir / "tactile" / f"{cid}.json",
                    stream.model_dump(mode="json", by_alias=True),
                )
                tactileClipIds.append(cid)

        writeMinifiedJson(outputDir / "clips.json", exportedClips)

        # 3. Saved Benchmark Suites (sanitized display names)
        savedSuites = benchService.listSavedSuites()
        suitePayloads: list[dict[str, object]] = []
        for suite in savedSuites:
            sDict = suite.model_dump(mode="json", by_alias=True)
            sDict["suite_name"] = sanitizeSuiteDisplayName(str(sDict.get("suite_name", "")))
            sDict["summary_notes"] = [
                sanitizeSuiteDisplayName(str(note)) for note in sDict.get("summary_notes", [])
            ]
            suitePayloads.append(sDict)
        writeMinifiedJson(outputDir / "benchmarks" / "suites.json", suitePayloads)

        # 4. Precomputed Live Benchmarks & Scene Generalization across all 4 LabelMatchMode options
        for cid in args.clips:
            for mode in MATCH_MODES:
                liveReport = benchService.evaluateClipRunsLive(clipId=cid, matchMode=mode)
                writeMinifiedJson(
                    outputDir / "benchmarks" / "live" / f"{cid}_{mode}.json",
                    liveReport.model_dump(mode="json", by_alias=True),
                )
                sceneReport = benchService.evaluateSceneGeneralization(clipId=cid, matchMode=mode)
                writeMinifiedJson(
                    outputDir / "benchmarks" / "scene" / f"{cid}_{mode}.json",
                    sceneReport.model_dump(mode="json", by_alias=True),
                )

        # 5. Bundle verification & manifest
        allFiles = [p for p in outputDir.rglob("*") if p.is_file()]
        totalBytes = sum(p.stat().st_size for p in allFiles)
        maxFile = max(allFiles, key=lambda p: p.stat().st_size)
        maxFileBytes = maxFile.stat().st_size

        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "showcase_clips": list(args.clips),
            "tactile_clips": tactileClipIds,
            "saved_suite_count": len(suitePayloads),
            "match_modes": list(MATCH_MODES),
            "file_count": len(allFiles) + 1,
            "total_mb": round(totalBytes / (1024 * 1024), 2),
            "max_single_file": maxFile.relative_to(outputDir).as_posix(),
            "max_single_file_mb": round(maxFileBytes / (1024 * 1024), 2),
        }
        writeMinifiedJson(outputDir / "manifest.json", manifest)

        print("=== STATIC DEMO EXPORT SUMMARY ===")
        print(f"Output Dir       : {outputDir}")
        print(f"Showcase Clips   : {manifest['showcase_clips']} (tactile={tactileClipIds})")
        print(f"Saved Suites     : {manifest['saved_suite_count']}")
        print(f"Total Files      : {manifest['file_count']}")
        print(f"Total Bundle Size: {manifest['total_mb']:.2f} MB")
        print(f"Largest File     : {manifest['max_single_file']} ({manifest['max_single_file_mb']:.2f} MB)")

        if maxFileBytes >= MAX_SINGLE_FILE_BYTES:
            logger.error("Largest file exceeds 25 MB GitHub ceiling: %s", maxFile)
            return 2
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
