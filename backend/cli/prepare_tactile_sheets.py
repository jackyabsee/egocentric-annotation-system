"""Build multi-grid Contact Sheets for T1..T22 from cached 3fps JPEGs + generate tactile manifest."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository, TactileRepository
from app.schema.tactile import TactileStreamRecord
from app.service.tactile import TactileSignalService
from cli.prepare_venue_clip import (
    EMPTY_TILE_BG,
    JPEG_QUALITY,
    SPARSE_FRAME_HEIGHT,
    SPARSE_FRAME_WIDTH,
    SPARSE_SAMPLE_FPS,
    SPARSE_VARIANT_NAME,
    TILE_HEIGHT,
    TILE_WIDTH,
    GridVariantSpec,
    buildSampleSchedule,
    drawTileBorders,
    formatPtsBadge,
    formatSourceVideoRef,
    renderEmptyTile,
    renderStampedImage,
)

logger = logging.getLogger("cli.prepare_tactile_sheets")

LONG_CLIP_THRESHOLD_S = 300.0
EXTRA_LONG_GRID_VARIANTS: tuple[GridVariantSpec, ...] = (
    GridVariantSpec(variant="grid_2x6_0.5fps", rows=2, cols=6, sampleFps=0.5),
    GridVariantSpec(variant="grid_4x6_0.25fps", rows=4, cols=6, sampleFps=0.25),
)
BASE_GRID_VARIANTS: tuple[GridVariantSpec, ...] = (
    GridVariantSpec(variant="grid_2x6_1fps", rows=2, cols=6, sampleFps=1.0),
    GridVariantSpec(variant="grid_2x6_2fps", rows=2, cols=6, sampleFps=2.0),
    GridVariantSpec(variant="grid_5x3_3fps", rows=3, cols=5, sampleFps=3.0),
)


@dataclass(frozen=True)
class SheetBuildTask:
    """Picklable work item for building multi-grid Contact Sheets from cached 3fps frames."""

    clipId: str
    title: str
    sourceUri: str
    sha256: str
    durationSeconds: float
    fpsFraction: str
    width: int
    height: int
    sampledFrames: list[dict[str, Any]]
    dataDirStr: str
    resume: bool


def _findNearestSampledFrame(
    sortedFrames: list[dict[str, Any]],
    frameTimes: list[float],
    targetSec: float,
) -> dict[str, Any]:
    """Return the nearest cached sampled frame metadata entry for targetSec in O(log N)."""
    pos = bisect_left(frameTimes, targetSec)
    if pos == 0:
        return sortedFrames[0]
    if pos >= len(sortedFrames):
        return sortedFrames[-1]
    before = sortedFrames[pos - 1]
    after = sortedFrames[pos]
    if abs(float(before["time_s"]) - targetSec) <= abs(float(after["time_s"]) - targetSec):
        return before
    return after


def buildTactileClipSheetsWorker(task: SheetBuildTask) -> dict[str, Any]:
    """Worker entrypoint: compose Contact Sheets & sparse frames purely from cached JPEGs."""
    t0 = time.perf_counter()
    dataDir = Path(task.dataDirStr).resolve()
    framesSorted = sorted(task.sampledFrames, key=lambda fr: float(fr["time_s"]))
    if not framesSorted:
        raise RuntimeError(f"Clip {task.clipId} has 0 sampled frames in DB")
    frameTimes = [float(fr["time_s"]) for fr in framesSorted]

    sheetsClipDir = dataDir / "assets" / "sheets" / task.clipId
    sheetsClipDir.mkdir(parents=True, exist_ok=True)

    # Simple LRU-of-one for repeated consecutive frame lookups
    lastPathStr: str | None = None
    lastRgb640: np.ndarray | None = None
    lastRgbTile: np.ndarray | None = None

    def loadFrameArrays(relImgPath: str) -> tuple[np.ndarray, np.ndarray]:
        nonlocal lastPathStr, lastRgb640, lastRgbTile
        if relImgPath == lastPathStr and lastRgb640 is not None and lastRgbTile is not None:
            return lastRgb640, lastRgbTile
        diskPath = dataDir / relImgPath
        if not diskPath.is_file():
            raise FileNotFoundError(f"Missing cached frame {diskPath} for {task.clipId}")
        with Image.open(diskPath) as im:
            rgbIm = im.convert("RGB")
            if rgbIm.size != (SPARSE_FRAME_WIDTH, SPARSE_FRAME_HEIGHT):
                rgbIm = rgbIm.resize(
                    (SPARSE_FRAME_WIDTH, SPARSE_FRAME_HEIGHT),
                    Image.Resampling.BILINEAR,
                )
            arr640 = np.asarray(rgbIm, dtype=np.uint8)
            tileIm = rgbIm.resize((TILE_WIDTH, TILE_HEIGHT), Image.Resampling.BILINEAR)
            arrTile = np.asarray(tileIm, dtype=np.uint8)
        lastPathStr = relImgPath
        lastRgb640 = arr640
        lastRgbTile = arrTile
        return arr640, arrTile

    dur = float(task.durationSeconds)
    eofLabel = f"END OF CLIP ({dur:.1f}s)"
    emptyTile = renderEmptyTile(eofLabel)
    sourceVideoRef = formatSourceVideoRef(Path(task.sourceUri))

    variants = list(BASE_GRID_VARIANTS)
    if dur > LONG_CLIP_THRESHOLD_S:
        variants.extend(EXTRA_LONG_GRID_VARIANTS)

    sheetDirsSummary: dict[str, Any] = {
        "sheets_root": f"egocentric-annotation-system/data/assets/sheets/{task.clipId}",
        "content-driven_640x360": f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/content-driven_640x360",
    }
    variantCounts: dict[str, int] = {}

    # 1. Build Contact-Sheet grid variants
    for spec in variants:
        variantDir = sheetsClipDir / spec.variant
        manifestPath = variantDir / "manifest.json"
        if task.resume and manifestPath.is_file():
            existingManifest = json.loads(manifestPath.read_text(encoding="utf-8"))
            count = int(existingManifest.get("sheet_count") or 0)
            if count > 0 and (variantDir / "sheet_000.jpg").is_file():
                sheetDirsSummary[spec.variant] = (
                    f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/{spec.variant}"
                )
                variantCounts[spec.variant] = count
                continue

        variantDir.mkdir(parents=True, exist_ok=True)
        timestamps = buildSampleSchedule(dur, spec.sampleFps)
        tilesPerSheet = spec.rows * spec.cols
        sheetSpanSec = tilesPerSheet / spec.sampleFps
        numSheets = max(1, math.ceil(len(timestamps) / tilesPerSheet)) if timestamps else 0
        sheetW = spec.cols * TILE_WIDTH
        sheetH = spec.rows * TILE_HEIGHT

        sheetsMeta: list[dict[str, Any]] = []
        for sIdx in range(numSheets):
            chunkTs = timestamps[sIdx * tilesPerSheet : (sIdx + 1) * tilesPerSheet]
            canvas = Image.new("RGB", (sheetW, sheetH), color=EMPTY_TILE_BG)
            tileRecords: list[dict[str, Any]] = []
            frameIndices: list[int] = []
            roundedTs: list[float] = []

            for slot in range(tilesPerSheet):
                r = slot // spec.cols
                c = slot % spec.cols
                px = c * TILE_WIDTH
                py = r * TILE_HEIGHT
                if slot < len(chunkTs):
                    tKey = chunkTs[slot]
                    fr = _findNearestSampledFrame(framesSorted, frameTimes, tKey)
                    imgRel = str(fr.get("image") or fr.get("image_path") or "")
                    _, tileArr = loadFrameArrays(imgRel)
                    badge = formatPtsBadge(tKey, decimals=1)
                    canvas.paste(renderStampedImage(tileArr, badge, fontSize=14), (px, py))

                    tRound = round(tKey, 3)
                    fIdx = int(fr["frame_index"])
                    roundedTs.append(tRound)
                    frameIndices.append(fIdx)
                    tileRecords.append(
                        {
                            "slot": slot,
                            "row": r,
                            "col": c,
                            "timestamp_s": tRound,
                            "frame_index": fIdx,
                            "source_pts_s": round(float(fr.get("source_pts_s", fr["time_s"])), 3),
                            "badge": badge,
                        }
                    )
                else:
                    canvas.paste(emptyTile, (px, py))

            drawTileBorders(canvas, rows=spec.rows, cols=spec.cols)
            fname = f"sheet_{sIdx:03d}.jpg"
            canvas.save(variantDir / fname, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            sheetsMeta.append(
                {
                    "sheet_index": sIdx,
                    "filename": fname,
                    "start_s": round(sIdx * sheetSpanSec, 3),
                    "end_s": round(min((sIdx + 1) * sheetSpanSec, dur), 3),
                    "first_tile_s": roundedTs[0] if roundedTs else 0.0,
                    "last_tile_s": roundedTs[-1] if roundedTs else 0.0,
                    "tile_timestamps": roundedTs,
                    "frame_indices": frameIndices,
                    "tiles": tileRecords,
                }
            )

        manifest = {
            "clip_id": task.clipId,
            "source_video": sourceVideoRef,
            "frame_source": "assets/frames cached 3fps JPEGs (zero-redecode)",
            "video_fps": task.fpsFraction,
            "video_duration_s": round(dur, 3),
            "variant": spec.variant,
            "rows": spec.rows,
            "cols": spec.cols,
            "tiles_per_sheet": tilesPerSheet,
            "tile_width": TILE_WIDTH,
            "tile_height": TILE_HEIGHT,
            "sheet_width": sheetW,
            "sheet_height": sheetH,
            "jpeg_quality": JPEG_QUALITY,
            "sample_fps": spec.sampleFps,
            "step_s": round(1.0 / spec.sampleFps, 6),
            "sheet_span_s": round(sheetSpanSec, 3),
            "window_start_s": 0.0,
            "window_end_s": round(dur, 3),
            "sheet_count": len(sheetsMeta),
            "sheets": sheetsMeta,
        }
        manifestPath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        sheetDirsSummary[spec.variant] = (
            f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/{spec.variant}"
        )
        variantCounts[spec.variant] = len(sheetsMeta)

    # 2. Build raw_frames_sparse (0.15 fps stamped 640x360)
    sparseDir = sheetsClipDir / SPARSE_VARIANT_NAME
    sparseManifestPath = sparseDir / "manifest.json"
    if task.resume and sparseManifestPath.is_file() and (sparseDir / "frame_0000.jpg").is_file():
        sm = json.loads(sparseManifestPath.read_text(encoding="utf-8"))
        variantCounts[SPARSE_VARIANT_NAME] = int(sm.get("frame_count") or 0)
        sheetDirsSummary[SPARSE_VARIANT_NAME] = (
            f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/{SPARSE_VARIANT_NAME}"
        )
    else:
        sparseDir.mkdir(parents=True, exist_ok=True)
        sparseTimestamps = buildSampleSchedule(dur, SPARSE_SAMPLE_FPS)
        sparseRecords: list[dict[str, Any]] = []
        for sIdx, tKey in enumerate(sparseTimestamps):
            fr = _findNearestSampledFrame(framesSorted, frameTimes, tKey)
            imgRel = str(fr.get("image") or fr.get("image_path") or "")
            arr640, _ = loadFrameArrays(imgRel)
            badge = formatPtsBadge(tKey, decimals=1)
            stamped = renderStampedImage(arr640, badge, fontSize=18)
            fname = f"frame_{sIdx:04d}.jpg"
            stamped.save(sparseDir / fname, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            sparseRecords.append(
                {
                    "sample_index": sIdx,
                    "filename": fname,
                    "timestamp_s": round(tKey, 3),
                    "frame_index": int(fr["frame_index"]),
                    "source_pts_s": round(float(fr.get("source_pts_s", fr["time_s"])), 3),
                    "badge": badge,
                }
            )
        sparseManifest = {
            "clip_id": task.clipId,
            "source_video": sourceVideoRef,
            "frame_source": "assets/frames cached 3fps JPEGs (zero-redecode)",
            "video_fps": task.fpsFraction,
            "video_duration_s": round(dur, 3),
            "variant": SPARSE_VARIANT_NAME,
            "rows": 1,
            "cols": 1,
            "tiles_per_sheet": 1,
            "frame_width": SPARSE_FRAME_WIDTH,
            "frame_height": SPARSE_FRAME_HEIGHT,
            "jpeg_quality": JPEG_QUALITY,
            "sample_fps": SPARSE_SAMPLE_FPS,
            "step_s": round(1.0 / SPARSE_SAMPLE_FPS, 6),
            "window_start_s": 0.0,
            "window_end_s": round(dur, 3),
            "frame_count": len(sparseRecords),
            "frames": sparseRecords,
        }
        sparseManifestPath.write_text(json.dumps(sparseManifest, indent=2), encoding="utf-8")
        variantCounts[SPARSE_VARIANT_NAME] = len(sparseRecords)
        sheetDirsSummary[SPARSE_VARIANT_NAME] = (
            f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/{SPARSE_VARIANT_NAME}"
        )

    # 3. Build venue_overview_2x4.jpg
    overviewPath = sheetsClipDir / "venue_overview_2x4.jpg"
    if not (task.resume and overviewPath.is_file()):
        overviewTs = [
            round(min(max(0.0, dur - 0.05), (i + 0.5) * dur / 8.0), 3)
            for i in range(8)
        ]
        ovCanvas = Image.new("RGB", (4 * TILE_WIDTH, 2 * TILE_HEIGHT), color=EMPTY_TILE_BG)
        for slot, tOv in enumerate(overviewTs):
            r, c = slot // 4, slot % 4
            px, py = c * TILE_WIDTH, r * TILE_HEIGHT
            fr = _findNearestSampledFrame(framesSorted, frameTimes, tOv)
            imgRel = str(fr.get("image") or fr.get("image_path") or "")
            _, tileArr = loadFrameArrays(imgRel)
            badge = formatPtsBadge(tOv, decimals=1)
            ovCanvas.paste(renderStampedImage(tileArr, badge, fontSize=14), (px, py))
        drawTileBorders(ovCanvas, rows=2, cols=4)
        ovCanvas.save(overviewPath, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    sheetDirsSummary["venue_overview_2x4"] = (
        f"egocentric-annotation-system/data/assets/sheets/{task.clipId}/venue_overview_2x4.jpg"
    )

    return {
        "clip_id": task.clipId,
        "sheet_dirs": sheetDirsSummary,
        "variant_counts": variantCounts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _summarizeMinuteWindows(
    bouts: list[dict[str, Any]],
    durationSeconds: float,
) -> list[dict[str, Any]]:
    """Aggregate filtered contact bouts into 60s window summaries for long recordings."""
    numMinutes = max(1, math.ceil(durationSeconds / 60.0))
    windows: list[dict[str, Any]] = []
    for m in range(numMinutes):
        wStart = m * 60.0
        wEnd = min(durationSeconds, (m + 1) * 60.0)
        inWin = [b for b in bouts if b["end_s"] > wStart and b["start_s"] < wEnd]
        if not inWin:
            continue
        handsCount: dict[str, int] = {"left": 0, "right": 0, "both": 0}
        for b in inWin:
            h = str(b.get("hand", "unknown"))
            if h in handsCount:
                handsCount[h] += 1
        topPeak = max(float(b["peak_adc"]) for b in inWin)
        windows.append(
            {
                "window": f"[{wStart:.0f}s, {wEnd:.0f}s)",
                "bout_count": len(inWin),
                "hands": handsCount,
                "max_peak_adc": round(topPeak, 1),
            }
        )
    return windows


def _loadMetaForClip(tactileLogsDir: Path, clipId: str) -> dict[str, Any]:
    """Load renamed T01_*_meta.json or legacy T1_*_meta.json for clipId."""
    num = int(clipId[1:])
    candidates = sorted(tactileLogsDir.glob(f"T{num:02d}_*_meta.json"))
    if not candidates:
        candidates = sorted(tactileLogsDir.glob(f"{clipId}_*_meta.json"))
    if not candidates:
        return {}
    return json.loads(candidates[0].read_text(encoding="utf-8"))


def buildManifest(
    dataDir: Path,
    sheetBuildMap: dict[str, dict[str, Any]],
    outManifestPath: Path,
) -> dict[str, Any]:
    """Assemble tactile_22clips_manifest.json from SQLite DB, _meta.json, and sheet summaries."""
    dbPath = dataDir / "annotations.sqlite3"
    tactileLogsDir = dataDir / "tactile_logs"

    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        tacRepo = TactileRepository(session)
        tacService = TactileSignalService(clipRepo, tacRepo)

        tClips = sorted(
            [c for c in clipRepo.listAllClips() if c.clipId.startswith("T") and c.clipId[1:].isdigit()],
            key=lambda c: int(c.clipId[1:]),
        )

        envDist: dict[str, int] = {}
        manifestClips: list[dict[str, Any]] = []
        for clip in tClips:
            meta = _loadMetaForClip(tactileLogsDir, clip.clipId)
            envObj = meta.get("environment") or {}
            envName = str(envObj.get("environment") or "Unknown").strip()
            envDist[envName] = envDist.get(envName, 0) + 1

            segTasks = meta.get("segment_tasks") or []
            scenes: list[str] = []
            compactTasks: list[dict[str, Any]] = []
            for st in segTasks:
                if not isinstance(st, dict):
                    continue
                sc = str(st.get("scene") or "").strip()
                if sc and sc not in scenes:
                    scenes.append(sc)
                compactTasks.append(
                    {
                        "ref": st.get("ref"),
                        "task_name": st.get("task_name"),
                        "start_sec": st.get("start_sec"),
                        "end_sec": st.get("end_sec"),
                        "scene": st.get("scene"),
                        "use_tool": st.get("use_tool"),
                        "task_description": st.get("task_description"),
                    }
                )

            stream: TactileStreamRecord | None = tacRepo.getTactileStreamByClipId(clip.clipId)
            if stream is None:
                raise RuntimeError(f"Missing tactile_streams row for {clip.clipId}")

            allFilteredBouts = [
                {
                    "hand": b.hand,
                    "start_s": round(b.startSeconds, 3),
                    "end_s": round(b.endSeconds, 3),
                    "peak_adc": round(b.peakAdc, 1),
                    "confidence": round(b.meanConfidence, 3),
                    "dominant_taxel": b.dominantTaxel,
                }
                for b in stream.filteredContactBouts
            ]
            if len(allFilteredBouts) <= 180:
                exportBouts = allFilteredBouts
            else:
                salient = [
                    b
                    for b in allFilteredBouts
                    if b["peak_adc"] >= 600.0 or (b["end_s"] - b["start_s"]) >= 0.3
                ]
                exportBouts = salient[:200] if salient else allFilteredBouts[:200]

            promptText, _ = tacService.buildPromptConditioningText(
                clipId=clip.clipId,
                windowStartSec=0.0,
                windowEndSec=clip.durationSeconds,
                tactileMode="filtered",
            )

            fpsNum, fpsDen = (int(x) for x in clip.fpsFraction.split("/"))
            fpsVal = round(fpsNum / max(1, fpsDen), 3)
            sInfo = sheetBuildMap[clip.clipId]

            manifestClips.append(
                {
                    "clip_id": clip.clipId,
                    "source_video": formatSourceVideoRef(Path(clip.sourceUri)),
                    "sha256": clip.sha256,
                    "title": clip.title,
                    "duration_s": clip.durationSeconds,
                    "fps": fpsVal,
                    "fps_fraction": clip.fpsFraction,
                    "width": clip.width,
                    "height": clip.height,
                    "date": meta.get("date"),
                    "device_display_name": meta.get("display_name"),
                    "environment": envName,
                    "scenes": scenes,
                    "cybercap_segment_tasks": compactTasks,
                    "sheet_dirs": sInfo["sheet_dirs"],
                    "sheet_counts": sInfo["variant_counts"],
                    "tactile_source_label": stream.sourceLabel,
                    "tactile_sample_rate_hz": stream.sampleRateHz,
                    "tactile_samples": stream.diagnostics.totalSamples,
                    "tactile_diagnostics": stream.diagnostics.model_dump(by_alias=True),
                    "filtered_tactile_bouts_total_count": len(allFilteredBouts),
                    "filtered_tactile_minute_summary": _summarizeMinuteWindows(
                        allFilteredBouts, clip.durationSeconds
                    ),
                    "filtered_tactile_bouts": exportBouts,
                    "filtered_tactile_prompt": promptText,
                }
            )
    finally:
        session.close()

    manifestObj = {
        "clip_count": len(manifestClips),
        "environment_distribution": envDist,
        "clips": manifestClips,
    }
    outManifestPath.parent.mkdir(parents=True, exist_ok=True)
    outManifestPath.write_text(
        json.dumps(manifestObj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s (%d clips)", outManifestPath, len(manifestClips))
    return manifestObj


def runCli(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Build multi-grid Contact Sheets and tactile manifest for T1..T22."
    )
    parser.add_argument("--data-dir", type=Path, default=BACKEND_ROOT.parent / "data")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    dataDir = args.data_dir.resolve()
    dbPath = dataDir / "annotations.sqlite3"
    conn = sqlite3.connect(str(dbPath))
    try:
        rows = conn.execute(
            """
            SELECT clip_id, title, source_uri, sha256, duration_s, fps_fraction, width, height, sampled_frames_json
            FROM clips
            WHERE clip_id LIKE 'T%'
            ORDER BY CAST(substr(clip_id, 2) AS INT)
            """
        ).fetchall()
    finally:
        conn.close()

    tasks = [
        SheetBuildTask(
            clipId=r[0],
            title=r[1],
            sourceUri=r[2],
            sha256=r[3],
            durationSeconds=float(r[4]),
            fpsFraction=r[5],
            width=int(r[6]),
            height=int(r[7]),
            sampledFrames=json.loads(r[8]),
            dataDirStr=str(dataDir),
            resume=bool(args.resume),
        )
        for r in rows
    ]
    logger.info("Building multi-grid Contact Sheets for %d T-clips (workers=%d)", len(tasks), args.workers)

    resultsByClip: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as executor:
        futMap = {executor.submit(buildTactileClipSheetsWorker, t): t.clipId for t in tasks}
        for fut in as_completed(futMap):
            cid = futMap[fut]
            res = fut.result()
            resultsByClip[cid] = res
            logger.info("[%s] sheets=%s (%.2fs)", cid, res["variant_counts"], res["elapsed_s"])

    outManifestPath = dataDir / "exports" / "tactile_22clips_manifest.json"
    buildManifest(dataDir=dataDir, sheetBuildMap=resultsByClip, outManifestPath=outManifestPath)
    return 0


if __name__ == "__main__":
    raise SystemExit(runCli())
