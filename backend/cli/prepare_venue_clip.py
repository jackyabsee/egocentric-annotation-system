"""Standalone CLI for venue clip ingestion, multi-grid Contact-Sheet building, tactile sync, and burst extraction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository, TactileRepository
from app.schema.annotations import (
    ClipRecord,
    ContactSheetItem,
    EvidenceFrameRef,
    SampledFrameMeta,
    SamplingSummary,
)
from app.schema.tactile import TactileStreamRecord
from app.service.ingestion import (
    DEFAULT_JPEG_QUALITY as INGEST_JPEG_QUALITY,
    ContactSheetBuilder,
    VideoIngestionService,
)
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.prepare_venue_clip")

TILE_WIDTH = 320
TILE_HEIGHT = 200
SPARSE_FRAME_WIDTH = 640
SPARSE_FRAME_HEIGHT = 360
JPEG_QUALITY = 88

BORDER_COLOR = (45, 58, 78)
EMPTY_TILE_BG = (15, 23, 42)
BADGE_BG = (10, 15, 26)
BADGE_OUTLINE = (56, 72, 96)
BADGE_TEXT = (255, 255, 255)
EOF_TEXT_COLOR = (100, 116, 139)

SPARSE_VARIANT_NAME = "raw_frames_sparse"
SPARSE_SAMPLE_FPS = 0.15
DEFAULT_MAX_DURATION_S = 180.0
OVERVIEW_TIMESTAMPS_180S: tuple[float, ...] = (
    5.0,
    28.0,
    52.0,
    76.0,
    100.0,
    124.0,
    148.0,
    172.0,
)
PROTECTED_CLIP_IDS: frozenset[str] = frozenset({"S1"})


@dataclass(frozen=True)
class GridVariantSpec:
    """Layout and sampling definition for one PTS-badged Contact-Sheet variant."""

    variant: str
    rows: int
    cols: int
    sampleFps: float


STANDARD_GRID_VARIANTS: tuple[GridVariantSpec, ...] = (
    GridVariantSpec(variant="grid_2x6_1fps", rows=2, cols=6, sampleFps=1.0),
    GridVariantSpec(variant="grid_2x6_2fps", rows=2, cols=6, sampleFps=2.0),
    GridVariantSpec(variant="grid_5x3_3fps", rows=3, cols=5, sampleFps=3.0),
)


@dataclass
class DecodedFrameSample:
    """Decoded BGR frame metadata retained transiently during sequential video pass."""

    frameIndex: int
    ptsSeconds: float
    bgrFrame: np.ndarray | None


@dataclass
class PendingSheetJob:
    """Scheduled Contact-Sheet or boundary strip waiting on decoded tiles."""

    sheetIndex: int
    filename: str
    startSeconds: float
    endSeconds: float
    tileTimestamps: list[float]
    extraMeta: dict[str, Any]


@dataclass(frozen=True)
class BatchClipTask:
    """Picklable work item for ProcessPoolExecutor parallel clip asset extraction."""

    clipIndex: int
    clipId: str
    videoPathStr: str
    title: str | None
    artifactsRootDirStr: str
    maxDurationSeconds: float | None
    existingShaByClipId: dict[str, str]
    resume: bool = True


class GridSheetAccumulator:
    """Streams Contact Sheets to disk as soon as all constituent frames are decoded."""

    def __init__(
        self,
        spec: GridVariantSpec,
        outDir: Path,
        pendingSheets: list[PendingSheetJob],
        emptyTileLabel: str,
        badgeDecimals: int = 1,
    ) -> None:
        """Initialize streaming sheet builder for one Contact-Sheet variant."""
        self.spec = spec
        self.outDir = outDir
        self.pendingSheets = pendingSheets
        self.emptyTile = renderEmptyTile(emptyTileLabel)
        self.badgeDecimals = badgeDecimals
        self.nextSheetCursor = 0
        self.completedMeta: list[dict[str, Any]] = []

    def flushReady(
        self,
        tileCache: dict[float, tuple[int, float, np.ndarray]],
        refCounts: dict[float, int],
        allowIncompleteFinal: bool = False,
    ) -> None:
        """Render and save any leading sheets whose tiles are all present in tileCache."""
        while self.nextSheetCursor < len(self.pendingSheets):
            job = self.pendingSheets[self.nextSheetCursor]
            missing = [t for t in job.tileTimestamps if t not in tileCache]
            if missing:
                if not allowIncompleteFinal:
                    break
                present = [t for t in job.tileTimestamps if t in tileCache]
                if not present:
                    self.nextSheetCursor += 1
                    continue
                job = PendingSheetJob(
                    sheetIndex=job.sheetIndex,
                    filename=job.filename,
                    startSeconds=job.startSeconds,
                    endSeconds=job.endSeconds,
                    tileTimestamps=present,
                    extraMeta=job.extraMeta,
                )
            self._writeSheet(job, tileCache, refCounts)
            self.nextSheetCursor += 1

    def _writeSheet(
        self,
        job: PendingSheetJob,
        tileCache: dict[float, tuple[int, float, np.ndarray]],
        refCounts: dict[float, int],
    ) -> None:
        """Compose one R x C PTS-badged Contact Sheet, save via PIL, and release references."""
        rows = self.spec.rows
        cols = self.spec.cols
        tilesPerSheet = rows * cols
        sheetW = cols * TILE_WIDTH
        sheetH = rows * TILE_HEIGHT
        canvas = Image.new("RGB", (sheetW, sheetH), color=EMPTY_TILE_BG)

        tileRecords: list[dict[str, Any]] = []
        frameIndices: list[int] = []
        roundedTimestamps: list[float] = []

        for slot in range(tilesPerSheet):
            r = slot // cols
            c = slot % cols
            px = c * TILE_WIDTH
            py = r * TILE_HEIGHT
            if slot < len(job.tileTimestamps):
                tKey = job.tileTimestamps[slot]
                frameIdx, sourcePtsSec, rgbTile = tileCache[tKey]
                badge = formatPtsBadge(tKey, decimals=self.badgeDecimals)
                tileImg = renderStampedImage(rgbTile, badge, fontSize=14)
                canvas.paste(tileImg, (px, py))

                tRound = round(tKey, 3)
                roundedTimestamps.append(tRound)
                frameIndices.append(frameIdx)
                tileRecords.append(
                    {
                        "slot": slot,
                        "row": r,
                        "col": c,
                        "timestamp_s": tRound,
                        "frame_index": frameIdx,
                        "source_pts_s": round(sourcePtsSec, 3),
                        "badge": badge,
                    }
                )

                remaining = refCounts.get(tKey, 0) - 1
                if remaining <= 0:
                    refCounts.pop(tKey, None)
                    tileCache.pop(tKey, None)
                else:
                    refCounts[tKey] = remaining
            else:
                canvas.paste(self.emptyTile, (px, py))

        drawTileBorders(canvas, rows=rows, cols=cols)
        canvas.save(
            self.outDir / job.filename,
            format="JPEG",
            quality=JPEG_QUALITY,
            optimize=True,
        )

        record: dict[str, Any] = {
            "sheet_index": job.sheetIndex,
            "filename": job.filename,
            "start_s": round(job.startSeconds, 3),
            "end_s": round(job.endSeconds, 3),
            "first_tile_s": (
                roundedTimestamps[0] if roundedTimestamps else round(job.startSeconds, 3)
            ),
            "last_tile_s": (
                roundedTimestamps[-1] if roundedTimestamps else round(job.endSeconds, 3)
            ),
            "tile_timestamps": roundedTimestamps,
            "frame_indices": frameIndices,
            "tiles": tileRecords,
        }
        record.update(job.extraMeta)
        self.completedMeta.append(record)


@lru_cache(maxsize=8)
def loadBoldFont(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp bold system font with fallback to Pillow's default font."""
    candidates = (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
    )
    for fontPath in candidates:
        if os.path.exists(fontPath):
            return ImageFont.truetype(fontPath, size=size)
    return ImageFont.load_default()


def formatPtsBadge(timeSec: float, decimals: int = 1) -> str:
    """Format timestamp badge as 'MM:SS.s (XXX.Xs)' without 60.0s rollover."""
    clamped = max(0.0, float(timeSec))
    if decimals >= 2:
        totalHundredths = int(round(clamped * 100.0))
        mm = totalHundredths // 6000
        remHundredths = totalHundredths % 6000
        ssWhole = remHundredths // 100
        ssFrac = remHundredths % 100
        return f"{mm:02d}:{ssWhole:02d}.{ssFrac:02d} ({totalHundredths / 100.0:.2f}s)"

    totalTenths = int(round(clamped * 10.0))
    mm = totalTenths // 600
    remTenths = totalTenths % 600
    ssWhole = remTenths // 10
    ssFrac = remTenths % 10
    return f"{mm:02d}:{ssWhole:02d}.{ssFrac} ({totalTenths / 10.0:.1f}s)"


def renderStampedImage(
    rgbImage: np.ndarray,
    badgeText: str,
    fontSize: int = 14,
) -> Image.Image:
    """Overlay a top-left dark rounded PTS badge matching build_real_sheets.py styling."""
    image = Image.fromarray(rgbImage, mode="RGB")
    draw = ImageDraw.Draw(image)
    font = loadBoldFont(fontSize)
    bbox = draw.textbbox((0, 0), badgeText, font=font)
    textW = bbox[2] - bbox[0]
    textH = bbox[3] - bbox[1]
    padX, padY = 6, 4
    x0, y0 = 5, 5
    x1 = x0 + textW + padX * 2
    y1 = y0 + textH + padY * 2
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=4,
        fill=BADGE_BG,
        outline=BADGE_OUTLINE,
        width=1,
    )
    draw.text(
        (x0 + padX - bbox[0], y0 + padY - bbox[1]),
        badgeText,
        font=font,
        fill=BADGE_TEXT,
    )
    return image


def renderEmptyTile(label: str) -> Image.Image:
    """Render a dark 320x200 tile for trailing unfilled slots at clip or window end."""
    tile = Image.new("RGB", (TILE_WIDTH, TILE_HEIGHT), color=EMPTY_TILE_BG)
    draw = ImageDraw.Draw(tile)
    font = loadBoldFont(13)
    bbox = draw.textbbox((0, 0), label, font=font)
    textW = bbox[2] - bbox[0]
    textH = bbox[3] - bbox[1]
    draw.text(
        ((TILE_WIDTH - textW) // 2 - bbox[0], (TILE_HEIGHT - textH) // 2 - bbox[1]),
        label,
        font=font,
        fill=EOF_TEXT_COLOR,
    )
    return tile


def drawTileBorders(canvas: Image.Image, rows: int, cols: int) -> None:
    """Draw 2px slate dividers between Contact-Sheet tiles without altering sheet size."""
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for c in range(1, cols):
        x = c * TILE_WIDTH
        draw.rectangle([x - 1, 0, x, height - 1], fill=BORDER_COLOR)
    for r in range(1, rows):
        y = r * TILE_HEIGHT
        draw.rectangle([0, y - 1, width - 1, y], fill=BORDER_COLOR)


def formatSourceVideoRef(videoPath: Path) -> str:
    """Format video path relative to workspace root when inside it, else POSIX path."""
    resolved = videoPath.resolve()
    try:
        return resolved.relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def computeSha256Fast(filePath: Path) -> str:
    """Compute SHA-256 hex digest once per file using C-accelerated hashlib.file_digest."""
    with filePath.open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()


def buildSampleSchedule(
    durationSeconds: float,
    sampleFps: float,
    startSeconds: float = 0.0,
) -> list[float]:
    """Generate sorted half-open sample timestamps [startSeconds, durationSeconds) at sampleFps."""
    if durationSeconds <= startSeconds or sampleFps <= 0.0:
        return []
    timestamps: list[float] = []
    stepIdx = 0
    while True:
        tSec = startSeconds + stepIdx / sampleFps
        if tSec >= durationSeconds - 1e-6:
            break
        timestamps.append(round(tSec, 6))
        stepIdx += 1
    if not timestamps and durationSeconds > startSeconds:
        timestamps.append(round(startSeconds, 6))
    return timestamps


def computeOverviewTimestamps(durationSeconds: float) -> list[float]:
    """Return the canonical 8 overview timestamps for 180s+ clips, or 8 uniform points if shorter."""
    if durationSeconds >= OVERVIEW_TIMESTAMPS_180S[-1] + 0.5:
        return list(OVERVIEW_TIMESTAMPS_180S)
    return [
        round(min(max(0.0, durationSeconds - 0.05), (i + 0.5) * durationSeconds / 8.0), 3)
        for i in range(8)
    ]


def parseWindowsSpec(windowsSpec: str) -> list[tuple[float, float]]:
    """Parse comma-separated '<start>-<end>' second windows with strict range validation."""
    parsed: list[tuple[float, float]] = []
    for rawToken in windowsSpec.split(","):
        token = rawToken.strip()
        if not token:
            continue
        parts = token.split("-")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid window {token!r}; expected '<start>-<end>' in seconds."
            )
        startSec = float(parts[0].strip())
        endSec = float(parts[1].strip())
        if startSec < 0.0 or endSec <= startSec:
            raise ValueError(
                f"Window must satisfy 0 <= start < end, got {startSec}-{endSec}."
            )
        parsed.append((startSec, endSec))
    if not parsed:
        raise ValueError("At least one valid '<start>-<end>' window is required.")
    return parsed


def guardDuplicateOrProtectedShaMap(
    existingShaByClipId: dict[str, str],
    clipId: str,
    videoSha256: str,
) -> None:
    """Reject S1 mutations, cross-clip SHA-256 duplicates, and mismatched clip_id overwrites."""
    if clipId in PROTECTED_CLIP_IDS:
        raise ValueError(
            f"Refusing to modify protected clip '{clipId}'. Only new clips (S2+) are permitted."
        )

    shaLower = videoSha256.lower()
    for existingId, existingSha in existingShaByClipId.items():
        if existingSha.lower() == shaLower and existingId != clipId:
            raise ValueError(
                f"Duplicate video SHA-256 {videoSha256}: already ingested as clip "
                f"'{existingId}'. Refusing to duplicate as '{clipId}'."
            )

    if clipId in existingShaByClipId and existingShaByClipId[clipId].lower() != shaLower:
        raise ValueError(
            f"Clip ID '{clipId}' already exists with SHA-256 {existingShaByClipId[clipId]}, "
            f"which differs from {videoSha256}. Refusing to overwrite with a different video."
        )


def guardDuplicateOrProtectedClip(
    repository: ClipRepository,
    clipId: str,
    videoSha256: str,
) -> None:
    """Database-backed wrapper rejecting protected or duplicate clip ingestion."""
    existingShaByClipId = {c.clipId: c.sha256 for c in repository.listAllClips()}
    guardDuplicateOrProtectedShaMap(existingShaByClipId, clipId=clipId, videoSha256=videoSha256)


def extractTargetFramesPtsAligned(
    videoPath: Path,
    sortedTargets: list[float],
    onTargetMatched: Callable[[float, int, float, np.ndarray], None],
    maxFrameLimit: int | None = None,
    extraRetrieveIndices: set[int] | None = None,
    onExtraIndexFrame: Callable[[int, float, float, np.ndarray], None] | None = None,
) -> tuple[float, float, int]:
    """Single-pass grab() + selective retrieve() matching PTS targets and optional exact indices."""
    resolvedVideo = videoPath.resolve()
    if not resolvedVideo.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

    capture = cv2.VideoCapture(str(resolvedVideo))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")

    try:
        nominalFps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        if nominalFps <= 0.0:
            nominalFps = 30.0
        preLookahead = max(0.12, 2.0 / nominalFps)
        extraSet = extraRetrieveIndices or set()

        targetCursor = 0
        frameIdx = 0
        sourceStartPts: float | None = None
        lastValidPts = 0.0
        prevSample: DecodedFrameSample | None = None
        lastDecodedSample: DecodedFrameSample | None = None

        while True:
            if maxFrameLimit is not None and frameIdx >= maxFrameLimit:
                break
            if maxFrameLimit is None and targetCursor >= len(sortedTargets) and not extraSet:
                break

            grabbed = capture.grab()
            if not grabbed:
                break

            rawPtsMs = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            ptsSec = (
                rawPtsMs / 1000.0
                if (frameIdx == 0 or rawPtsMs > 0.0)
                else frameIdx / nominalFps
            )
            if sourceStartPts is None:
                sourceStartPts = ptsSec
            normPts = max(0.0, ptsSec - sourceStartPts)
            if frameIdx > 0 and normPts <= lastValidPts - 1e-6:
                normPts = max(lastValidPts + 1.0 / nominalFps, frameIdx / nominalFps)
            lastValidPts = normPts

            nearTarget = (
                targetCursor < len(sortedTargets)
                and normPts >= sortedTargets[targetCursor] - preLookahead
            )
            needExtra = frameIdx in extraSet
            currBgr: np.ndarray | None = None

            if nearTarget or needExtra:
                okRetrieve, retrievedBgr = capture.retrieve()
                if not okRetrieve or retrievedBgr is None:
                    break
                currBgr = retrievedBgr
                lastDecodedSample = DecodedFrameSample(
                    frameIndex=frameIdx,
                    ptsSeconds=normPts,
                    bgrFrame=currBgr,
                )
                if needExtra and onExtraIndexFrame is not None:
                    onExtraIndexFrame(frameIdx, normPts, ptsSec, currBgr)

            while targetCursor < len(sortedTargets) and normPts >= sortedTargets[targetCursor] - 1e-9:
                targetTime = sortedTargets[targetCursor]
                if currBgr is None:
                    okRetrieve, retrievedBgr = capture.retrieve()
                    if not okRetrieve or retrievedBgr is None:
                        break
                    currBgr = retrievedBgr
                    lastDecodedSample = DecodedFrameSample(
                        frameIndex=frameIdx,
                        ptsSeconds=normPts,
                        bgrFrame=currBgr,
                    )

                usePrev = (
                    prevSample is not None
                    and prevSample.bgrFrame is not None
                    and abs(prevSample.ptsSeconds - targetTime)
                    <= abs(normPts - targetTime) + 1e-9
                )
                chosen = prevSample if usePrev else DecodedFrameSample(frameIdx, normPts, currBgr)
                assert chosen is not None and chosen.bgrFrame is not None
                onTargetMatched(targetTime, chosen.frameIndex, chosen.ptsSeconds, chosen.bgrFrame)
                targetCursor += 1

            prevSample = DecodedFrameSample(
                frameIndex=frameIdx,
                ptsSeconds=normPts,
                bgrFrame=currBgr,
            )
            frameIdx += 1

        fallbackSample = lastDecodedSample or (
            prevSample if prevSample is not None and prevSample.bgrFrame is not None else None
        )
        if targetCursor < len(sortedTargets) and fallbackSample is not None and fallbackSample.bgrFrame is not None:
            while targetCursor < len(sortedTargets):
                remainingTarget = sortedTargets[targetCursor]
                if remainingTarget - fallbackSample.ptsSeconds <= 1.0:
                    onTargetMatched(
                        remainingTarget,
                        fallbackSample.frameIndex,
                        fallbackSample.ptsSeconds,
                        fallbackSample.bgrFrame,
                    )
                targetCursor += 1

        return nominalFps, lastValidPts, frameIdx
    finally:
        capture.release()


def ingestAndBuildAssetsSinglePass(
    videoPath: Path,
    clipId: str,
    title: str | None,
    artifactsRootDir: Path,
    maxDurationSeconds: float | None = DEFAULT_MAX_DURATION_S,
    existingShaByClipId: dict[str, str] | None = None,
) -> tuple[ClipRecord, dict[str, dict[str, Any]]]:
    """Decode video in ONE grab()+selective retrieve() pass to build ClipRecord + all sheet variants."""
    t0 = time.perf_counter()
    resolvedVideo = videoPath.resolve()
    if not resolvedVideo.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

    videoSha256 = computeSha256Fast(resolvedVideo)
    if existingShaByClipId is not None:
        guardDuplicateOrProtectedShaMap(existingShaByClipId, clipId=clipId, videoSha256=videoSha256)

    capture = cv2.VideoCapture(str(resolvedVideo))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")
    try:
        nativeWidth = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        nativeHeight = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominalFps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        if nominalFps <= 0.0:
            nominalFps = 30.0
        reportedFrameCount = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()

    fpsRational = Fraction(nominalFps).limit_denominator(1001)
    fpsFractionStr = f"{fpsRational.numerator}/{fpsRational.denominator}"

    reportedDuration = (
        reportedFrameCount / nominalFps if reportedFrameCount > 0 else (maxDurationSeconds or 0.0)
    )
    effectiveDuration = (
        round(min(reportedDuration, maxDurationSeconds), 6)
        if maxDurationSeconds is not None and maxDurationSeconds > 0.0 and reportedDuration > 0.0
        else round(reportedDuration, 6)
    )
    if effectiveDuration <= 0.0:
        raise RuntimeError(f"Video has non-positive duration: {resolvedVideo}")

    cappedFrameTotal = (
        min(reportedFrameCount, int(math.ceil(effectiveDuration * nominalFps)))
        if reportedFrameCount > 0
        else int(math.ceil(effectiveDuration * nominalFps))
    )
    cappedFrameTotal = max(1, cappedFrameTotal)

    # 1. Schedule VideoIngestionService content-driven 640x360 frames (~3.0 fps + final capped frame).
    contentStepDense = max(1, round(nominalFps / 3.0))
    contentTargetIndices = list(range(0, cappedFrameTotal, contentStepDense))
    if (cappedFrameTotal - 1) not in contentTargetIndices:
        contentTargetIndices.append(cappedFrameTotal - 1)
    contentTargetSet = set(contentTargetIndices)

    artifactsRoot = artifactsRootDir.resolve()
    framesRelativeDir = f"assets/frames/{clipId}/content-driven_640x360"
    framesOutputDir = artifactsRoot / framesRelativeDir
    framesOutputDir.mkdir(parents=True, exist_ok=True)

    sheetsClipDir = artifactsRoot / "assets" / "sheets" / clipId
    sheetsClipDir.mkdir(parents=True, exist_ok=True)

    # 2. Schedule grid_2x6_1fps, grid_2x6_2fps, grid_5x3_3fps, raw_frames_sparse, and overview 2x4.
    eofLabel = f"END OF CLIP ({effectiveDuration:.1f}s)"
    accumulators: list[GridSheetAccumulator] = []
    refCounts: dict[float, int] = {}
    allTargetSet: set[float] = set()

    for spec in STANDARD_GRID_VARIANTS:
        variantDir = sheetsClipDir / spec.variant
        variantDir.mkdir(parents=True, exist_ok=True)
        timestamps = buildSampleSchedule(effectiveDuration, spec.sampleFps)
        tilesPerSheet = spec.rows * spec.cols
        sheetSpanSec = tilesPerSheet / spec.sampleFps
        numSheets = max(1, math.ceil(len(timestamps) / tilesPerSheet)) if timestamps else 0

        jobs: list[PendingSheetJob] = []
        for sIdx in range(numSheets):
            chunkTs = timestamps[sIdx * tilesPerSheet : (sIdx + 1) * tilesPerSheet]
            for tKey in chunkTs:
                refCounts[tKey] = refCounts.get(tKey, 0) + 1
                allTargetSet.add(tKey)
            jobs.append(
                PendingSheetJob(
                    sheetIndex=sIdx,
                    filename=f"sheet_{sIdx:03d}.jpg",
                    startSeconds=sIdx * sheetSpanSec,
                    endSeconds=min((sIdx + 1) * sheetSpanSec, effectiveDuration),
                    tileTimestamps=chunkTs,
                    extraMeta={},
                )
            )
        accumulators.append(
            GridSheetAccumulator(
                spec=spec,
                outDir=variantDir,
                pendingSheets=jobs,
                emptyTileLabel=eofLabel,
                badgeDecimals=1,
            )
        )

    sparseDir = sheetsClipDir / SPARSE_VARIANT_NAME
    sparseDir.mkdir(parents=True, exist_ok=True)
    sparseTimestamps = buildSampleSchedule(effectiveDuration, SPARSE_SAMPLE_FPS)
    sparseScheduleByTime: dict[float, list[int]] = {}
    for sampleIdx, tKey in enumerate(sparseTimestamps):
        sparseScheduleByTime.setdefault(tKey, []).append(sampleIdx)
        allTargetSet.add(tKey)

    overviewTimestamps = computeOverviewTimestamps(effectiveDuration)
    overviewTileMap: dict[float, np.ndarray] = {}
    for tOverview in overviewTimestamps:
        allTargetSet.add(tOverview)

    sampledFrames: list[SampledFrameMeta] = []
    tileCache: dict[float, tuple[int, float, np.ndarray]] = {}
    sparseRecords: list[dict[str, Any]] = []

    def onExtraContentFrame(
        frameIdx: int,
        normPtsSec: float,
        sourcePtsSec: float,
        bgrFrame: np.ndarray,
    ) -> None:
        resizedBgr = cv2.resize(
            bgrFrame,
            (SPARSE_FRAME_WIDTH, SPARSE_FRAME_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        meanLuma = float(cv2.cvtColor(resizedBgr, cv2.COLOR_BGR2GRAY).mean())
        frameFilename = f"f{frameIdx:08d}.jpg"
        frameDiskPath = framesOutputDir / frameFilename
        if not frameDiskPath.exists():
            encodeOk, encodedBuffer = cv2.imencode(
                ".jpg",
                resizedBgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), INGEST_JPEG_QUALITY],
            )
            if not encodeOk:
                raise RuntimeError(f"Failed to JPEG-encode frame {frameIdx} for {clipId}")
            frameDiskPath.write_bytes(encodedBuffer.tobytes())

        sampledFrames.append(
            SampledFrameMeta(
                frameIndex=frameIdx,
                timeSeconds=round(normPtsSec, 6),
                sourcePtsSeconds=round(sourcePtsSec, 6),
                imagePath=f"{framesRelativeDir}/{frameFilename}",
                selectionReason="coarse_contact_sheet_sample",
                meanLuma=round(meanLuma, 3),
                visuallyReviewed=False,
            )
        )

    def onTargetMatched(
        targetTime: float,
        frameIdx: int,
        sourcePtsSec: float,
        bgrFrame: np.ndarray,
    ) -> None:
        if targetTime in sparseScheduleByTime:
            resizedSparseBgr = cv2.resize(
                bgrFrame,
                (SPARSE_FRAME_WIDTH, SPARSE_FRAME_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            sparseRgb = cv2.cvtColor(resizedSparseBgr, cv2.COLOR_BGR2RGB)
            badge = formatPtsBadge(targetTime, decimals=1)
            stampedSparse = renderStampedImage(sparseRgb, badge, fontSize=18)
            for sampleIdx in sparseScheduleByTime[targetTime]:
                fname = f"frame_{sampleIdx:04d}.jpg"
                stampedSparse.save(
                    sparseDir / fname,
                    format="JPEG",
                    quality=JPEG_QUALITY,
                    optimize=True,
                )
                sparseRecords.append(
                    {
                        "sample_index": sampleIdx,
                        "filename": fname,
                        "timestamp_s": round(targetTime, 3),
                        "frame_index": frameIdx,
                        "source_pts_s": round(sourcePtsSec, 3),
                        "badge": badge,
                    }
                )

        needTileRgb = (refCounts.get(targetTime, 0) > 0) or (targetTime in overviewTimestamps)
        if needTileRgb:
            resizedTileBgr = cv2.resize(
                bgrFrame,
                (TILE_WIDTH, TILE_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            tileRgb = cv2.cvtColor(resizedTileBgr, cv2.COLOR_BGR2RGB)
            if targetTime in overviewTimestamps and targetTime not in overviewTileMap:
                overviewTileMap[targetTime] = tileRgb
            if refCounts.get(targetTime, 0) > 0:
                tileCache[targetTime] = (frameIdx, sourcePtsSec, tileRgb)
                for acc in accumulators:
                    acc.flushReady(tileCache, refCounts)

    # Single sequential grab() + selective retrieve() pass!
    _, lastPtsSeconds, grabbedCount = extractTargetFramesPtsAligned(
        videoPath=resolvedVideo,
        sortedTargets=sorted(allTargetSet),
        onTargetMatched=onTargetMatched,
        maxFrameLimit=cappedFrameTotal,
        extraRetrieveIndices=contentTargetSet,
        onExtraIndexFrame=onExtraContentFrame,
    )

    for acc in accumulators:
        acc.flushReady(tileCache, refCounts, allowIncompleteFinal=True)

    # Write venue_overview_2x4.jpg directly in assets/sheets/<clip_id>/
    overviewCanvas = Image.new("RGB", (4 * TILE_WIDTH, 2 * TILE_HEIGHT), color=EMPTY_TILE_BG)
    overviewEmptyTile = renderEmptyTile(eofLabel)
    for slot, tOverview in enumerate(overviewTimestamps):
        r, c = slot // 4, slot % 4
        px, py = c * TILE_WIDTH, r * TILE_HEIGHT
        tileArr = overviewTileMap.get(tOverview)
        if tileArr is not None:
            badge = formatPtsBadge(tOverview, decimals=1)
            overviewCanvas.paste(renderStampedImage(tileArr, badge, fontSize=14), (px, py))
        else:
            overviewCanvas.paste(overviewEmptyTile, (px, py))
    drawTileBorders(overviewCanvas, rows=2, cols=4)
    overviewPath = sheetsClipDir / "venue_overview_2x4.jpg"
    overviewCanvas.save(overviewPath, format="JPEG", quality=JPEG_QUALITY, optimize=True)

    sampledFrames.sort(key=lambda fr: fr.frameIndex)
    contentSheetsRelativeDir = f"assets/sheets/{clipId}/content-driven_640x360"
    contentSheetsOutputDir = artifactsRoot / contentSheetsRelativeDir
    contentSheets: list[ContactSheetItem] = ContactSheetBuilder.buildSheetsFromFrames(
        frames=sampledFrames,
        framesBaseDir=framesOutputDir,
        outputDir=contentSheetsOutputDir,
        relativePrefix=contentSheetsRelativeDir,
        resolutionTier="640x360",
        gridColumns=5,
        gridRows=3,
    )

    sourceVideoRef = formatSourceVideoRef(resolvedVideo)
    summaries: dict[str, dict[str, Any]] = {}
    for acc in accumulators:
        spec = acc.spec
        tilesPerSheet = spec.rows * spec.cols
        sheetW = spec.cols * TILE_WIDTH
        sheetH = spec.rows * TILE_HEIGHT
        manifest = {
            "clip_id": clipId,
            "source_video": sourceVideoRef,
            "frame_source": f"{sourceVideoRef} (single-pass PTS-aligned decode)",
            "video_fps": round(nominalFps, 4),
            "video_duration_s": round(effectiveDuration, 3),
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
            "sheet_span_s": round(tilesPerSheet / spec.sampleFps, 3),
            "window_start_s": 0.0,
            "window_end_s": round(effectiveDuration, 3),
            "sheet_count": len(acc.completedMeta),
            "sheets": acc.completedMeta,
        }
        (acc.outDir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        summaries[spec.variant] = {
            "dir": str(acc.outDir),
            "sheet_count": len(acc.completedMeta),
            "resolution": f"{sheetW}x{sheetH}",
        }

    sparseRecords.sort(key=lambda item: int(item["sample_index"]))
    sparseManifest = {
        "clip_id": clipId,
        "source_video": sourceVideoRef,
        "frame_source": f"{sourceVideoRef} (single-pass PTS-aligned decode)",
        "video_fps": round(nominalFps, 4),
        "video_duration_s": round(effectiveDuration, 3),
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
        "window_end_s": round(effectiveDuration, 3),
        "frame_count": len(sparseRecords),
        "frames": sparseRecords,
    }
    (sparseDir / "manifest.json").write_text(
        json.dumps(sparseManifest, indent=2),
        encoding="utf-8",
    )
    summaries[SPARSE_VARIANT_NAME] = {
        "dir": str(sparseDir),
        "frame_count": len(sparseRecords),
        "resolution": f"{SPARSE_FRAME_WIDTH}x{SPARSE_FRAME_HEIGHT}",
    }
    summaries["venue_overview_2x4"] = {
        "path": str(overviewPath),
        "timestamps_s": overviewTimestamps,
        "resolution": f"{4 * TILE_WIDTH}x{2 * TILE_HEIGHT}",
    }
    summaries["content-driven_640x360"] = {
        "dir": str(contentSheetsOutputDir),
        "sheet_count": len(contentSheets),
        "sampled_frames": len(sampledFrames),
    }

    frameStepNominal = round(1.0 / nominalFps, 6)
    finalDuration = round(effectiveDuration, 6)
    clipRecord = ClipRecord(
        clipId=clipId,
        title=title or resolvedVideo.stem,
        sourceUri=resolvedVideo.as_posix(),
        sha256=videoSha256,
        durationSeconds=finalDuration,
        width=nativeWidth,
        height=nativeHeight,
        fpsFraction=fpsFractionStr,
        decodedFrameCount=max(1, grabbedCount),
        audioStreamCount=0,
        sourceStartPtsSeconds=0.0,
        playbackTimeOffsetSeconds=0.0,
        frameIntervalMinSeconds=frameStepNominal,
        frameIntervalMaxSeconds=round(max(frameStepNominal, lastPtsSeconds / max(1, grabbedCount - 1)), 6),
        nonincreasingPtsCount=0,
        sampling=SamplingSummary(
            baseFramesExtracted=len(sampledFrames),
            denseFramesExtracted=0,
            sourceFrameCount=max(1, grabbedCount),
        ),
        sampledFrames=sampledFrames,
        contactSheets=contentSheets,
        runs=[],
    )

    logger.info(
        "Single-pass extracted %s (%s): %.2fs, %dx%d, sha256=%s, elapsed=%.2fs",
        clipId,
        resolvedVideo.name,
        finalDuration,
        nativeWidth,
        nativeHeight,
        videoSha256[:12],
        time.perf_counter() - t0,
    )
    (sheetsClipDir / "clip_record.json").write_text(
        json.dumps(
            {
                "clip_record": clipRecord.model_dump(by_alias=True),
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return clipRecord, summaries


def tryLoadOrReconstructCompletedClip(
    videoPath: Path,
    clipId: str,
    title: str | None,
    artifactsRootDir: Path,
    maxDurationSeconds: float | None,
    existingShaByClipId: dict[str, str],
) -> tuple[ClipRecord, dict[str, dict[str, Any]]] | None:
    """Return cached or disk-reconstructed ClipRecord if all sheets and frames already exist."""
    artifactsRoot = artifactsRootDir.resolve()
    sheetsClipDir = artifactsRoot / "assets" / "sheets" / clipId
    framesOutputDir = artifactsRoot / "assets" / "frames" / clipId / "content-driven_640x360"
    contentSheetsDir = sheetsClipDir / "content-driven_640x360"
    overviewPath = sheetsClipDir / "venue_overview_2x4.jpg"

    requiredManifests = [
        sheetsClipDir / "grid_2x6_1fps" / "manifest.json",
        sheetsClipDir / "grid_2x6_2fps" / "manifest.json",
        sheetsClipDir / "grid_5x3_3fps" / "manifest.json",
        sheetsClipDir / SPARSE_VARIANT_NAME / "manifest.json",
    ]
    if not overviewPath.is_file() or not all(m.is_file() for m in requiredManifests):
        return None
    if not framesOutputDir.is_dir() or not contentSheetsDir.is_dir():
        return None

    frameFiles = sorted(framesOutputDir.glob("f*.jpg"))
    contentSheetFiles = sorted(contentSheetsDir.glob("sheet_*.jpg"))
    if len(frameFiles) < 10 or not contentSheetFiles:
        return None

    cachePath = sheetsClipDir / "clip_record.json"
    if cachePath.is_file():
        try:
            cached = json.loads(cachePath.read_text(encoding="utf-8"))
            record = ClipRecord.model_validate(cached["clip_record"])
            guardDuplicateOrProtectedShaMap(existingShaByClipId, clipId=clipId, videoSha256=record.sha256)
            return record, dict(cached["summaries"])
        except Exception:
            pass

    resolvedVideo = videoPath.resolve()
    videoSha256 = computeSha256Fast(resolvedVideo)
    guardDuplicateOrProtectedShaMap(existingShaByClipId, clipId=clipId, videoSha256=videoSha256)

    g1Meta = json.loads(requiredManifests[0].read_text(encoding="utf-8"))
    g2Meta = json.loads(requiredManifests[1].read_text(encoding="utf-8"))
    g3Meta = json.loads(requiredManifests[2].read_text(encoding="utf-8"))
    spMeta = json.loads(requiredManifests[3].read_text(encoding="utf-8"))

    nominalFps = float(g1Meta.get("video_fps") or 30.0)
    durationSec = float(g1Meta.get("video_duration_s") or (maxDurationSeconds or 180.0))
    if maxDurationSeconds is not None and abs(durationSec - maxDurationSeconds) > 1.0:
        return None

    cap = cv2.VideoCapture(str(resolvedVideo))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")
    try:
        nativeWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        nativeHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominalFps = float(cap.get(cv2.CAP_PROP_FPS) or nominalFps)
        reportedCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    cappedFrameTotal = (
        min(reportedCount, int(math.ceil(durationSec * nominalFps)))
        if reportedCount > 0
        else int(math.ceil(durationSec * nominalFps))
    )
    if len(frameFiles) < max(1, cappedFrameTotal // max(1, round(nominalFps / 3.0))):
        return None

    framesRelDir = f"assets/frames/{clipId}/content-driven_640x360"
    sampledFrames: list[SampledFrameMeta] = []
    for fp in frameFiles:
        fIdx = int(fp.stem[1:])
        rawBytes = np.frombuffer(fp.read_bytes(), dtype=np.uint8)
        grayImg = cv2.imdecode(rawBytes, cv2.IMREAD_GRAYSCALE)
        meanLuma = float(grayImg.mean()) if grayImg is not None else 0.0
        ptsSec = round(fIdx / nominalFps, 6)
        sampledFrames.append(
            SampledFrameMeta(
                frameIndex=fIdx,
                timeSeconds=ptsSec,
                sourcePtsSeconds=ptsSec,
                imagePath=f"{framesRelDir}/{fp.name}",
                selectionReason="coarse_contact_sheet_sample",
                meanLuma=round(meanLuma, 3),
                visuallyReviewed=False,
            )
        )
    sampledFrames.sort(key=lambda fr: fr.frameIndex)

    contentSheetsRelDir = f"assets/sheets/{clipId}/content-driven_640x360"
    tilesPerSheet = 15
    contentSheets: list[ContactSheetItem] = []
    for sIdx, startOffset in enumerate(range(0, len(sampledFrames), tilesPerSheet)):
        batch = sampledFrames[startOffset : startOffset + tilesPerSheet]
        sheetName = f"sheet_{sIdx:04d}.jpg"
        if not (contentSheetsDir / sheetName).is_file():
            return None
        contentSheets.append(
            ContactSheetItem(
                sheetIndex=sIdx,
                imagePath=f"{contentSheetsRelDir}/{sheetName}",
                resolutionTier="640x360",
                gridColumns=5,
                gridRows=3,
                startSeconds=batch[0].timeSeconds,
                endSeconds=batch[-1].timeSeconds,
                tileFrames=[
                    EvidenceFrameRef(
                        frameIndex=fr.frameIndex,
                        timeSeconds=fr.timeSeconds,
                        sourcePtsSeconds=fr.sourcePtsSeconds,
                        imagePath=fr.imagePath,
                    )
                    for fr in batch
                ],
            )
        )

    fpsRational = Fraction(nominalFps).limit_denominator(1001)
    fpsFractionStr = f"{fpsRational.numerator}/{fpsRational.denominator}"
    stepNominal = round(1.0 / nominalFps, 6)
    clipRecord = ClipRecord(
        clipId=clipId,
        title=title or resolvedVideo.stem,
        sourceUri=resolvedVideo.as_posix(),
        sha256=videoSha256,
        durationSeconds=round(durationSec, 6),
        width=nativeWidth,
        height=nativeHeight,
        fpsFraction=fpsFractionStr,
        decodedFrameCount=max(1, cappedFrameTotal),
        audioStreamCount=0,
        sourceStartPtsSeconds=0.0,
        playbackTimeOffsetSeconds=0.0,
        frameIntervalMinSeconds=stepNominal,
        frameIntervalMaxSeconds=stepNominal,
        nonincreasingPtsCount=0,
        sampling=SamplingSummary(
            baseFramesExtracted=len(sampledFrames),
            denseFramesExtracted=0,
            sourceFrameCount=max(1, cappedFrameTotal),
        ),
        sampledFrames=sampledFrames,
        contactSheets=contentSheets,
        runs=[],
    )
    summaries = {
        "grid_2x6_1fps": {
            "dir": str(sheetsClipDir / "grid_2x6_1fps"),
            "sheet_count": int(g1Meta["sheet_count"]),
            "resolution": f"{g1Meta['sheet_width']}x{g1Meta['sheet_height']}",
        },
        "grid_2x6_2fps": {
            "dir": str(sheetsClipDir / "grid_2x6_2fps"),
            "sheet_count": int(g2Meta["sheet_count"]),
            "resolution": f"{g2Meta['sheet_width']}x{g2Meta['sheet_height']}",
        },
        "grid_5x3_3fps": {
            "dir": str(sheetsClipDir / "grid_5x3_3fps"),
            "sheet_count": int(g3Meta["sheet_count"]),
            "resolution": f"{g3Meta['sheet_width']}x{g3Meta['sheet_height']}",
        },
        SPARSE_VARIANT_NAME: {
            "dir": str(sheetsClipDir / SPARSE_VARIANT_NAME),
            "frame_count": int(spMeta["frame_count"]),
            "resolution": f"{spMeta['frame_width']}x{spMeta['frame_height']}",
        },
        "venue_overview_2x4": {
            "path": str(overviewPath),
            "timestamps_s": computeOverviewTimestamps(durationSec),
            "resolution": f"{4 * TILE_WIDTH}x{2 * TILE_HEIGHT}",
        },
        "content-driven_640x360": {
            "dir": str(contentSheetsDir),
            "sheet_count": len(contentSheets),
            "sampled_frames": len(sampledFrames),
        },
    }
    cachePath.write_text(
        json.dumps(
            {"clip_record": clipRecord.model_dump(by_alias=True), "summaries": summaries},
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Reconstructed completed clip %s from disk assets (skipped re-decode)", clipId)
    return clipRecord, summaries


def _extractSingleClipWorker(task: BatchClipTask) -> dict[str, Any]:
    """ProcessPoolExecutor worker extracting frames and Contact Sheets without touching SQLite."""
    if task.resume:
        reconstructed = tryLoadOrReconstructCompletedClip(
            videoPath=Path(task.videoPathStr),
            clipId=task.clipId,
            title=task.title,
            artifactsRootDir=Path(task.artifactsRootDirStr),
            maxDurationSeconds=task.maxDurationSeconds,
            existingShaByClipId=task.existingShaByClipId,
        )
        if reconstructed is not None:
            clipRecord, summaries = reconstructed
            return {
                "clipIndex": task.clipIndex,
                "clipId": task.clipId,
                "clipRecordJson": clipRecord.model_dump(by_alias=True),
                "summaries": summaries,
            }

    clipRecord, summaries = ingestAndBuildAssetsSinglePass(
        videoPath=Path(task.videoPathStr),
        clipId=task.clipId,
        title=task.title,
        artifactsRootDir=Path(task.artifactsRootDirStr),
        maxDurationSeconds=task.maxDurationSeconds,
        existingShaByClipId=task.existingShaByClipId,
    )
    return {
        "clipIndex": task.clipIndex,
        "clipId": task.clipId,
        "clipRecordJson": clipRecord.model_dump(by_alias=True),
        "summaries": summaries,
    }


def prepareVenueClip(
    videoPath: Path,
    clipId: str,
    title: str | None,
    tactileLogPath: Path | None,
    publishOffsetSeconds: float,
    artifactsRootDir: Path,
    maxDurationSeconds: float | None = DEFAULT_MAX_DURATION_S,
    sampleRateHz: float = 10.0,
    randomSeed: int = 42,
) -> tuple[ClipRecord, TactileStreamRecord, dict[str, dict[str, Any]]]:
    """Ingest a new clip in a single pass, check SHA-256 uniqueness, and attach tactile telemetry."""
    resolvedVideo = videoPath.resolve()
    if not resolvedVideo.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

    resolvedTactileLog: Path | None = None
    if tactileLogPath is not None:
        resolvedTactileLog = tactileLogPath.resolve()
        if not resolvedTactileLog.is_file():
            raise FileNotFoundError(f"Tactile log file does not exist: {resolvedTactileLog}")

    effectiveMaxDuration = (
        maxDurationSeconds if (maxDurationSeconds is not None and maxDurationSeconds > 0.0) else None
    )

    session = SessionLocal()
    try:
        clipRepository = ClipRepository(session)
        tactileRepository = TactileRepository(session)
        existingShaByClipId = {c.clipId: c.sha256 for c in clipRepository.listAllClips()}

        clipRecord, sheetSummaries = ingestAndBuildAssetsSinglePass(
            videoPath=resolvedVideo,
            clipId=clipId,
            title=title,
            artifactsRootDir=artifactsRootDir,
            maxDurationSeconds=effectiveMaxDuration,
            existingShaByClipId=existingShaByClipId,
        )
        persistedClip = clipRepository.upsertClip(clipRecord)

        tactileService = TactileSignalService(
            clipRepository=clipRepository,
            tactileRepository=tactileRepository,
        )
        if resolvedTactileLog is not None:
            tactileRecord = tactileService.ingestHardwareLogFile(
                clipId=clipId,
                logPath=resolvedTactileLog,
                publishTimeOffsetSeconds=publishOffsetSeconds,
            )
        else:
            tactileRecord = tactileService.synthesizeRealisticGloveStream(
                clipId=clipId,
                sampleRateHz=sampleRateHz,
                randomSeed=randomSeed,
            )

        return persistedClip, tactileRecord, sheetSummaries
    finally:
        session.close()


def resolveDefaultBatchMapping(videoDir: Path) -> list[tuple[int, str, Path]]:
    """Return canonical S2..S25 (clip_idx, clip_id, mp4_path) ordering for the 24 Lark recordings."""
    mapping: list[tuple[int, str, Path]] = [
        (1, "S2", (videoDir / "Lark20261125-015836.mp4").resolve())
    ]
    for i in range(23):
        clipNum = i + 3
        mapping.append(
            (clipNum - 1, f"S{clipNum}", (videoDir / f"20261125-020030.234-{i}.mp4").resolve())
        )
    return mapping


def batchPrepareVenueClips(
    videoDir: Path,
    artifactsRootDir: Path,
    maxDurationSeconds: float | None = DEFAULT_MAX_DURATION_S,
    maxWorkers: int = 6,
    sampleRateHz: float = 10.0,
    baseSeed: int = 42,
    clipIdsFilter: set[str] | None = None,
    syncS1TactileIfMissing: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Run parallel extraction across S2..S25, then persist clips and S1..S25 tactile streams sequentially."""
    t0 = time.perf_counter()
    resolvedVideoDir = videoDir.resolve()
    fullMapping = resolveDefaultBatchMapping(resolvedVideoDir)
    selectedTasks = [
        item for item in fullMapping if clipIdsFilter is None or item[1] in clipIdsFilter
    ]
    for _, cid, vpath in selectedTasks:
        if cid in PROTECTED_CLIP_IDS:
            raise ValueError(f"Refusing to modify protected clip '{cid}'.")
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing expected Lark video for {cid}: {vpath}")

    effectiveMaxDuration = (
        maxDurationSeconds if (maxDurationSeconds is not None and maxDurationSeconds > 0.0) else None
    )

    session = SessionLocal()
    try:
        clipRepository = ClipRepository(session)
        tactileRepository = TactileRepository(session)
        existingShaByClipId = {c.clipId: c.sha256 for c in clipRepository.listAllClips()}
    finally:
        session.close()

    tasks = [
        BatchClipTask(
            clipIndex=clipIdx,
            clipId=clipId,
            videoPathStr=str(vpath),
            title=None,
            artifactsRootDirStr=str(artifactsRootDir.resolve()),
            maxDurationSeconds=effectiveMaxDuration,
            existingShaByClipId=existingShaByClipId,
            resume=resume,
        )
        for clipIdx, clipId, vpath in selectedTasks
    ]

    extractedResults: list[dict[str, Any]] = []
    workerCount = max(1, min(maxWorkers, len(tasks))) if tasks else 1
    with ProcessPoolExecutor(max_workers=workerCount) as executor:
        futures = {executor.submit(_extractSingleClipWorker, task): task.clipId for task in tasks}
        for future in as_completed(futures):
            cid = futures[future]
            result = future.result()
            extractedResults.append(result)
            logger.info("Worker finished extraction for %s", cid)

    extractedResults.sort(key=lambda item: int(item["clipIndex"]))

    # Sequential SQLite persistence: verify no intra-batch SHA-256 duplicates, upsert clips, sync tactile.
    session = SessionLocal()
    persistedSummaries: list[dict[str, Any]] = []
    try:
        clipRepository = ClipRepository(session)
        tactileRepository = TactileRepository(session)
        tactileService = TactileSignalService(
            clipRepository=clipRepository,
            tactileRepository=tactileRepository,
        )

        # Ensure S1 gets its missing tactile stream ONLY (never altering S1 clip/runs/files).
        s1TactileStatus = "skipped"
        if syncS1TactileIfMissing and clipRepository.getClipById("S1") is not None:
            if tactileService.getStreamForClip("S1") is None:
                s1Stream = tactileService.synthesizeRealisticGloveStream(
                    clipId="S1",
                    sampleRateHz=sampleRateHz,
                    randomSeed=baseSeed,
                )
                s1TactileStatus = f"synthesized({s1Stream.diagnostics.totalSamples})"
            else:
                s1TactileStatus = "already_present"

        seenBatchShas: dict[str, str] = {c.clipId: c.sha256 for c in clipRepository.listAllClips()}
        for item in extractedResults:
            clipIdx = int(item["clipIndex"])
            clipRecord = ClipRecord.model_validate(item["clipRecordJson"])
            guardDuplicateOrProtectedShaMap(
                seenBatchShas,
                clipId=clipRecord.clipId,
                videoSha256=clipRecord.sha256,
            )
            seenBatchShas[clipRecord.clipId] = clipRecord.sha256

            persistedClip = clipRepository.upsertClip(clipRecord)
            tactileRecord = tactileService.synthesizeRealisticGloveStream(
                clipId=persistedClip.clipId,
                sampleRateHz=sampleRateHz,
                randomSeed=baseSeed + clipIdx,
            )
            persistedSummaries.append(
                {
                    "clip_id": persistedClip.clipId,
                    "sha256": persistedClip.sha256,
                    "duration_s": persistedClip.durationSeconds,
                    "resolution": f"{persistedClip.width}x{persistedClip.height}",
                    "fps": persistedClip.fpsFraction,
                    "tactile_samples": tactileRecord.diagnostics.totalSamples,
                    "tactile_seed": baseSeed + clipIdx,
                    "variants": item["summaries"],
                }
            )
    finally:
        session.close()

    return {
        "batch_count": len(persistedSummaries),
        "workers": workerCount,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "s1_tactile_status": s1TactileStatus,
        "clips": persistedSummaries,
    }


def extractBoundaryBursts(
    clipId: str,
    videoPath: Path,
    windows: list[tuple[float, float]],
    fps: float,
    outSubdir: str | None,
    artifactsRootDir: Path,
) -> dict[str, Any]:
    """Extract 2x5 high-frequency (10 or 15 fps) boundary strips around candidate windows."""
    if clipId in PROTECTED_CLIP_IDS:
        raise ValueError(
            f"Refusing to modify protected clip '{clipId}'. Only new clips (S2+) are permitted."
        )
    resolvedVideo = videoPath.resolve()
    if not resolvedVideo.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

    cap = cv2.VideoCapture(str(resolvedVideo))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")
    try:
        videoFps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        reportedFrames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        videoDurationSec = (
            reportedFrames / videoFps if (reportedFrames > 0 and videoFps > 0.0) else 0.0
        )
    finally:
        cap.release()

    if videoDurationSec <= 0.0:
        raise RuntimeError(f"Unable to determine positive video duration for: {resolvedVideo}")

    variantName = outSubdir or f"bursts_2x5_{int(round(fps))}fps"
    outDir = artifactsRootDir.resolve() / "assets" / "sheets" / clipId / variantName
    outDir.mkdir(parents=True, exist_ok=True)

    rows, cols = 2, 5
    tilesPerSheet = rows * cols
    sheetSpanSec = tilesPerSheet / fps
    badgeDecimals = 2 if fps > 10.0 else 1

    jobs: list[PendingSheetJob] = []
    refCounts: dict[float, int] = {}
    allTargetSet: set[float] = set()
    stripIdx = 0

    for winIdx, (rawStart, rawEnd) in enumerate(windows):
        clampedStart = max(0.0, rawStart)
        clampedEnd = min(videoDurationSec, rawEnd)
        if clampedEnd <= clampedStart:
            logger.warning(
                "Skipping out-of-range burst window [%.3f, %.3f) for clip duration %.3fs",
                rawStart,
                rawEnd,
                videoDurationSec,
            )
            continue

        winTimestamps = buildSampleSchedule(
            durationSeconds=clampedEnd,
            sampleFps=fps,
            startSeconds=clampedStart,
        )
        if not winTimestamps:
            continue

        for offset in range(0, len(winTimestamps), tilesPerSheet):
            chunkTs = winTimestamps[offset : offset + tilesPerSheet]
            for tKey in chunkTs:
                refCounts[tKey] = refCounts.get(tKey, 0) + 1
                allTargetSet.add(tKey)

            stripStart = chunkTs[0]
            stripEnd = min(clampedEnd, stripStart + sheetSpanSec)
            fname = f"strip_{stripIdx:03d}_{int(round(stripStart * 10.0)):05d}.jpg"
            jobs.append(
                PendingSheetJob(
                    sheetIndex=stripIdx,
                    filename=fname,
                    startSeconds=stripStart,
                    endSeconds=stripEnd,
                    tileTimestamps=chunkTs,
                    extraMeta={
                        "strip_index": stripIdx,
                        "window_index": winIdx,
                        "requested_window_s": [round(rawStart, 3), round(rawEnd, 3)],
                        "window_start_s": round(chunkTs[0], 3),
                        "window_end_s": round(chunkTs[-1], 3),
                    },
                )
            )
            stripIdx += 1

    if not jobs:
        raise ValueError("No valid timestamps fell within the video duration for the given windows.")

    t0 = time.perf_counter()
    spec = GridVariantSpec(variant=variantName, rows=rows, cols=cols, sampleFps=fps)
    accumulator = GridSheetAccumulator(
        spec=spec,
        outDir=outDir,
        pendingSheets=jobs,
        emptyTileLabel=f"END OF WINDOW ({videoDurationSec:.1f}s)",
        badgeDecimals=badgeDecimals,
    )
    tileCache: dict[float, tuple[int, float, np.ndarray]] = {}

    def onTargetMatched(
        targetTime: float,
        frameIdx: int,
        sourcePtsSec: float,
        bgrFrame: np.ndarray,
    ) -> None:
        if refCounts.get(targetTime, 0) > 0:
            resizedTileBgr = cv2.resize(
                bgrFrame,
                (TILE_WIDTH, TILE_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            tileRgb = cv2.cvtColor(resizedTileBgr, cv2.COLOR_BGR2RGB)
            tileCache[targetTime] = (frameIdx, sourcePtsSec, tileRgb)
            accumulator.flushReady(tileCache, refCounts)

    extractTargetFramesPtsAligned(
        videoPath=resolvedVideo,
        sortedTargets=sorted(allTargetSet),
        onTargetMatched=onTargetMatched,
    )
    accumulator.flushReady(tileCache, refCounts, allowIncompleteFinal=True)

    decodeElapsed = round(time.perf_counter() - t0, 3)
    totalSampledTiles = sum(len(item["tiles"]) for item in accumulator.completedMeta)
    manifest = {
        "clip_id": clipId,
        "source_video": formatSourceVideoRef(resolvedVideo),
        "video_fps": round(videoFps, 4),
        "video_duration_s": round(videoDurationSec, 3),
        "variant": variantName,
        "rows": rows,
        "cols": cols,
        "tiles_per_sheet": tilesPerSheet,
        "tile_width": TILE_WIDTH,
        "tile_height": TILE_HEIGHT,
        "sheet_width": cols * TILE_WIDTH,
        "sheet_height": rows * TILE_HEIGHT,
        "jpeg_quality": JPEG_QUALITY,
        "sample_fps": fps,
        "step_s": round(1.0 / fps, 6),
        "window_span_s": round(sheetSpanSec, 3),
        "windows": [[round(s, 3), round(e, 3)] for s, e in windows],
        "strip_count": len(accumulator.completedMeta),
        "high_freq_frames_sampled": totalSampledTiles,
        "decode_elapsed_s": decodeElapsed,
        "strips": accumulator.completedMeta,
    }
    manifestPath = outDir / "manifest.json"
    manifestPath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Extracted %d 2x5 %.1ffps boundary strips (%d tiles) in %.2fs -> %s",
        len(accumulator.completedMeta),
        fps,
        totalSampledTiles,
        decodeElapsed,
        outDir,
    )
    return {
        "variant": variantName,
        "dir": str(outDir),
        "manifest": str(manifestPath),
        "strip_count": len(accumulator.completedMeta),
        "tiles_sampled": totalSampledTiles,
    }


def _addPrepareArguments(parser: argparse.ArgumentParser) -> None:
    """Attach CLI arguments for the default 'prepare' ingestion subcommand."""
    parser.add_argument("--video", type=Path, required=True, help="Path to input MP4 video.")
    parser.add_argument("--clip-id", type=str, required=True, help="New clip ID (e.g., S2, S3).")
    parser.add_argument("--title", type=str, default=None, help="Optional human-readable clip title.")
    parser.add_argument(
        "--tactile-log",
        type=Path,
        default=None,
        help="Optional 2x11 hardware glove CSV/JSON/JSONL log; synthesizes deterministic stream if omitted.",
    )
    parser.add_argument(
        "--publish-offset-s",
        type=float,
        default=0.0,
        help="Clock offset (t_pub - t_pts) subtracted when aligning --tactile-log.",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=DEFAULT_MAX_DURATION_S,
        help="Duration slice cap in seconds (default 180.0; pass 0 for full video).",
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=10.0,
        help="Target sample rate in Hz when synthesizing a deterministic 2x11 tactile stream.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for synthetic 2x11 tactile stream.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root data directory holding SQLite DB and assets/{frames,sheets}.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip re-decoding clips whose sheets and frames already exist on disk (--no-resume to force).",
    )


def _addBatchPrepareArguments(parser: argparse.ArgumentParser) -> None:
    """Attach CLI arguments for parallel 'batch-prepare' across S2..S25."""
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=WORKSPACE_ROOT / "Video",
        help="Directory holding Lark20261125-015836.mp4 and 20261125-020030.234-*.mp4.",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=DEFAULT_MAX_DURATION_S,
        help="Duration slice cap in seconds per clip (default 180.0; pass 0 for full video).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="ProcessPoolExecutor max_workers for parallel decoding (default 6).",
    )
    parser.add_argument(
        "--clip-ids",
        nargs="*",
        default=None,
        help="Optional subset of clip IDs from S2..S25 to prepare.",
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=10.0,
        help="Target sample rate in Hz for 2x11 tactile synthesis (default 10.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (synthesizes seed 42 + idx for S1..S25).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root data directory holding SQLite DB and assets/{frames,sheets}.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip re-decoding clips whose sheets and frames already exist on disk (--no-resume to force).",
    )


def _addExtractBurstsArguments(parser: argparse.ArgumentParser) -> None:
    """Attach CLI arguments for the 'extract-bursts' high-frequency strip subcommand."""
    parser.add_argument("--clip-id", type=str, required=True, help="Target clip ID (e.g., S2).")
    parser.add_argument("--video", type=Path, required=True, help="Path to source MP4 video.")
    parser.add_argument(
        "--windows",
        type=str,
        required=True,
        help="Comma-separated half-open boundary windows '<start>-<end>,...' in seconds (e.g., 57.5-58.5,87.5-88.5).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        choices=[10.0, 15.0],
        default=10.0,
        help="High-frequency burst sampling rate in Hz (10 or 15; default 10).",
    )
    parser.add_argument(
        "--out-subdir",
        type=str,
        default=None,
        help="Optional subdirectory name under data/assets/sheets/<clip_id>/ (defaults to bursts_2x5_<fps>fps).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root data directory holding assets/sheets.",
    )


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define 'prepare' (default when omitted), 'batch-prepare', and 'extract-bursts' subcommands."""
    parser = argparse.ArgumentParser(
        description=(
            "Ingest new venue MP4 recordings (S2+), build single-pass multi-grid PTS-badged Contact Sheets, "
            "sparse raw frames & venue overviews, sync/synthesize 2x11 tactile streams, or extract 10/15 fps bursts. "
            "Omitting the subcommand defaults to 'prepare'."
        )
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    prepareParser = subparsers.add_parser(
        "prepare",
        help="Ingest a single MP4 clip in one pass, check SHA-256 deduplication, build grids, and attach tactile.",
    )
    _addPrepareArguments(prepareParser)

    batchParser = subparsers.add_parser(
        "batch-prepare",
        help="Parallel ProcessPoolExecutor ingestion for S2..S25 followed by sequential SQLite + S1..S25 tactile sync.",
    )
    _addBatchPrepareArguments(batchParser)

    burstParser = subparsers.add_parser(
        "extract-bursts",
        help="Extract 2x5 high-frequency (10 or 15 fps) boundary strips around candidate timestamps.",
    )
    _addExtractBurstsArguments(burstParser)

    return parser


def normalizeCliArgv(argv: list[str] | None) -> list[str]:
    """Route omitted subcommand invocations (e.g. '--video ... --clip-id S2') to 'prepare'."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        return tokens
    known = {"prepare", "batch-prepare", "extract-bursts"}
    if tokens[0] in known or tokens[0] in {"-h", "--help"}:
        return tokens
    if any(tok in known for tok in tokens):
        return tokens
    return ["prepare", *tokens]


def runCli(argv: list[str] | None = None) -> int:
    """Parse arguments and execute single/batch venue preparation or high-frequency burst extraction."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    normalizedArgv = normalizeCliArgv(argv)
    args = buildArgumentParser().parse_args(normalizedArgv)

    if args.subcommand == "prepare":
        persistedClip, tactileRecord, summaries = prepareVenueClip(
            videoPath=args.video,
            clipId=args.clip_id,
            title=args.title,
            tactileLogPath=args.tactile_log,
            publishOffsetSeconds=args.publish_offset_s,
            artifactsRootDir=args.artifacts_dir,
            maxDurationSeconds=args.max_duration_s,
            sampleRateHz=args.sample_rate_hz,
            randomSeed=args.seed,
        )
        logger.info(
            "Prepared clip %s | sha256=%s | duration=%.3fs | %dx%d | fps=%s | "
            "tactile=%s (%d samples @ %.2f Hz)",
            persistedClip.clipId,
            persistedClip.sha256,
            persistedClip.durationSeconds,
            persistedClip.width,
            persistedClip.height,
            persistedClip.fpsFraction,
            tactileRecord.sourceLabel,
            tactileRecord.diagnostics.totalSamples,
            tactileRecord.sampleRateHz,
        )
        print(
            json.dumps(
                {
                    "clip_id": persistedClip.clipId,
                    "sha256": persistedClip.sha256,
                    "duration_s": persistedClip.durationSeconds,
                    "width": persistedClip.width,
                    "height": persistedClip.height,
                    "fps_fraction": persistedClip.fpsFraction,
                    "tactile_source": tactileRecord.sourceLabel,
                    "tactile_samples": tactileRecord.diagnostics.totalSamples,
                    "variants": summaries,
                },
                indent=2,
            )
        )
        return 0

    if args.subcommand == "batch-prepare":
        clipFilter = set(args.clip_ids) if args.clip_ids else None
        result = batchPrepareVenueClips(
            videoDir=args.video_dir,
            artifactsRootDir=args.artifacts_dir,
            maxDurationSeconds=args.max_duration_s,
            maxWorkers=args.workers,
            sampleRateHz=args.sample_rate_hz,
            baseSeed=args.seed,
            clipIdsFilter=clipFilter,
            syncS1TactileIfMissing=True,
            resume=bool(args.resume),
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.subcommand == "extract-bursts":
        windows = parseWindowsSpec(args.windows)
        result = extractBoundaryBursts(
            clipId=args.clip_id,
            videoPath=args.video,
            windows=windows,
            fps=float(args.fps),
            outSubdir=args.out_subdir,
            artifactsRootDir=args.artifacts_dir,
        )
        print(json.dumps(result, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(runCli())
