"""Video container diagnostics, multi-rate frame extraction, and Contact-Sheet builder."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import logging
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.schema.annotations import (
    ClipRecord,
    ContactSheetItem,
    EvidenceFrameRef,
    GranularityMode,
    ResolutionTier,
    SampledFrameMeta,
    SamplingSummary,
)

logger = logging.getLogger(__name__)

RESOLUTION_DIMENSIONS: dict[ResolutionTier, tuple[int, int] | None] = {
    "1920x1080": (1920, 1080),
    "640x360": (640, 360),
    "320x200": (320, 200),
    "native": None,
}
DEFAULT_JPEG_QUALITY = 85
HEADER_BAR_HEIGHT_PX = 22
SHA256_CHUNK_BYTES = 1024 * 1024


class ContactSheetBuilder:
    """Composes sampled video frames into timestamp-stamped R x C Contact Sheets."""

    @staticmethod
    def buildSheetsFromFrames(
        frames: list[SampledFrameMeta],
        framesBaseDir: Path,
        outputDir: Path,
        relativePrefix: str,
        resolutionTier: ResolutionTier,
        gridColumns: int = 5,
        gridRows: int = 3,
    ) -> list[ContactSheetItem]:
        """Tile ordered SampledFrameMeta items into R x C composite JPEG sheets."""
        if gridColumns < 1 or gridRows < 1:
            raise ValueError("Contact-sheet gridColumns and gridRows must be >= 1.")
        if not frames:
            return []

        outputDir.mkdir(parents=True, exist_ok=True)
        tilesPerSheet = gridColumns * gridRows
        sheets: list[ContactSheetItem] = []

        firstImgPath = framesBaseDir / Path(frames[0].imagePath).name
        with Image.open(firstImgPath) as sampleImg:
            tileWidth, tileHeight = sampleImg.size

        cellHeight = tileHeight + HEADER_BAR_HEIGHT_PX
        canvasWidth = tileWidth * gridColumns
        canvasHeight = cellHeight * gridRows

        for sheetIdx, startOffset in enumerate(range(0, len(frames), tilesPerSheet)):
            batch = frames[startOffset : startOffset + tilesPerSheet]
            canvas = Image.new("RGB", (canvasWidth, canvasHeight), color=(14, 17, 20))
            drawer = ImageDraw.Draw(canvas)

            tileRefs: list[EvidenceFrameRef] = []
            for localIdx, frameMeta in enumerate(batch):
                colIdx = localIdx % gridColumns
                rowIdx = localIdx // gridColumns
                xOrigin = colIdx * tileWidth
                yOrigin = rowIdx * cellHeight

                # NOTE: Burning exact frame_index and timestamp directly above each tile
                # prevents VLM off-by-one tile counting errors during dense 10-frame bursts.
                drawer.rectangle(
                    [xOrigin, yOrigin, xOrigin + tileWidth - 1, yOrigin + HEADER_BAR_HEIGHT_PX - 1],
                    fill=(24, 30, 38),
                )
                bannerText = (
                    f"#{localIdx + 1:02d} | f{frameMeta.frameIndex:06d} | "
                    f"{frameMeta.timeSeconds:.2f}s"
                )
                drawer.text(
                    (xOrigin + 6, yOrigin + 4),
                    bannerText,
                    fill=(232, 234, 237),
                )

                frameDiskPath = framesBaseDir / Path(frameMeta.imagePath).name
                with Image.open(frameDiskPath) as tileImg:
                    canvas.paste(tileImg.convert("RGB"), (xOrigin, yOrigin + HEADER_BAR_HEIGHT_PX))

                tileRefs.append(
                    EvidenceFrameRef(
                        frameIndex=frameMeta.frameIndex,
                        timeSeconds=frameMeta.timeSeconds,
                        sourcePtsSeconds=frameMeta.sourcePtsSeconds,
                        imagePath=frameMeta.imagePath,
                    )
                )

            sheetFilename = f"sheet_{sheetIdx:04d}.jpg"
            sheetDiskPath = outputDir / sheetFilename
            canvas.save(sheetDiskPath, format="JPEG", quality=DEFAULT_JPEG_QUALITY)

            sheets.append(
                ContactSheetItem(
                    sheetIndex=sheetIdx,
                    imagePath=f"{relativePrefix}/{sheetFilename}",
                    resolutionTier=resolutionTier,
                    gridColumns=gridColumns,
                    gridRows=gridRows,
                    startSeconds=batch[0].timeSeconds,
                    endSeconds=batch[-1].timeSeconds,
                    tileFrames=tileRefs,
                )
            )

        logger.info(
            "Built %d contact sheets (%dx%d) at %s in %s",
            len(sheets),
            gridColumns,
            gridRows,
            resolutionTier,
            outputDir,
        )
        return sheets


class VideoIngestionService:
    """Extracts container PTS diagnostics, multi-rate JPEG frames, and Contact Sheets."""

    def __init__(self, artifactsRootDir: Path) -> None:
        """Initialize ingestion service with a managed local artifact directory."""
        self.artifactsRootDir = artifactsRootDir.resolve()
        self.artifactsRootDir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def computeFileSha256(videoPath: Path) -> str:
        """Compute cryptographic SHA-256 digest of a video file in streaming chunks."""
        digest = hashlib.sha256()
        with videoPath.open("rb") as handle:
            while True:
                chunk = handle.read(SHA256_CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def verifyVideoHash(cls, videoPath: Path, expectedSha256: str) -> bool:
        """Stage 1 Hash Verification: confirm local MP4 matches its expected SHA-256 digest."""
        resolved = videoPath.resolve()
        if not resolved.is_file() or not expectedSha256:
            return False
        actual = cls.computeFileSha256(resolved)
        return actual.lower() == expectedSha256.strip().lower()

    def ingestVideoClip(
        self,
        videoPath: Path,
        clipId: str,
        title: str | None = None,
        granularityMode: str = "content-driven",
        resolutionTier: ResolutionTier = "640x360",
        buildContactSheets: bool = True,
        gridColumns: int = 5,
        gridRows: int = 3,
        maxDurationSeconds: float | None = None,
    ) -> ClipRecord:
        """Profile MP4 container, extract visual observation frames, and build Contact Sheets."""
        resolvedVideo = videoPath.resolve()
        if not resolvedVideo.is_file():
            raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

        sha256Hex = self.computeFileSha256(resolvedVideo)
        capture = cv2.VideoCapture(str(resolvedVideo))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")

        try:
            nativeWidth = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            nativeHeight = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            nominalFps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
            reportedFrameCount = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fpsRational = Fraction(nominalFps).limit_denominator(1001)
            fpsFractionStr = f"{fpsRational.numerator}/{fpsRational.denominator}"

            targetIndices, selectionReason = self._computeTargetFrameIndices(
                totalFrames=reportedFrameCount,
                fps=nominalFps,
                granularityMode=granularityMode,
                maxDurationSeconds=maxDurationSeconds,
            )
            targetIndexSet = set(targetIndices)

            framesRelativeDir = f"assets/frames/{clipId}/{granularityMode}_{resolutionTier}"
            framesOutputDir = self.artifactsRootDir / framesRelativeDir
            framesOutputDir.mkdir(parents=True, exist_ok=True)

            sampledFrames: list[SampledFrameMeta] = []
            decodedCount = 0
            sourceStartPts: float | None = None
            previousPts: float | None = None
            minInterval = math.inf
            maxInterval = 0.0
            nonincreasingCount = 0
            lastPtsSeconds = 0.0

            maxFrameLimit = (
                int(math.ceil(maxDurationSeconds * nominalFps))
                if maxDurationSeconds is not None
                else None
            )

            while True:
                if maxFrameLimit is not None and decodedCount > maxFrameLimit:
                    break
                ok, bgrFrame = capture.read()
                if not ok:
                    break

                rawPtsMs = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                # NOTE: Fallback to nominal frame index / fps if container reports 0ms after frame 0.
                ptsSec = (
                    rawPtsMs / 1000.0
                    if (decodedCount == 0 or rawPtsMs > 0.0)
                    else decodedCount / nominalFps
                )

                if sourceStartPts is None:
                    sourceStartPts = ptsSec
                normalizedTimeSec = max(0.0, ptsSec - sourceStartPts)

                if previousPts is not None:
                    delta = ptsSec - previousPts
                    if delta <= 0.0:
                        nonincreasingCount += 1
                    else:
                        minInterval = min(minInterval, delta)
                        maxInterval = max(maxInterval, delta)
                previousPts = ptsSec
                lastPtsSeconds = normalizedTimeSec

                if decodedCount in targetIndexSet:
                    resizedBgr = self._resizeFrame(bgrFrame, resolutionTier)
                    meanLuma = float(cv2.cvtColor(resizedBgr, cv2.COLOR_BGR2GRAY).mean())
                    frameFilename = f"f{decodedCount:08d}.jpg"
                    frameDiskPath = framesOutputDir / frameFilename
                    if not frameDiskPath.exists():
                        # NOTE: cv2.imwrite fails silently on Windows paths containing
                        # non-ASCII directories (e.g., OneDrive Unicode folders); encoding
                        # to an in-memory buffer and writing via pathlib is UTF-16 safe.
                        encodeOk, encodedBuffer = cv2.imencode(
                            ".jpg",
                            resizedBgr,
                            [int(cv2.IMWRITE_JPEG_QUALITY), DEFAULT_JPEG_QUALITY],
                        )
                        if not encodeOk:
                            raise RuntimeError(
                                f"Failed to JPEG-encode frame {decodedCount} for {clipId}"
                            )
                        frameDiskPath.write_bytes(encodedBuffer.tobytes())

                    sampledFrames.append(
                        SampledFrameMeta(
                            frameIndex=decodedCount,
                            timeSeconds=round(normalizedTimeSec, 6),
                            sourcePtsSeconds=round(ptsSec, 6),
                            imagePath=f"{framesRelativeDir}/{frameFilename}",
                            selectionReason=selectionReason,
                            meanLuma=round(meanLuma, 3),
                            visuallyReviewed=False,
                        )
                    )

                decodedCount += 1
        finally:
            capture.release()

        totalSourceFrames = reportedFrameCount if maxDurationSeconds is None else decodedCount
        effectiveDuration = (
            round(reportedFrameCount / nominalFps, 6)
            if maxDurationSeconds is None and reportedFrameCount > 0
            else round(max(lastPtsSeconds, decodedCount / nominalFps), 6)
        )
        safeMinInterval = 0.0 if math.isinf(minInterval) else round(minInterval, 6)

        contactSheets: list[ContactSheetItem] = []
        if buildContactSheets and sampledFrames:
            sheetsRelativeDir = f"assets/sheets/{clipId}/{granularityMode}_{resolutionTier}"
            sheetsOutputDir = self.artifactsRootDir / sheetsRelativeDir
            contactSheets = ContactSheetBuilder.buildSheetsFromFrames(
                frames=sampledFrames,
                framesBaseDir=framesOutputDir,
                outputDir=sheetsOutputDir,
                relativePrefix=sheetsRelativeDir,
                resolutionTier=resolutionTier,
                gridColumns=gridColumns,
                gridRows=gridRows,
            )

        logger.info(
            "Ingested clip %s (%s): %.2fs, %dx%d, %d sampled frames, %d contact sheets",
            clipId,
            resolvedVideo.name,
            effectiveDuration,
            nativeWidth,
            nativeHeight,
            len(sampledFrames),
            len(contactSheets),
        )

        return ClipRecord(
            clipId=clipId,
            title=title or resolvedVideo.stem,
            sourceUri=resolvedVideo.as_posix(),
            sha256=sha256Hex,
            durationSeconds=effectiveDuration,
            width=nativeWidth,
            height=nativeHeight,
            fpsFraction=fpsFractionStr,
            decodedFrameCount=max(1, totalSourceFrames),
            audioStreamCount=0,
            sourceStartPtsSeconds=round(sourceStartPts or 0.0, 6),
            playbackTimeOffsetSeconds=round(sourceStartPts or 0.0, 6),
            frameIntervalMinSeconds=safeMinInterval,
            frameIntervalMaxSeconds=round(maxInterval, 6),
            nonincreasingPtsCount=nonincreasingCount,
            sampling=SamplingSummary(
                baseFramesExtracted=sum(
                    1
                    for fr in sampledFrames
                    if fr.selectionReason
                    not in ("dense_transition_candidate", "high_freq_boundary_refinement")
                ),
                denseFramesExtracted=sum(
                    1
                    for fr in sampledFrames
                    if fr.selectionReason
                    in ("dense_transition_candidate", "high_freq_boundary_refinement")
                ),
                sourceFrameCount=max(1, totalSourceFrames),
            ),
            sampledFrames=sampledFrames,
            contactSheets=contactSheets,
            runs=[],
        )

    def extractLocalizedHighFreqFrames(
        self,
        videoPath: Path,
        clipId: str,
        windows: list[tuple[float, float]],
        targetFps: float = 10.0,
        resolutionTier: ResolutionTier = "640x360",
        sourceStartPtsSeconds: float = 0.0,
    ) -> list[SampledFrameMeta]:
        """Stage 7 High-Freq Sampling: extract dense frames strictly around uncertain boundaries."""
        if not windows:
            return []
        resolvedVideo = videoPath.resolve()
        if not resolvedVideo.is_file():
            raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

        capture = cv2.VideoCapture(str(resolvedVideo))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")

        extracted: list[SampledFrameMeta] = []
        try:
            nominalFps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
            reportedFrameCount = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            stepFrames = max(1, int(round(nominalFps / max(1.0, targetFps))))

            # Merge overlapping time windows before computing frame index ranges.
            sortedWins = sorted(
                (max(0.0, float(s)), max(0.0, float(e)))
                for s, e in windows
                if float(e) > float(s)
            )
            mergedWins: list[tuple[float, float]] = []
            for s, e in sortedWins:
                if mergedWins and s <= mergedWins[-1][1] + 0.1:
                    mergedWins[-1] = (mergedWins[-1][0], max(mergedWins[-1][1], e))
                else:
                    mergedWins.append((s, e))

            framesRelativeDir = f"assets/frames/{clipId}/highfreq_{resolutionTier}"
            framesOutputDir = self.artifactsRootDir / framesRelativeDir
            framesOutputDir.mkdir(parents=True, exist_ok=True)

            seenIndices: set[int] = set()
            for winStart, winEnd in mergedWins:
                startFrame = max(0, min(reportedFrameCount - 1, int(math.floor(winStart * nominalFps))))
                endFrame = max(startFrame, min(reportedFrameCount - 1, int(math.ceil(winEnd * nominalFps))))
                targetIndices = list(range(startFrame, endFrame + 1, stepFrames))
                if endFrame not in targetIndices:
                    targetIndices.append(endFrame)

                missingIndices = [
                    idx
                    for idx in targetIndices
                    if idx not in seenIndices
                    and not (framesOutputDir / f"f{idx:08d}.jpg").is_file()
                ]

                # Populate already-cached frames directly from disk without decoding video again.
                cachedReady: dict[int, SampledFrameMeta] = {}
                for idx in targetIndices:
                    if idx in seenIndices:
                        continue
                    frameFilename = f"f{idx:08d}.jpg"
                    frameDiskPath = framesOutputDir / frameFilename
                    if frameDiskPath.is_file():
                        rawBytes = np.frombuffer(frameDiskPath.read_bytes(), dtype=np.uint8)
                        grayImg = cv2.imdecode(rawBytes, cv2.IMREAD_GRAYSCALE)
                        meanLuma = float(grayImg.mean()) if grayImg is not None else 0.0
                        ptsSec = round(idx / nominalFps + sourceStartPtsSeconds, 6)
                        normTime = round(max(0.0, ptsSec - sourceStartPtsSeconds), 6)
                        cachedReady[idx] = SampledFrameMeta(
                            frameIndex=idx,
                            timeSeconds=normTime,
                            sourcePtsSeconds=ptsSec,
                            imagePath=f"{framesRelativeDir}/{frameFilename}",
                            selectionReason="high_freq_boundary_refinement",
                            meanLuma=round(meanLuma, 3),
                            visuallyReviewed=False,
                        )

                if missingIndices:
                    missingSet = set(missingIndices)
                    firstMissing = min(missingIndices)
                    lastMissing = max(missingIndices)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, float(firstMissing))
                    cursorIdx = firstMissing
                    while cursorIdx <= lastMissing:
                        ok, bgrFrame = capture.read()
                        if not ok:
                            break
                        if cursorIdx in missingSet:
                            rawPtsMs = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                            ptsSec = (
                                rawPtsMs / 1000.0
                                if (cursorIdx == 0 or rawPtsMs > 0.0)
                                else cursorIdx / nominalFps + sourceStartPtsSeconds
                            )
                            normTime = max(0.0, ptsSec - sourceStartPtsSeconds)
                            resizedBgr = self._resizeFrame(bgrFrame, resolutionTier)
                            meanLuma = float(cv2.cvtColor(resizedBgr, cv2.COLOR_BGR2GRAY).mean())
                            frameFilename = f"f{cursorIdx:08d}.jpg"
                            frameDiskPath = framesOutputDir / frameFilename
                            encodeOk, encodedBuffer = cv2.imencode(
                                ".jpg",
                                resizedBgr,
                                [int(cv2.IMWRITE_JPEG_QUALITY), DEFAULT_JPEG_QUALITY],
                            )
                            if not encodeOk:
                                raise RuntimeError(
                                    f"Failed to JPEG-encode high-freq frame {cursorIdx} for {clipId}"
                                )
                            frameDiskPath.write_bytes(encodedBuffer.tobytes())
                            cachedReady[cursorIdx] = SampledFrameMeta(
                                frameIndex=cursorIdx,
                                timeSeconds=round(normTime, 6),
                                sourcePtsSeconds=round(ptsSec, 6),
                                imagePath=f"{framesRelativeDir}/{frameFilename}",
                                selectionReason="high_freq_boundary_refinement",
                                meanLuma=round(meanLuma, 3),
                                visuallyReviewed=False,
                            )
                        cursorIdx += 1

                for idx in targetIndices:
                    if idx not in seenIndices and idx in cachedReady:
                        seenIndices.add(idx)
                        extracted.append(cachedReady[idx])
        finally:
            capture.release()

        extracted.sort(key=lambda fr: fr.frameIndex)
        return extracted

    @staticmethod
    def _computeTargetFrameIndices(
        totalFrames: int,
        fps: float,
        granularityMode: str = "content-driven",
        maxDurationSeconds: float | None = None,
    ) -> tuple[list[int], str]:
        """Compute visual observation frame indices (strictly evidence—never fixed output intervals)."""
        del granularityMode
        cappedTotal = (
            min(totalFrames, int(math.ceil(maxDurationSeconds * fps)))
            if maxDurationSeconds is not None and totalFrames > 0
            else totalFrames
        )
        effectiveTotal = max(1, cappedTotal)

        # Extract ~3.0 fps coarse observation visual evidence for 5x3 Contact-Sheet stitching.
        stepDense = max(1, round(fps / 3.0))
        indices = list(range(0, effectiveTotal, stepDense))
        if (effectiveTotal - 1) not in indices:
            indices.append(effectiveTotal - 1)
        return indices, "coarse_contact_sheet_sample"

    @staticmethod
    def _resizeFrame(bgrFrame: np.ndarray, resolutionTier: ResolutionTier) -> np.ndarray:
        """Resize a decoded BGR frame to the target resolution tier using area resampling."""
        targetDims = RESOLUTION_DIMENSIONS[resolutionTier]
        if targetDims is None:
            return bgrFrame
        targetWidth, targetHeight = targetDims
        height, width = bgrFrame.shape[:2]
        if width == targetWidth and height == targetHeight:
            return bgrFrame
        return cv2.resize(
            bgrFrame,
            (targetWidth, targetHeight),
            interpolation=cv2.INTER_AREA,
        )
