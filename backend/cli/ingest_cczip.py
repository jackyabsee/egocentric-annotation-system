"""CLI to extract CyberCap MCAP (.cczip) visuo-tactile archives into the annotation system."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from compression import zstd
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
import json
import logging
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import cv2
import imageio_ffmpeg

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository, TactileRepository
from app.schema.annotations import (
    ClipRecord,
    ContactSheetItem,
    SampledFrameMeta,
    SamplingSummary,
)
from app.schema.tactile import TAXELS_PER_HAND
from app.service.ingestion import (
    DEFAULT_JPEG_QUALITY,
    ContactSheetBuilder,
    VideoIngestionService,
)
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.ingest_cczip")

EXPECTED_TAXEL_NAMES: tuple[str, ...] = tuple(f"tactile_{i:02d}" for i in range(TAXELS_PER_HAND))
ADC_MAX_INVERT = 16380
TARGET_STEREO_WIDTH = 3840
TARGET_STEREO_HEIGHT = 1200
PROTECTED_CLIP_IDS: frozenset[str] = frozenset({f"S{i}" for i in range(1, 26)})


@dataclass(frozen=True)
class CczipWorkerTask:
    """Picklable per-archive extraction job for ProcessPoolExecutor."""

    index: int
    clipId: str
    cczipPathStr: str
    dataDirStr: str
    tactileClipsDirStr: str
    tactileLogsDirStr: str
    resume: bool


@dataclass
class CczipWorkerResult:
    """Output produced by worker extraction before main-process DB persistence."""

    clipId: str
    cczipName: str
    clipRecordDict: dict[str, Any]
    jsonlPathStr: str
    metaPathStr: str
    mp4PathStr: str
    fps: float
    videoFrames: int
    leftRawCount: int
    rightRawCount: int
    elapsedSeconds: float


def _readVarint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode an unsigned protobuf base-128 varint starting at pos."""
    value = 0
    shift = 0
    n = len(buf)
    while pos < n:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
    raise ValueError("Truncated varint in Foxglove CompressedVideo payload")


def extractCompressedVideoData(payload: bytes) -> tuple[bytes, str | None]:
    """Extract field 3 (raw bitstream bytes) and optional field 4 (format) from CompressedVideo."""
    pos = 0
    n = len(payload)
    videoBytes = b""
    fmt: str | None = None
    while pos < n:
        tag, pos = _readVarint(payload, pos)
        fieldNum = tag >> 3
        wireType = tag & 0x07
        if wireType == 2:
            length, pos = _readVarint(payload, pos)
            val = payload[pos : pos + length]
            pos += length
            if fieldNum == 3:
                videoBytes = val
            elif fieldNum == 4:
                fmt = val.decode("utf-8", "replace")
        elif wireType == 0:
            _, pos = _readVarint(payload, pos)
        elif wireType == 1:
            pos += 8
        elif wireType == 5:
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wireType} in CompressedVideo")
    return videoBytes, fmt


def _parseGlovePacket(
    rawPayload: bytes,
    pubTimeNs: int,
    handLabel: str,
) -> tuple[int, tuple[int, ...], float] | None:
    """Parse one /cgl/raw or /cgr/raw JSON payload, inverting 11-taxel ADC resistance values."""
    obj = json.loads(rawPayload)
    sensors = obj.get("sensors")
    if not isinstance(sensors, list):
        return None

    byName: dict[str, int] = {}
    for entry in sensors:
        if isinstance(entry, dict):
            name = entry.get("name")
            if isinstance(name, str) and name.startswith("tactile_"):
                byName[name] = int(entry["value"])

    missing = [name for name in EXPECTED_TAXEL_NAMES if name not in byName]
    if missing:
        raise ValueError(
            f"Unexpected tactile sensor set on {handLabel}: missing {missing}, "
            f"found={sorted(byName.keys())}"
        )

    inverted = tuple(
        max(0, min(ADC_MAX_INVERT, ADC_MAX_INVERT - byName[name]))
        for name in EXPECTED_TAXEL_NAMES
    )

    gyro = obj.get("gyro")
    speed = 0.2
    if isinstance(gyro, list) and len(gyro) >= 3:
        g3 = gyro[:3]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in g3):
            mag = math.sqrt(float(g3[0]) ** 2 + float(g3[1]) ** 2 + float(g3[2]) ** 2)
            speed = min(1.5, mag / 4.0)

    return pubTimeNs, inverted, speed


def parseMcapSummary(cczipPath: Path) -> tuple[dict[int, str], list[tuple[int, int]], dict[str, Any]]:
    """Read MCAP v0 summary channels, sorted chunk offsets, and meta.json attachment."""
    size = cczipPath.stat().st_size
    if size < 45:
        raise ValueError(f"MCAP file too small: {cczipPath}")

    with cczipPath.open("rb") as handle:
        if handle.read(8) != b"\x89MCAP0\r\n":
            raise ValueError(f"Invalid MCAP start magic in {cczipPath}")
        handle.seek(size - 8)
        if handle.read(8) != b"\x89MCAP0\r\n":
            raise ValueError(f"Invalid MCAP end magic in {cczipPath}")

        handle.seek(size - 8 - 29)
        fop, _ = struct.unpack("<BQ", handle.read(9))
        if fop != 0x02:
            raise ValueError(f"Expected MCAP Footer opcode 0x02, got {fop:#x} in {cczipPath}")
        summaryStart, summaryOffsetStart, _ = struct.unpack("<QQI", handle.read(20))
        if summaryStart <= 0:
            raise ValueError(f"Missing MCAP summary section in {cczipPath}")

        endPos = summaryOffsetStart if summaryOffsetStart > 0 else (size - 8 - 29)
        handle.seek(summaryStart)

        channels: dict[int, str] = {}
        chunkEntries: list[tuple[int, int]] = []
        metaOffset: int | None = None

        while handle.tell() < endPos:
            hdr = handle.read(9)
            if len(hdr) < 9:
                break
            op, rlen = struct.unpack("<BQ", hdr)
            data = handle.read(rlen)
            if op == 0x04:
                cid, _ = struct.unpack_from("<HH", data, 0)
                tlen, = struct.unpack_from("<I", data, 4)
                channels[cid] = data[8 : 8 + tlen].decode("utf-8", "replace")
            elif op == 0x08:
                msgStartNs, _, chkOff, _, _ = struct.unpack_from("<QQQQI", data, 0)
                chunkEntries.append((msgStartNs, chkOff))
            elif op == 0x0A:
                attOff = struct.unpack_from("<Q", data, 0)[0]
                nlen = struct.unpack_from("<I", data, 40)[0]
                aname = data[44 : 44 + nlen].decode("utf-8", "replace")
                if aname == "meta.json":
                    metaOffset = attOff

        # Sort by physical chunk offset (not msgStartNs) so merged CyberCap streams stay in exact video frame sequence.
        chunkEntries.sort(key=lambda pair: pair[1])

        metaJson: dict[str, Any] = {}
        if metaOffset is not None:
            handle.seek(metaOffset)
            aop, arlen = struct.unpack("<BQ", handle.read(9))
            if aop != 0x09:
                raise ValueError(f"Expected Attachment opcode 0x09 at {metaOffset}, got {aop:#x}")
            adata = handle.read(arlen)
            pos = 16
            nl, = struct.unpack_from("<I", adata, pos)
            pos += 4 + nl
            ml, = struct.unpack_from("<I", adata, pos)
            pos += 4 + ml
            dl, = struct.unpack_from("<Q", adata, pos)
            pos += 8
            metaJson = json.loads(adata[pos : pos + dl].decode("utf-8"))

    return channels, chunkEntries, metaJson


def streamMcapArchive(
    cczipPath: Path,
    h265OutPath: Path | None,
) -> tuple[dict[str, Any], int | None, int | None, int, list[tuple[int, tuple[int, ...], float]], list[tuple[int, tuple[int, ...], float]]]:
    """Stream MCAP chunks in order, optionally dumping Annex-B HEVC and collecting glove samples."""
    channels, chunkEntries, metaJson = parseMcapSummary(cczipPath)

    v0Ns: int | None = None
    vEndNs: int | None = None
    videoFrames = 0
    leftPackets: list[tuple[int, tuple[int, ...], float]] = []
    rightPackets: list[tuple[int, tuple[int, ...], float]] = []

    h265Handle = h265OutPath.open("wb") if h265OutPath is not None else None
    try:
        with cczipPath.open("rb") as mcapFile:
            for _, chkOff in chunkEntries:
                mcapFile.seek(chkOff)
                op, rlen = struct.unpack("<BQ", mcapFile.read(9))
                if op != 0x06:
                    raise ValueError(f"Expected Chunk opcode 0x06 at {chkOff}, got {op:#x}")
                cdata = mcapFile.read(rlen)

                pos = 28
                clen, = struct.unpack_from("<I", cdata, pos)
                pos += 4
                comp = cdata[pos : pos + clen].decode("utf-8", "replace")
                pos += clen
                blen, = struct.unpack_from("<Q", cdata, pos)
                pos += 8
                compressedPayload = cdata[pos : pos + blen]

                if comp == "zstd":
                    rawRecords = zstd.decompress(compressedPayload)
                elif comp == "":
                    rawRecords = compressedPayload
                else:
                    raise ValueError(f"Unsupported MCAP chunk compression {comp!r} in {cczipPath}")

                rp = 0
                totalRaw = len(rawRecords)
                while rp < totalRaw:
                    rop, rrl = struct.unpack_from("<BQ", rawRecords, rp)
                    rp += 9
                    rbody = rawRecords[rp : rp + rrl]
                    rp += rrl
                    if rop != 0x05:
                        continue

                    cid, _, _, pubTimeNs = struct.unpack_from("<HIQQ", rbody, 0)
                    topic = channels.get(cid, "")
                    payload = rbody[22:]

                    if topic == "/camera/front/image_raw/compressed":
                        if v0Ns is None or pubTimeNs < v0Ns:
                            v0Ns = pubTimeNs
                        if vEndNs is None or pubTimeNs > vEndNs:
                            vEndNs = pubTimeNs
                        videoFrames += 1
                        if h265Handle is not None:
                            nalBytes, _ = extractCompressedVideoData(payload)
                            if nalBytes:
                                h265Handle.write(nalBytes)
                    elif topic == "/cgl/raw":
                        pkt = _parseGlovePacket(payload, pubTimeNs, handLabel="left (/cgl/raw)")
                        if pkt is not None:
                            leftPackets.append(pkt)
                    elif topic == "/cgr/raw":
                        pkt = _parseGlovePacket(payload, pubTimeNs, handLabel="right (/cgr/raw)")
                        if pkt is not None:
                            rightPackets.append(pkt)
    finally:
        if h265Handle is not None:
            h265Handle.close()

    return metaJson, v0Ns, vEndNs, videoFrames, leftPackets, rightPackets


def buildAlignedTactileJsonl(
    leftPackets: list[tuple[int, tuple[int, ...], float]],
    rightPackets: list[tuple[int, tuple[int, ...], float]],
    v0Ns: int,
    durationSeconds: float,
    jsonlOutPath: Path,
) -> tuple[float, int]:
    """Align asynchronous left/right glove packets onto a uniform tick grid and write JSONL."""
    targetHz = 10.0
    if durationSeconds * targetHz > 6000.0:
        targetHz = round(6000.0 / durationSeconds, 3)
    dtSec = 1.0 / targetHz
    halfDt = dtSec * 0.5

    leftSorted = sorted(
        (((pubNs - v0Ns) / 1e9, vals, spd) for pubNs, vals, spd in leftPackets),
        key=lambda item: item[0],
    )
    rightSorted = sorted(
        (((pubNs - v0Ns) / 1e9, vals, spd) for pubNs, vals, spd in rightPackets),
        key=lambda item: item[0],
    )
    leftTimes = [item[0] for item in leftSorted]
    rightTimes = [item[0] for item in rightSorted]

    def sampleHandAtTick(
        sortedPkts: list[tuple[float, tuple[int, ...], float]],
        timesList: list[float],
        tickSec: float,
    ) -> tuple[list[int], float]:
        if not sortedPkts:
            return [0] * TAXELS_PER_HAND, 0.2

        lo = bisect_left(timesList, tickSec - halfDt)
        hi = bisect_right(timesList, tickSec + halfDt)
        if lo < hi:
            windowSlice = sortedPkts[lo:hi]
            maxAdc = [
                max(pkt[1][k] for pkt in windowSlice)
                for k in range(TAXELS_PER_HAND)
            ]
            meanSpeed = sum(pkt[2] for pkt in windowSlice) / len(windowSlice)
            return maxAdc, meanSpeed

        pos = bisect_left(timesList, tickSec)
        bestIdx = -1
        bestDist = 0.500001
        for candIdx in (pos - 1, pos):
            if 0 <= candIdx < len(sortedPkts):
                dist = abs(timesList[candIdx] - tickSec)
                if dist < bestDist:
                    bestDist = dist
                    bestIdx = candIdx
        if bestIdx >= 0:
            _, vals, spd = sortedPkts[bestIdx]
            return list(vals), spd
        return [0] * TAXELS_PER_HAND, 0.2

    totalTicks = max(2, int(math.floor(durationSeconds * targetHz)))
    jsonlOutPath.parent.mkdir(parents=True, exist_ok=True)
    with jsonlOutPath.open("w", encoding="utf-8", newline="\n") as handle:
        for tickIdx in range(totalTicks):
            tSec = round(tickIdx / targetHz, 4)
            if tSec >= durationSeconds:
                break
            lAdc, lSpeed = sampleHandAtTick(leftSorted, leftTimes, tSec)
            rAdc, rSpeed = sampleHandAtTick(rightSorted, rightTimes, tSec)
            row = {
                "publish_time_s": tSec,
                "left_adc": lAdc,
                "right_adc": rAdc,
                "left_visual_overlap": 0.5,
                "right_visual_overlap": 0.5,
                "left_wrist_speed": round(lSpeed, 3),
                "right_wrist_speed": round(rSpeed, 3),
            }
            handle.write(json.dumps(row) + "\n")

    return targetHz, totalTicks


def buildClipTitle(metaJson: dict[str, Any], durationSeconds: float) -> str:
    """Build descriptive clip title from meta.json environment and segment_tasks."""
    envName = str(metaJson.get("environment", {}).get("environment") or "Unknown Venue").strip()
    segTasks = metaJson.get("segment_tasks") or []

    uniqueTasks: list[str] = []
    uniqueScenes: list[str] = []
    for item in segTasks:
        if not isinstance(item, dict):
            continue
        tName = str(item.get("task_name") or "").strip()
        if tName:
            formattedTask = tName.title()
            if formattedTask not in uniqueTasks:
                uniqueTasks.append(formattedTask)
        sName = str(item.get("scene") or "").strip()
        if sName:
            formattedScene = sName.title()
            if formattedScene not in uniqueScenes:
                uniqueScenes.append(formattedScene)

    taskStr = ", ".join(uniqueTasks) if uniqueTasks else "Manipulation Recording"
    sceneStr = ", ".join(uniqueScenes) if uniqueScenes else "Capture Area"
    return f"[{envName}] {taskStr} ({sceneStr}, {int(round(durationSeconds))}s, Real 2x11 Tactile)"


def _inspectExistingMp4(mp4Path: Path) -> tuple[bool, float, int]:
    """Check whether an existing transcoded left-eye MP4 is valid 1280x800 with frames."""
    if not mp4Path.is_file() or mp4Path.stat().st_size <= 0:
        return False, 0.0, 0
    cap = cv2.VideoCapture(str(mp4Path))
    try:
        if not cap.isOpened():
            return False, 0.0, 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width != 1280 or height != 800 or frameCount <= 0 or fps <= 0.0:
            return False, 0.0, 0
        ok, _ = cap.read()
        if not ok:
            return False, 0.0, 0
        return True, frameCount / fps, frameCount
    finally:
        cap.release()


def _transcodeH265ToLeftEyeMp4(
    h265TempPath: Path,
    fps: float,
    destMp4Path: Path,
    tempDir: Path,
) -> tuple[float, int]:
    """Validate 3840x1200 stereo HEVC stream and transcode left eye to 1280x800 H.264 MP4."""
    probeCap = cv2.VideoCapture(str(h265TempPath))
    try:
        if not probeCap.isOpened():
            raise RuntimeError(f"OpenCV could not open raw HEVC stream {h265TempPath}")
        ok, frame0 = probeCap.read()
        if not ok or frame0 is None:
            raise RuntimeError(f"Failed to decode first frame from HEVC stream {h265TempPath}")
        nativeH, nativeW = frame0.shape[:2]
        if (nativeW, nativeH) != (TARGET_STEREO_WIDTH, TARGET_STEREO_HEIGHT):
            raise ValueError(
                f"Expected stereo {TARGET_STEREO_WIDTH}x{TARGET_STEREO_HEIGHT} HEVC, "
                f"got {nativeW}x{nativeH}"
            )
    finally:
        probeCap.release()

    ffmpegExe = imageio_ffmpeg.get_ffmpeg_exe()
    tmpMp4 = tempDir / "left_eye.mp4"
    qsvCmd = [
        ffmpegExe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-hwaccel",
        "auto",
        "-framerate",
        f"{fps:.3f}",
        "-i",
        str(h265TempPath),
        "-vf",
        "crop=iw/2:ih:0:0,scale=1280:800,format=nv12",
        "-c:v",
        "h264_qsv",
        "-preset",
        "veryfast",
        "-global_quality",
        "24",
        "-movflags",
        "+faststart",
        str(tmpMp4),
    ]
    proc = subprocess.run(qsvCmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmpMp4.is_file() or tmpMp4.stat().st_size <= 0:
        logger.warning(
            "h264_qsv failed (exit=%s), falling back to libx264 ultrafast: %s",
            proc.returncode,
            (proc.stderr or "").strip()[-400:],
        )
        if tmpMp4.is_file():
            tmpMp4.unlink()
        x264Cmd = [
            ffmpegExe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            f"{fps:.3f}",
            "-i",
            str(h265TempPath),
            "-vf",
            "crop=iw/2:ih:0:0,scale=1280:800",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmpMp4),
        ]
        proc = subprocess.run(x264Cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmpMp4.is_file() or tmpMp4.stat().st_size <= 0:
            stderrTail = (proc.stderr or "")[-1200:]
            raise RuntimeError(
                f"ffmpeg transcode failed (exit={proc.returncode}):\n{stderrTail}"
            )

    destMp4Path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmpMp4), str(destMp4Path))
    valid, durSec, mp4Frames = _inspectExistingMp4(destMp4Path)
    if not valid:
        raise RuntimeError(f"Produced invalid MP4 after transcode: {destMp4Path}")
    return durSec, mp4Frames


def _ingestVideoClipFast(
    mp4Path: Path,
    clipId: str,
    title: str,
    dataDir: Path,
) -> ClipRecord:
    """Fast selective grab()+retrieve() clone of VideoIngestionService.ingestVideoClip()."""
    resolvedVideo = mp4Path.resolve()
    if not resolvedVideo.is_file():
        raise FileNotFoundError(f"Video file does not exist: {resolvedVideo}")

    sha256Hex = VideoIngestionService.computeFileSha256(resolvedVideo)
    capture = cv2.VideoCapture(str(resolvedVideo))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV failed to open video stream: {resolvedVideo}")

    artifactsRoot = dataDir.resolve()
    granularityMode = "content-driven"
    resolutionTier = "640x360"
    try:
        nativeWidth = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        nativeHeight = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominalFps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        reportedFrameCount = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fpsRational = Fraction(nominalFps).limit_denominator(1001)
        fpsFractionStr = f"{fpsRational.numerator}/{fpsRational.denominator}"

        targetIndices, selectionReason = VideoIngestionService._computeTargetFrameIndices(
            totalFrames=reportedFrameCount,
            fps=nominalFps,
            granularityMode=granularityMode,
            maxDurationSeconds=None,
        )
        targetIndexSet = set(targetIndices)

        framesRelativeDir = f"assets/frames/{clipId}/{granularityMode}_{resolutionTier}"
        framesOutputDir = artifactsRoot / framesRelativeDir
        framesOutputDir.mkdir(parents=True, exist_ok=True)

        sampledFrames: list[SampledFrameMeta] = []
        decodedCount = 0
        sourceStartPts: float | None = None
        previousPts: float | None = None
        minInterval = math.inf
        maxInterval = 0.0
        nonincreasingCount = 0

        while capture.grab():
            rawPtsMs = float(capture.get(cv2.CAP_PROP_POS_MSEC))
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

            if decodedCount in targetIndexSet:
                okRet, bgrFrame = capture.retrieve()
                if not okRet or bgrFrame is None:
                    break
                resizedBgr = VideoIngestionService._resizeFrame(bgrFrame, resolutionTier)
                meanLuma = float(cv2.cvtColor(resizedBgr, cv2.COLOR_BGR2GRAY).mean())
                frameFilename = f"f{decodedCount:08d}.jpg"
                frameDiskPath = framesOutputDir / frameFilename
                if not frameDiskPath.exists():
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

    totalSourceFrames = max(reportedFrameCount, decodedCount)
    effectiveDuration = (
        round(reportedFrameCount / nominalFps, 6)
        if reportedFrameCount > 0
        else round(decodedCount / nominalFps, 6)
    )
    safeMinInterval = 0.0 if math.isinf(minInterval) else round(minInterval, 6)

    contactSheets: list[ContactSheetItem] = []
    if sampledFrames:
        sheetsRelativeDir = f"assets/sheets/{clipId}/{granularityMode}_{resolutionTier}"
        sheetsOutputDir = artifactsRoot / sheetsRelativeDir
        contactSheets = ContactSheetBuilder.buildSheetsFromFrames(
            frames=sampledFrames,
            framesBaseDir=framesOutputDir,
            outputDir=sheetsOutputDir,
            relativePrefix=sheetsRelativeDir,
            resolutionTier=resolutionTier,
            gridColumns=5,
            gridRows=3,
        )

    return ClipRecord(
        clipId=clipId,
        title=title,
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
            baseFramesExtracted=len(sampledFrames),
            denseFramesExtracted=0,
            sourceFrameCount=max(1, totalSourceFrames),
        ),
        sampledFrames=sampledFrames,
        contactSheets=contactSheets,
        runs=[],
    )


def processSingleCczipWorker(task: CczipWorkerTask) -> CczipWorkerResult:
    """Worker entrypoint: unpack one .cczip, transcode left-eye MP4, align tactile, build assets."""
    tStart = time.perf_counter()
    cczipPath = Path(task.cczipPathStr)
    hash12 = cczipPath.stem[:12]

    tactileClipsDir = Path(task.tactileClipsDirStr)
    tactileLogsDir = Path(task.tactileLogsDirStr)
    tactileClipsDir.mkdir(parents=True, exist_ok=True)
    tactileLogsDir.mkdir(parents=True, exist_ok=True)

    mp4Path = tactileClipsDir / f"{task.clipId}_{hash12}.mp4"
    metaPath = tactileLogsDir / f"{task.clipId}_{hash12}_meta.json"
    jsonlPath = tactileLogsDir / f"{task.clipId}_{hash12}_tactile.jsonl"

    mp4Valid, mp4DurSec, _ = (
        _inspectExistingMp4(mp4Path) if task.resume else (False, 0.0, 0)
    )
    needGloveJsonl = not (task.resume and jsonlPath.is_file() and jsonlPath.stat().st_size > 0 and metaPath.is_file())

    leftCount = 0
    rightCount = 0
    fps = 30.0
    videoFrames = 0

    if not mp4Valid or needGloveJsonl:
        with tempfile.TemporaryDirectory(prefix="cczip_") as tmpDirStr:
            tmpDir = Path(tmpDirStr)
            h265TempPath = (tmpDir / "front.h265") if not mp4Valid else None
            metaJson, v0Ns, vEndNs, videoFrames, leftPkts, rightPkts = streamMcapArchive(
                cczipPath=cczipPath,
                h265OutPath=h265TempPath,
            )
            if v0Ns is None or videoFrames <= 0:
                raise RuntimeError(f"No video frames found in {cczipPath}")

            videoInfoMap = (
                metaJson.get("file_info", {})
                .get(cczipPath.name, {})
                .get("video_info", {})
            )
            frontInfo = videoInfoMap.get("/camera/front/image_raw/compressed", {})
            codec = str(frontInfo.get("codec") or "").lower()
            if codec and codec != "hevc":
                raise ValueError(f"Expected codec 'hevc' in {cczipPath.name}, got {codec!r}")

            metaFps = float(frontInfo.get("fps") or 0.0)
            if metaFps > 0.0:
                fps = metaFps
            elif vEndNs is not None and vEndNs > v0Ns:
                fps = max(1.0, videoFrames / ((vEndNs - v0Ns) / 1e9))

            if not mp4Valid:
                assert h265TempPath is not None
                mp4DurSec, videoFrames = _transcodeH265ToLeftEyeMp4(
                    h265TempPath=h265TempPath,
                    fps=fps,
                    destMp4Path=mp4Path,
                    tempDir=tmpDir,
                )

            metaPath.write_text(
                json.dumps(metaJson, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            leftCount = len(leftPkts)
            rightCount = len(rightPkts)
            if needGloveJsonl:
                buildAlignedTactileJsonl(
                    leftPackets=leftPkts,
                    rightPackets=rightPkts,
                    v0Ns=v0Ns,
                    durationSeconds=mp4DurSec,
                    jsonlOutPath=jsonlPath,
                )
    else:
        metaJson = json.loads(metaPath.read_text(encoding="utf-8"))
        videoInfoMap = (
            metaJson.get("file_info", {})
            .get(cczipPath.name, {})
            .get("video_info", {})
        )
        frontInfo = videoInfoMap.get("/camera/front/image_raw/compressed", {})
        fps = float(frontInfo.get("fps") or 30.0) or 30.0
        videoFrames = int(frontInfo.get("total_frames") or 0)
        with jsonlPath.open("r", encoding="utf-8") as fh:
            tickLines = sum(1 for _ in fh)
        leftCount = tickLines
        rightCount = tickLines

    title = buildClipTitle(metaJson, durationSeconds=mp4DurSec)
    clipRecord = _ingestVideoClipFast(
        mp4Path=mp4Path,
        clipId=task.clipId,
        title=title,
        dataDir=Path(task.dataDirStr),
    )

    return CczipWorkerResult(
        clipId=task.clipId,
        cczipName=cczipPath.name,
        clipRecordDict=clipRecord.model_dump(by_alias=True),
        jsonlPathStr=str(jsonlPath),
        metaPathStr=str(metaPath),
        mp4PathStr=str(mp4Path),
        fps=fps,
        videoFrames=videoFrames,
        leftRawCount=leftCount,
        rightRawCount=rightCount,
        elapsedSeconds=round(time.perf_counter() - tStart, 2),
    )


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI flags for batch CyberCap .cczip MCAP extraction and DB ingestion."""
    parser = argparse.ArgumentParser(
        description="Extract CyberCap MCAP (.cczip) video & 2x11 tactile streams into annotations.sqlite3."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=WORKSPACE_ROOT / "Tactile",
        help="Directory containing .cczip archives.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Annotation system data root directory.",
    )
    parser.add_argument("--prefix", type=str, default="T", help="Clip ID prefix (default: T).")
    parser.add_argument("--start-index", type=int, default=1, help="Starting numeric suffix (default: 1).")
    parser.add_argument("--workers", type=int, default=2, help="Parallel ProcessPoolExecutor workers (default: 2).")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of archives to process.")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip already-ingested DB clips and valid MP4/JSONL caches (default: True).",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Extract .cczip files in parallel and persist clips + tactile streams sequentially to SQLite."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    sourceDir = args.source_dir.resolve()
    dataDir = args.data_dir.resolve()
    tactileClipsDir = dataDir / "tactile_clips"
    tactileLogsDir = dataDir / "tactile_logs"

    cczipFiles = sorted(sourceDir.glob("*.cczip"), key=lambda p: p.name.lower())
    if not cczipFiles:
        raise FileNotFoundError(f"No .cczip files found in {sourceDir}")
    if args.limit is not None:
        cczipFiles = cczipFiles[: max(0, args.limit)]

    tasks: list[CczipWorkerTask] = []
    for offset, cczipPath in enumerate(cczipFiles):
        clipId = f"{args.prefix}{args.start_index + offset}"
        if clipId in PROTECTED_CLIP_IDS or clipId.upper().startswith("S"):
            raise ValueError(f"Refusing to target protected clip ID '{clipId}'.")
        tasks.append(
            CczipWorkerTask(
                index=offset + 1,
                clipId=clipId,
                cczipPathStr=str(cczipPath),
                dataDirStr=str(dataDir),
                tactileClipsDirStr=str(tactileClipsDir),
                tactileLogsDirStr=str(tactileLogsDir),
                resume=bool(args.resume),
            )
        )

    logger.info(
        "Starting MCAP .cczip ingestion: %d archive(s) -> %s..%s (workers=%d, resume=%s)",
        len(tasks),
        tasks[0].clipId,
        tasks[-1].clipId,
        args.workers,
        args.resume,
    )

    summaryRows: list[dict[str, Any]] = []
    errors: list[str] = []

    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        tactileRepo = TactileRepository(session)
        tactileService = TactileSignalService(
            clipRepository=clipRepo,
            tactileRepository=tactileRepo,
        )

        def persistResult(res: CczipWorkerResult) -> None:
            clipRecord = ClipRecord.model_validate(res.clipRecordDict)
            persistedClip = clipRepo.upsertClip(clipRecord)
            stream = tactileService.ingestHardwareLogFile(
                clipId=res.clipId,
                logPath=Path(res.jsonlPathStr),
                publishTimeOffsetSeconds=0.0,
            )
            diag = stream.diagnostics
            summaryRows.append(
                {
                    "clip_id": res.clipId,
                    "cczip": res.cczipName[:16],
                    "dur_s": round(persistedClip.durationSeconds, 2),
                    "frames": len(persistedClip.sampledFrames),
                    "sheets": len(persistedClip.contactSheets),
                    "tac_samples": diag.totalSamples,
                    "raw_bouts": len(stream.rawContactBouts),
                    "filt_bouts": len(stream.filteredContactBouts),
                    "raw_cov": diag.rawContactCoveragePct,
                    "filt_cov": diag.filteredContactCoveragePct,
                    "elapsed_s": res.elapsedSeconds,
                }
            )
            logger.info(
                "[%s] %s | dur=%.1fs | frames=%d | sheets=%d | tac=%d @ %.2fHz | "
                "bouts(raw=%d, filt=%d) | cov(raw=%.1f%%, filt=%.1f%%) | %.1fs",
                res.clipId,
                res.cczipName,
                persistedClip.durationSeconds,
                len(persistedClip.sampledFrames),
                len(persistedClip.contactSheets),
                diag.totalSamples,
                stream.sampleRateHz,
                len(stream.rawContactBouts),
                len(stream.filteredContactBouts),
                diag.rawContactCoveragePct,
                diag.filteredContactCoveragePct,
                res.elapsedSeconds,
            )

        pendingTasks: list[CczipWorkerTask] = []
        for task in tasks:
            if args.resume:
                existingClip = clipRepo.getClipById(task.clipId)
                existingStream = tactileRepo.getTactileStreamByClipId(task.clipId)
                if (
                    existingClip is not None
                    and len(existingClip.sampledFrames) > 0
                    and len(existingClip.contactSheets) > 0
                    and existingStream is not None
                    and existingStream.sourceLabel.startswith("hardware_log:")
                ):
                    srcPath = Path(existingClip.sourceUri)
                    if srcPath.is_file() and srcPath.stat().st_size > 0:
                        diag = existingStream.diagnostics
                        summaryRows.append(
                            {
                                "clip_id": task.clipId,
                                "cczip": Path(task.cczipPathStr).name[:16],
                                "dur_s": round(existingClip.durationSeconds, 2),
                                "frames": len(existingClip.sampledFrames),
                                "sheets": len(existingClip.contactSheets),
                                "tac_samples": diag.totalSamples,
                                "raw_bouts": len(existingStream.rawContactBouts),
                                "filt_bouts": len(existingStream.filteredContactBouts),
                                "raw_cov": diag.rawContactCoveragePct,
                                "filt_cov": diag.filteredContactCoveragePct,
                                "elapsed_s": 0.0,
                            }
                        )
                        logger.info(
                            "[%s] SKIP (already in DB: dur=%.1fs, frames=%d, sheets=%d, tac=%d)",
                            task.clipId,
                            existingClip.durationSeconds,
                            len(existingClip.sampledFrames),
                            len(existingClip.contactSheets),
                            diag.totalSamples,
                        )
                        continue
            pendingTasks.append(task)

        workerCount = max(1, min(args.workers, len(pendingTasks))) if pendingTasks else 0
        if workerCount == 1:
            for task in pendingTasks:
                try:
                    res = processSingleCczipWorker(task)
                    persistResult(res)
                except Exception as exc:
                    logger.exception("Failed ingesting %s (%s)", task.clipId, task.cczipPathStr)
                    errors.append(f"{task.clipId}: {exc}")
        elif workerCount > 1:
            with ProcessPoolExecutor(max_workers=workerCount) as executor:
                futureMap = {
                    executor.submit(processSingleCczipWorker, task): task
                    for task in pendingTasks
                }
                for fut in as_completed(futureMap):
                    task = futureMap[fut]
                    try:
                        res = fut.result()
                        persistResult(res)
                    except Exception as exc:
                        logger.exception("Failed ingesting %s (%s)", task.clipId, task.cczipPathStr)
                        errors.append(f"{task.clipId}: {exc}")
    finally:
        session.close()

    summaryRows.sort(key=lambda r: int(r["clip_id"][len(args.prefix) :]))
    print("\n=== CCZIP INGESTION SUMMARY ===")
    for row in summaryRows:
        print(
            f"{row['clip_id']:4s} | {row['cczip']:16s} | dur={row['dur_s']:7.2f}s | "
            f"frames={row['frames']:4d} | sheets={row['sheets']:3d} | "
            f"tac={row['tac_samples']:4d} | bouts=({row['raw_bouts']:2d},{row['filt_bouts']:2d}) | "
            f"cov=({row['raw_cov']:5.1f}%,{row['filt_cov']:5.1f}%) | {row['elapsed_s']:5.1f}s"
        )

    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for err in errors:
            print(" ", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(runCli())
