"""Visuo-tactile 2x11 ADC synchronization, flexion-crosstalk detrending, and blind-spot recovery."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import numpy as np

from app.repository.storage import ClipRepository, TactileRepository
from app.schema.annotations import AnnotationRunPayload, ClipRecord, HandSide, SegmentSpan, TactileMode
from app.schema.tactile import (
    ADC_MAX_VALUE,
    DEFAULT_TAXEL_LAYOUT,
    TAXELS_PER_HAND,
    TactileArtifactEvent,
    TactileContactBout,
    TactileDiagnosticsSummary,
    TactileFrameSample,
    TactileStreamRecord,
)

logger = logging.getLogger(__name__)

RAW_CONTACT_THRESHOLD_ADC = 2200
FLEXION_FINGER_CHANNEL_MIN_ADC = 1350
FREE_SPACE_OVERLAP_CEILING = 0.28
FREE_SPACE_GATE_FACTOR = 0.08
BLINDSPOT_OVERLAP_FLOOR = 0.65
BLINDSPOT_WRIST_SPEED_CEILING = 0.25
CONTACT_PROBABILITY_THRESHOLD = 0.55

# Calibrated logistic fusion weights matching Step 3 of the Capstone Methodology:
# logit(p) = LOGIT_BIAS + ALPHA*(u_tilde / U_REF) + BETA*overlap + GAMMA*exp(-wrist_speed)
LOGIT_BIAS = -2.85
FUSION_ALPHA = 3.20
FUSION_U_REF = 4000.0
FUSION_BETA = 2.15
FUSION_GAMMA = 1.45

# Step 2 Calibrated Real-Glove Visuo-Tactile Debouncing & Bimanual Hold Stabilization:
# Taxels 8..10 correspond to palm_thenar, palm_center, palm_hypothenar in DEFAULT_TAXEL_LAYOUT.
PALM_TAXEL_START_INDEX = 8
PALM_TAXEL_WEIGHT = 0.45
HYSTERESIS_ON_THRESHOLD = 0.60
HYSTERESIS_OFF_THRESHOLD = 0.42
BIMANUAL_GAP_BRIDGE_SECONDS = 0.50
MIN_CALIBRATED_BOUT_SECONDS = 0.35
BIMANUAL_BOTH_COVERAGE_MIN = 0.25
BIMANUAL_OTHER_HAND_COVERAGE_MIN = 0.40

LATERAL_PRONE_VERBS: frozenset[str] = frozenset(
    {"cut", "slice", "chop", "wipe", "sweep", "clear", "hold", "carry", "stir", "adjust"}
)


class TactileSignalService:
    """Ingests, calibrates, denoises, and summarizes 2x11 wearable tactile glove streams."""

    def __init__(
        self,
        clipRepository: ClipRepository,
        tactileRepository: TactileRepository,
    ) -> None:
        """Initialize service with clip and tactile repositories."""
        self.clipRepository = clipRepository
        self.tactileRepository = tactileRepository

    def getStreamForClip(
        self,
        clipId: str,
        maxSamples: int | None = None,
    ) -> TactileStreamRecord | None:
        """Retrieve a clip's tactile stream, optionally downsampling waveform points for UI speed."""
        stream = self.tactileRepository.getTactileStreamByClipId(clipId)
        if stream is None:
            return None
        if maxSamples is not None and maxSamples > 0 and len(stream.samples) > maxSamples:
            indices = [
                round(i * (len(stream.samples) - 1) / max(1, maxSamples - 1))
                for i in range(maxSamples)
            ]
            downsampled = [stream.samples[idx] for idx in dict.fromkeys(indices)]
            return stream.model_copy(update={"samples": downsampled})
        return stream

    def ingestHardwareLogFile(
        self,
        clipId: str,
        logPath: Path,
        publishTimeOffsetSeconds: float = 0.0,
    ) -> TactileStreamRecord:
        """Align a CSV or JSON 2x11 ADC hardware glove log onto a clip's PTS timeline."""
        clip = self.clipRepository.getClipById(clipId)
        if clip is None:
            raise KeyError(f"Clip not found: {clipId}")
        if not logPath.is_file():
            raise FileNotFoundError(f"Tactile log file not found: {logPath}")

        suffix = logPath.suffix.lower()
        if suffix == ".csv":
            rawRows = self._parseCsvLog(logPath)
        elif suffix in (".json", ".jsonl"):
            rawRows = self._parseJsonLog(logPath)
        else:
            raise ValueError(f"Unsupported tactile log extension: {suffix}")

        alignedRows = [
            {
                **row,
                "time_s": float(row["publish_time_s"]) - publishTimeOffsetSeconds,
            }
            for row in rawRows
        ]
        inBounds = [
            row
            for row in alignedRows
            if 0.0 <= float(row["time_s"]) <= clip.durationSeconds + 1e-3
        ]
        if len(inBounds) < 2:
            raise ValueError(
                f"Fewer than 2 tactile samples fell inside [0, {clip.durationSeconds:.2f}s] "
                f"after applying publishTimeOffsetSeconds={publishTimeOffsetSeconds:.3f}s."
            )

        inBounds.sort(key=lambda r: float(r["time_s"]))
        spanSec = max(0.01, float(inBounds[-1]["time_s"]) - float(inBounds[0]["time_s"]))
        estimatedHz = round((len(inBounds) - 1) / spanSec, 2)

        stream = self._processAlignedRows(
            clipId=clipId,
            sourceLabel=f"hardware_log:{logPath.name}",
            sampleRateHz=estimatedHz,
            publishTimeOffsetSeconds=publishTimeOffsetSeconds,
            rows=inBounds,
        )
        return self.tactileRepository.upsertTactileStream(stream)

    def synthesizeRealisticGloveStream(
        self,
        clipId: str,
        referenceRunName: str | None = None,
        sampleRateHz: float = 10.0,
        randomSeed: int = 42,
    ) -> TactileStreamRecord:
        """Synthesize a realistic 2x11 ADC glove stream exhibiting crosstalk and lateral blind spots."""
        clip = self.clipRepository.getClipById(clipId)
        if clip is None:
            raise KeyError(f"Clip not found: {clipId}")

        refRun = self._selectReferenceRun(clip, referenceRunName)
        safeHz = max(2.0, min(50.0, sampleRateHz))
        # Cap total stored samples on 20-minute videos at ~5 Hz (~6,200 ticks) so stroke regrips remain crisp.
        if clip.durationSeconds * safeHz > 6200:
            safeHz = round(6200.0 / clip.durationSeconds, 3)

        totalTicks = max(20, int(round(clip.durationSeconds * safeHz)))
        rng = np.random.default_rng(randomSeed)
        actions = sorted(refRun.actions, key=lambda a: a.startSeconds) if refRun else []

        # Identify idle gaps >= 1.5s to inject realistic free-space finger-flexion crosstalk episodes.
        occupiedIntervals = [(a.startSeconds, a.endSeconds) for a in actions]
        flexionWindows = self._selectFreeSpaceFlexionWindows(
            durationSeconds=clip.durationSeconds,
            occupied=occupiedIntervals,
        )

        releaseMargin = min(0.32, max(0.22, 1.2 / safeHz))
        rows: list[dict[str, object]] = []
        for tickIdx in range(totalTicks):
            tSec = round(min(clip.durationSeconds, tickIdx / safeHz), 4)
            activeActs = [
                a
                for a in actions
                if a.startSeconds
                <= tSec
                < (
                    a.endSeconds - releaseMargin
                    if (a.endSeconds - a.startSeconds) >= 2.2
                    else a.endSeconds
                )
            ]

            leftActiveAct = next(
                (a for a in activeActs if a.hands in ("left", "both")),
                None,
            )
            rightActiveAct = next(
                (a for a in activeActs if a.hands in ("right", "both")),
                None,
            )

            inLeftFlexion = any(ws <= tSec <= we for ws, we, h in flexionWindows if h == "left")
            inRightFlexion = any(ws <= tSec <= we for ws, we, h in flexionWindows if h == "right")

            leftAdc, leftOverlap, leftSpeed = self._simulateSingleHandSample(
                activeAction=leftActiveAct,
                inFreeSpaceFlexion=inLeftFlexion,
                timeSec=tSec,
                rng=rng,
            )
            rightAdc, rightOverlap, rightSpeed = self._simulateSingleHandSample(
                activeAction=rightActiveAct,
                inFreeSpaceFlexion=inRightFlexion,
                timeSec=tSec + 0.37,
                rng=rng,
            )

            rows.append(
                {
                    "time_s": tSec,
                    "left_adc": leftAdc,
                    "right_adc": rightAdc,
                    "left_overlap": leftOverlap,
                    "right_overlap": rightOverlap,
                    "left_speed": leftSpeed,
                    "right_speed": rightSpeed,
                }
            )

        stream = self._processAlignedRows(
            clipId=clipId,
            sourceLabel=(
                f"synthetic_2x11_tac_model(seed={randomSeed},ref={refRun.runName if refRun else 'none'})"
            ),
            sampleRateHz=safeHz,
            publishTimeOffsetSeconds=0.0,
            rows=rows,
        )
        persisted = self.tactileRepository.upsertTactileStream(stream)
        logger.info(
            "Synthesized 2x11 tactile stream for %s | samples=%d (%.2f Hz) | "
            "crosstalk_suppressed=%d | blindspot_recovered=%d",
            clipId,
            len(persisted.samples),
            safeHz,
            persisted.diagnostics.flexionCrosstalkFramesSuppressed,
            persisted.diagnostics.lateralBlindspotFramesRecovered,
        )
        return persisted

    def buildPromptConditioningText(
        self,
        clipId: str,
        windowStartSec: float,
        windowEndSec: float,
        tactileMode: TactileMode,
    ) -> tuple[str, list[dict[str, object]]]:
        """Format window-scoped bimanual contact telemetry for VLM/Agent prompt injection."""
        if tactileMode == "none":
            return "", []
        stream = self.tactileRepository.getTactileStreamByClipId(clipId)
        if stream is None:
            return "", []

        if tactileMode == "raw":
            sourceBouts = stream.rawContactBouts
        elif tactileMode == "calibrated":
            sourceBouts = self.extractCalibratedContactBouts(stream)
        else:
            sourceBouts = stream.filteredContactBouts
        overlapping = [
            b
            for b in sourceBouts
            if b.endSeconds > windowStartSec and b.startSeconds < windowEndSec
        ]
        boutDicts = [
            {
                "hand": b.hand,
                "start_s": round(max(windowStartSec, b.startSeconds), 3),
                "end_s": round(min(windowEndSec, b.endSeconds), 3),
                "peak_adc": round(b.peakAdc, 1),
                "confidence": round(b.meanConfidence, 3),
                "dominant_taxel": b.dominantTaxel,
            }
            for b in overlapping
        ]

        if tactileMode == "raw":
            modeHeader = (
                "Wearable 2x11 Glove Telemetry (RAW unfiltered ADC threshold >= 2200; "
                "may include finger-flexion crosstalk spikes or miss lateral finger-edge grasps):"
            )
        elif tactileMode == "calibrated":
            modeHeader = (
                "Wearable 2x11 Glove Telemetry (CALIBRATED: palm-downweighted hysteresis "
                "debouncing + bimanual-hold preservation; preserve continuous 'both' holds across brief dips):"
            )
        else:
            modeHeader = (
                "Wearable 2x11 Glove Telemetry (ARTIFACT-FILTERED: rolling Q0.15 detrended + "
                "free-space flexion gate + lateral blind-spot visuo-kinematic recovery):"
            )
        if not boutDicts:
            return f"{modeHeader}\n- No sustained hand-object contact bouts detected in this window.", []

        lines = [modeHeader]
        for item in boutDicts[:32]:
            lines.append(
                f"- [{item['start_s']:.2f}s, {item['end_s']:.2f}s): hand={item['hand']}, "
                f"peak_adc={item['peak_adc']}, conf={item['confidence']:.2f}, "
                f"primary_taxel={item['dominant_taxel']}"
            )
        return "\n".join(lines), boutDicts

    def buildBoundaryTransitionSummary(
        self,
        clipId: str,
        windowStartSec: float,
        windowEndSec: float,
        tactileMode: TactileMode,
    ) -> tuple[str, list[dict[str, object]]]:
        """Extract exact contact onset/offset transitions for Stage 8 Temporal Refinement."""
        if tactileMode == "none":
            return "", []
        stream = self.tactileRepository.getTactileStreamByClipId(clipId)
        if stream is None or not stream.samples:
            return "", []

        calibratedMasks: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = (
            self.computeCalibratedActivityMasks(stream)
            if tactileMode == "calibrated"
            else None
        )
        winIndices = [
            idx
            for idx, s in enumerate(stream.samples)
            if (windowStartSec - 0.5) <= s.timeSeconds <= (windowEndSec + 0.5)
        ]
        if not winIndices:
            return "", []

        transitions: list[dict[str, object]] = []
        lines: list[str] = [
            f"Tactile Boundary Transitions ({tactileMode.upper()}) inside "
            f"[{windowStartSec:.2f}s, {windowEndSec:.2f}s]:"
        ]
        for handSide in ("left", "right"):
            prevActive: bool | None = None
            for idx in winIndices:
                s = stream.samples[idx]
                if calibratedMasks is not None:
                    _, leftOn, rightOn, leftProb, rightProb = calibratedMasks
                    isActive = bool(leftOn[idx] if handSide == "left" else rightOn[idx])
                    prob = float(leftProb[idx] if handSide == "left" else rightProb[idx])
                else:
                    isActive = (
                        (s.leftFilteredActive if tactileMode == "filtered" else s.leftRawActive)
                        if handSide == "left"
                        else (s.rightFilteredActive if tactileMode == "filtered" else s.rightRawActive)
                    )
                    prob = s.leftContactProb if handSide == "left" else s.rightContactProb
                adcVec = (
                    (s.leftFilteredAdc if tactileMode in ("filtered", "calibrated") else s.leftRawAdc)
                    if handSide == "left"
                    else (s.rightFilteredAdc if tactileMode in ("filtered", "calibrated") else s.rightRawAdc)
                )
                domIdx = int(np.argmax(adcVec)) if adcVec else 0
                domTaxel = DEFAULT_TAXEL_LAYOUT[domIdx].taxelName
                if prevActive is not None and isActive != prevActive:
                    kind = "onset" if isActive else "offset"
                    item: dict[str, object] = {
                        "time_s": round(s.timeSeconds, 3),
                        "hand": handSide,
                        "transition": kind,
                        "contact_prob": round(prob, 3),
                        "dominant_taxel": domTaxel,
                        "artifact_flags": list(s.artifactFlags),
                    }
                    transitions.append(item)
                    lines.append(
                        f"- t={s.timeSeconds:.2f}s: {handSide} {kind.upper()} "
                        f"(p={prob:.2f}, taxel={domTaxel})"
                    )
                prevActive = isActive

        overlappingArtifacts = [
            ev
            for ev in stream.artifactEvents
            if ev.endSeconds >= windowStartSec and ev.startSeconds <= windowEndSec
        ]
        for ev in overlappingArtifacts[:8]:
            lines.append(
                f"- Artifact [{ev.startSeconds:.2f}s, {ev.endSeconds:.2f}s): "
                f"{ev.hand} {ev.kind} (peak_raw={ev.peakRawAdc}, p={ev.meanContactProb:.2f})"
            )

        if len(lines) == 1:
            lines.append("- Stable tactile state across refinement window.")
        return "\n".join(lines), transitions

    @classmethod
    def _processAlignedRows(
        cls,
        clipId: str,
        sourceLabel: str,
        sampleRateHz: float,
        publishTimeOffsetSeconds: float,
        rows: list[dict[str, object]],
    ) -> TactileStreamRecord:
        """Apply two-stage flexion-crosstalk detrending and lateral blind-spot fusion."""
        numTicks = len(rows)
        times = np.array([float(r["time_s"]) for r in rows], dtype=np.float64)
        leftRawMat = np.clip(
            np.array([r["left_adc"] for r in rows], dtype=np.int32),
            0,
            ADC_MAX_VALUE,
        )
        rightRawMat = np.clip(
            np.array([r["right_adc"] for r in rows], dtype=np.int32),
            0,
            ADC_MAX_VALUE,
        )
        leftOverlapArr = np.clip(
            np.array([float(r.get("left_overlap", 0.5)) for r in rows], dtype=np.float64),
            0.0,
            1.0,
        )
        rightOverlapArr = np.clip(
            np.array([float(r.get("right_overlap", 0.5)) for r in rows], dtype=np.float64),
            0.0,
            1.0,
        )
        leftSpeedArr = np.maximum(
            0.0,
            np.array([float(r.get("left_speed", 0.2)) for r in rows], dtype=np.float64),
        )
        rightSpeedArr = np.maximum(
            0.0,
            np.array([float(r.get("right_speed", 0.2)) for r in rows], dtype=np.float64),
        )

        # Rolling window half-width (~6.0s) for Q0.15 baseline drift removal.
        halfWinSamples = max(3, int(round(6.0 * sampleRateHz)))
        leftDetrended = cls._rollingQuantileDetrend(leftRawMat, halfWinSamples, quantile=0.15)
        rightDetrended = cls._rollingQuantileDetrend(rightRawMat, halfWinSamples, quantile=0.15)

        samples: list[TactileFrameSample] = []
        crosstalkCount = 0
        blindspotCount = 0
        rawActiveFrames = 0
        filteredActiveFrames = 0

        for i in range(numTicks):
            flags: list[str] = []

            leftFiltVec, leftProb, leftRawOn, leftFiltOn, leftFlag = cls._evaluateHandFrame(
                hand="left",
                rawVec=leftRawMat[i],
                detrendedVec=leftDetrended[i],
                visualOverlap=float(leftOverlapArr[i]),
                wristSpeed=float(leftSpeedArr[i]),
            )
            if leftFlag:
                flags.append(leftFlag)
                if "crosstalk" in leftFlag:
                    crosstalkCount += 1
                elif "blindspot" in leftFlag:
                    blindspotCount += 1

            rightFiltVec, rightProb, rightRawOn, rightFiltOn, rightFlag = cls._evaluateHandFrame(
                hand="right",
                rawVec=rightRawMat[i],
                detrendedVec=rightDetrended[i],
                visualOverlap=float(rightOverlapArr[i]),
                wristSpeed=float(rightSpeedArr[i]),
            )
            if rightFlag:
                flags.append(rightFlag)
                if "crosstalk" in rightFlag:
                    crosstalkCount += 1
                elif "blindspot" in rightFlag:
                    blindspotCount += 1

            if leftRawOn or rightRawOn:
                rawActiveFrames += 1
            if leftFiltOn or rightFiltOn:
                filteredActiveFrames += 1

            samples.append(
                TactileFrameSample(
                    timeSeconds=round(float(times[i]), 4),
                    leftRawAdc=[int(x) for x in leftRawMat[i].tolist()],
                    rightRawAdc=[int(x) for x in rightRawMat[i].tolist()],
                    leftFilteredAdc=[round(float(x), 1) for x in leftFiltVec.tolist()],
                    rightFilteredAdc=[round(float(x), 1) for x in rightFiltVec.tolist()],
                    leftVisualOverlap=round(float(leftOverlapArr[i]), 3),
                    rightVisualOverlap=round(float(rightOverlapArr[i]), 3),
                    leftWristSpeed=round(float(leftSpeedArr[i]), 3),
                    rightWristSpeed=round(float(rightSpeedArr[i]), 3),
                    leftContactProb=round(leftProb, 4),
                    rightContactProb=round(rightProb, 4),
                    leftRawActive=leftRawOn,
                    rightRawActive=rightRawOn,
                    leftFilteredActive=leftFiltOn,
                    rightFilteredActive=rightFiltOn,
                    artifactFlags=flags,
                )
            )

        dtSec = 1.0 / max(1.0, sampleRateHz)
        rawBouts = cls._extractContactBouts(samples, useFiltered=False, stepSec=dtSec)
        filteredBouts = cls._extractContactBouts(samples, useFiltered=True, stepSec=dtSec)
        artifactEvents = cls._extractArtifactEvents(clipId, samples, stepSec=dtSec)

        diagnostics = TactileDiagnosticsSummary(
            totalSamples=numTicks,
            flexionCrosstalkFramesSuppressed=crosstalkCount,
            lateralBlindspotFramesRecovered=blindspotCount,
            rawContactCoveragePct=round(100.0 * rawActiveFrames / max(1, numTicks), 2),
            filteredContactCoveragePct=round(100.0 * filteredActiveFrames / max(1, numTicks), 2),
        )

        return TactileStreamRecord(
            clipId=clipId,
            sourceLabel=sourceLabel,
            sampleRateHz=sampleRateHz,
            publishTimeOffsetSeconds=publishTimeOffsetSeconds,
            adcMax=ADC_MAX_VALUE,
            taxelLayout=list(DEFAULT_TAXEL_LAYOUT),
            samples=samples,
            rawContactBouts=rawBouts,
            filteredContactBouts=filteredBouts,
            artifactEvents=artifactEvents,
            diagnostics=diagnostics,
            createdAt=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _rollingQuantileDetrend(
        rawMatrix: np.ndarray,
        halfWindow: int,
        quantile: float = 0.15,
    ) -> np.ndarray:
        """Subtract rolling lower-quantile baseline drift per taxel channel."""
        nRows = rawMatrix.shape[0]
        detrended = np.zeros_like(rawMatrix, dtype=np.float64)
        for idx in range(nRows):
            lo = max(0, idx - halfWindow)
            hi = min(nRows, idx + halfWindow + 1)
            baseline = np.quantile(rawMatrix[lo:hi], quantile, axis=0)
            # Cap baseline subtraction to slow mechanical drift (< 1800 ADC) so sustained
            # legitimate multi-second grasps are preserved rather than detrended away.
            cappedBaseline = np.minimum(baseline, 1800.0)
            detrended[idx] = np.maximum(0.0, rawMatrix[idx].astype(np.float64) - cappedBaseline)
        return detrended

    @staticmethod
    def _evaluateHandFrame(
        hand: str,
        rawVec: np.ndarray,
        detrendedVec: np.ndarray,
        visualOverlap: float,
        wristSpeed: float,
    ) -> tuple[np.ndarray, float, bool, bool, str | None]:
        """Compute Stage 1 flexion gate and Stage 2 lateral blind-spot contact probability."""
        rawPeak = int(rawVec.max())
        rawActive = rawPeak >= RAW_CONTACT_THRESHOLD_ADC

        fingerChannels = rawVec[:8]
        elevatedFingers = int(np.sum(fingerChannels >= FLEXION_FINGER_CHANNEL_MIN_ADC))
        isFreeSpaceFlexion = (
            rawActive
            and visualOverlap < FREE_SPACE_OVERLAP_CEILING
            and elevatedFingers >= 3
        )

        gatedVec = (
            detrendedVec * FREE_SPACE_GATE_FACTOR
            if isFreeSpaceFlexion
            else detrendedVec.copy()
        )
        gatedPeak = float(gatedVec.max())

        logit = (
            LOGIT_BIAS
            + FUSION_ALPHA * min(2.0, gatedPeak / FUSION_U_REF)
            + FUSION_BETA * visualOverlap
            + FUSION_GAMMA * math.exp(-wristSpeed)
        )
        contactProb = 1.0 / (1.0 + math.exp(-logit))
        filteredActive = contactProb >= CONTACT_PROBABILITY_THRESHOLD

        flag: str | None = None
        if isFreeSpaceFlexion and not filteredActive:
            flag = f"{hand}_flexion_crosstalk_suppressed"
        elif (
            not rawActive
            and filteredActive
            and visualOverlap >= BLINDSPOT_OVERLAP_FLOOR
            and wristSpeed <= BLINDSPOT_WRIST_SPEED_CEILING
        ):
            flag = f"{hand}_lateral_blindspot_recovered"

        return gatedVec, contactProb, rawActive, filteredActive, flag

    @staticmethod
    def _extractContactBouts(
        samples: list[TactileFrameSample],
        useFiltered: bool,
        stepSec: float,
    ) -> list[TactileContactBout]:
        """Merge consecutive active tactile ticks into bimanual or single-hand contact bouts."""
        if not samples:
            return []

        def classifyHandState(s: TactileFrameSample) -> HandSide:
            lOn = s.leftFilteredActive if useFiltered else s.leftRawActive
            rOn = s.rightFilteredActive if useFiltered else s.rightRawActive
            if lOn and rOn:
                return "both"
            if lOn:
                return "left"
            if rOn:
                return "right"
            return "unknown"

        bouts: list[TactileContactBout] = []
        runSlice: list[TactileFrameSample] = []
        currentHand: HandSide = "unknown"

        for sample in samples:
            hState = classifyHandState(sample)
            if hState == "unknown":
                if runSlice and currentHand != "unknown":
                    bouts.append(
                        TactileSignalService._summarizeBout(
                            runSlice,
                            currentHand,
                            useFiltered,
                            stepSec,
                        )
                    )
                runSlice = []
                currentHand = "unknown"
            elif hState == currentHand:
                runSlice.append(sample)
            else:
                if runSlice and currentHand != "unknown":
                    bouts.append(
                        TactileSignalService._summarizeBout(
                            runSlice,
                            currentHand,
                            useFiltered,
                            stepSec,
                        )
                    )
                runSlice = [sample]
                currentHand = hState

        if runSlice and currentHand != "unknown":
            bouts.append(
                TactileSignalService._summarizeBout(
                    runSlice,
                    currentHand,
                    useFiltered,
                    stepSec,
                )
            )
        return [b for b in bouts if (b.endSeconds - b.startSeconds) >= stepSec * 0.9]

    @staticmethod
    def _applyHysteresisAndDebounce(
        probs: np.ndarray,
        stepSec: float,
        onThresh: float = HYSTERESIS_ON_THRESHOLD,
        offThresh: float = HYSTERESIS_OFF_THRESHOLD,
        gapBridgeSeconds: float = BIMANUAL_GAP_BRIDGE_SECONDS,
        minBoutSeconds: float = MIN_CALIBRATED_BOUT_SECONDS,
    ) -> np.ndarray:
        """Apply dual-threshold hysteresis, short-gap bridging, and transient spike suppression."""
        n = len(probs)
        state = np.zeros(n, dtype=bool)
        if n == 0:
            return state

        on = False
        for idx, prob in enumerate(probs):
            if not on and prob >= onThresh:
                on = True
            elif on and prob < offThresh:
                on = False
            state[idx] = on

        safeStep = max(0.05, stepSec)
        maxGapTicks = int(round(gapBridgeSeconds / safeStep))
        if maxGapTicks > 0:
            i = 0
            while i < n:
                if not state[i]:
                    j = i
                    while j < n and not state[j]:
                        j += 1
                    if i > 0 and j < n and (j - i) <= maxGapTicks:
                        state[i:j] = True
                    i = j
                else:
                    i += 1

        minOnTicks = int(round(minBoutSeconds / safeStep))
        if minOnTicks > 1:
            i = 0
            while i < n:
                if state[i]:
                    j = i
                    while j < n and state[j]:
                        j += 1
                    if (j - i) < minOnTicks:
                        state[i:j] = False
                    i = j
                else:
                    i += 1

        return state

    @staticmethod
    def computeCalibratedActivityMasks(
        stream: TactileStreamRecord,
        palmWeight: float = PALM_TAXEL_WEIGHT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute palm-downweighted calibrated contact probabilities and hysteresis masks."""
        samples = stream.samples
        if not samples:
            emptyF = np.zeros(0, dtype=np.float64)
            emptyB = np.zeros(0, dtype=bool)
            return emptyF, emptyB, emptyB.copy(), emptyF.copy(), emptyF.copy()

        n = len(samples)
        times = np.array([s.timeSeconds for s in samples], dtype=np.float64)
        stepSec = (
            float(times[-1] - times[0]) / max(1, n - 1)
            if n > 1
            else 1.0 / max(1.0, stream.sampleRateHz)
        )
        leftProb = np.zeros(n, dtype=np.float64)
        rightProb = np.zeros(n, dtype=np.float64)

        for idx, s in enumerate(samples):
            lf = np.asarray(s.leftFilteredAdc, dtype=np.float64)
            rf = np.asarray(s.rightFilteredAdc, dtype=np.float64)
            lEff = max(
                float(lf[:PALM_TAXEL_START_INDEX].max()),
                palmWeight * float(lf[PALM_TAXEL_START_INDEX:].max()),
            )
            rEff = max(
                float(rf[:PALM_TAXEL_START_INDEX].max()),
                palmWeight * float(rf[PALM_TAXEL_START_INDEX:].max()),
            )
            lLogit = (
                LOGIT_BIAS
                + FUSION_ALPHA * min(2.0, lEff / FUSION_U_REF)
                + FUSION_BETA * s.leftVisualOverlap
                + FUSION_GAMMA * math.exp(-s.leftWristSpeed)
            )
            rLogit = (
                LOGIT_BIAS
                + FUSION_ALPHA * min(2.0, rEff / FUSION_U_REF)
                + FUSION_BETA * s.rightVisualOverlap
                + FUSION_GAMMA * math.exp(-s.rightWristSpeed)
            )
            leftProb[idx] = 1.0 / (1.0 + math.exp(-lLogit))
            rightProb[idx] = 1.0 / (1.0 + math.exp(-rLogit))

        leftOn = TactileSignalService._applyHysteresisAndDebounce(leftProb, stepSec)
        rightOn = TactileSignalService._applyHysteresisAndDebounce(rightProb, stepSec)
        return times, leftOn, rightOn, leftProb, rightProb

    @staticmethod
    def extractCalibratedContactBouts(stream: TactileStreamRecord) -> list[TactileContactBout]:
        """Group palm-downweighted hysteresis-debounced contact states into clean bouts."""
        samples = stream.samples
        if not samples:
            return []

        times, leftOn, rightOn, leftProb, rightProb = (
            TactileSignalService.computeCalibratedActivityMasks(stream)
        )
        n = len(samples)
        stepSec = (
            float(times[-1] - times[0]) / max(1, n - 1)
            if n > 1
            else 1.0 / max(1.0, stream.sampleRateHz)
        )

        bouts: list[TactileContactBout] = []
        runIndices: list[int] = []
        currentHand: HandSide = "unknown"

        def flushBout(indices: list[int], hand: HandSide) -> None:
            taxelTotals = np.zeros(TAXELS_PER_HAND, dtype=np.float64)
            peakAdc = 0.0
            probs: list[float] = []
            for idx in indices:
                s = samples[idx]
                if hand in ("left", "both"):
                    vecL = np.asarray(s.leftFilteredAdc, dtype=np.float64)
                    weightedL = vecL.copy()
                    weightedL[PALM_TAXEL_START_INDEX:] *= PALM_TAXEL_WEIGHT
                    taxelTotals += weightedL
                    peakAdc = max(peakAdc, float(vecL.max()))
                    probs.append(float(leftProb[idx]))
                if hand in ("right", "both"):
                    vecR = np.asarray(s.rightFilteredAdc, dtype=np.float64)
                    weightedR = vecR.copy()
                    weightedR[PALM_TAXEL_START_INDEX:] *= PALM_TAXEL_WEIGHT
                    taxelTotals += weightedR
                    peakAdc = max(peakAdc, float(vecR.max()))
                    probs.append(float(rightProb[idx]))

            domIdx = int(np.argmax(taxelTotals))
            bouts.append(
                TactileContactBout(
                    hand=hand,
                    startSeconds=samples[indices[0]].timeSeconds,
                    endSeconds=round(samples[indices[-1]].timeSeconds + stepSec, 4),
                    peakAdc=round(peakAdc, 1),
                    meanConfidence=round(float(np.mean(probs)) if probs else 0.5, 4),
                    dominantTaxel=DEFAULT_TAXEL_LAYOUT[domIdx].taxelName,
                )
            )

        for idx in range(n):
            lOn = bool(leftOn[idx])
            rOn = bool(rightOn[idx])
            if lOn and rOn:
                hState: HandSide = "both"
            elif lOn:
                hState = "left"
            elif rOn:
                hState = "right"
            else:
                hState = "unknown"

            if hState == "unknown":
                if runIndices and currentHand != "unknown":
                    flushBout(runIndices, currentHand)
                runIndices = []
                currentHand = "unknown"
            elif hState == currentHand:
                runIndices.append(idx)
            else:
                if runIndices and currentHand != "unknown":
                    flushBout(runIndices, currentHand)
                runIndices = [idx]
                currentHand = hState

        if runIndices and currentHand != "unknown":
            flushBout(runIndices, currentHand)

        return [b for b in bouts if (b.endSeconds - b.startSeconds) >= stepSec * 0.9]

    @staticmethod
    def stabilizeBimanualActions(
        stream: TactileStreamRecord,
        actions: list[SegmentSpan],
    ) -> tuple[list[SegmentSpan], int]:
        """Promote single-hand spans to 'both' on bilateral glove contact while never demoting 'both'."""
        if not actions or not stream.samples:
            return actions, 0

        times, leftOn, rightOn, _, _ = TactileSignalService.computeCalibratedActivityMasks(stream)
        updated: list[SegmentSpan] = []
        promotedCount = 0

        for act in actions:
            if act.hands in ("left", "right"):
                mask = (times >= act.startSeconds) & (times <= act.endSeconds)
                if int(mask.sum()) >= 3:
                    bothCov = float(np.mean(leftOn[mask] & rightOn[mask]))
                    oppositeSide = "right" if act.hands == "left" else "left"
                    otherCov = float(
                        np.mean(rightOn[mask] if act.hands == "left" else leftOn[mask])
                    )
                    if (
                        bothCov >= BIMANUAL_BOTH_COVERAGE_MIN
                        or otherCov >= BIMANUAL_OTHER_HAND_COVERAGE_MIN
                    ):
                        newHandRoles = dict(act.handRoles or {})
                        if oppositeSide not in newHandRoles:
                            newHandRoles[oppositeSide] = "Bilateral glove contact stabilized"
                        updated.append(
                            act.model_copy(
                                update={
                                    "hands": "both",
                                    "handRoles": newHandRoles,
                                }
                            )
                        )
                        promotedCount += 1
                        continue
            updated.append(act)

        return updated, promotedCount

    @staticmethod
    def _summarizeBout(
        boutSamples: list[TactileFrameSample],
        hand: HandSide,
        useFiltered: bool,
        stepSec: float,
    ) -> TactileContactBout:
        """Compute peak ADC, mean confidence, and dominant anatomical taxel for a contact bout."""
        startSec = boutSamples[0].timeSeconds
        endSec = round(boutSamples[-1].timeSeconds + stepSec, 4)
        taxelTotals = np.zeros(TAXELS_PER_HAND, dtype=np.float64)
        peakAdc = 0.0
        probs: list[float] = []

        for s in boutSamples:
            if hand in ("left", "both"):
                vecL = s.leftFilteredAdc if useFiltered else [float(v) for v in s.leftRawAdc]
                taxelTotals += np.array(vecL)
                peakAdc = max(peakAdc, max(vecL))
                probs.append(s.leftContactProb if useFiltered else min(1.0, max(vecL) / 4000.0))
            if hand in ("right", "both"):
                vecR = s.rightFilteredAdc if useFiltered else [float(v) for v in s.rightRawAdc]
                taxelTotals += np.array(vecR)
                peakAdc = max(peakAdc, max(vecR))
                probs.append(s.rightContactProb if useFiltered else min(1.0, max(vecR) / 4000.0))

        domIdx = int(np.argmax(taxelTotals))
        domName = DEFAULT_TAXEL_LAYOUT[domIdx].taxelName
        return TactileContactBout(
            hand=hand,
            startSeconds=startSec,
            endSeconds=endSec,
            peakAdc=round(peakAdc, 1),
            meanConfidence=round(float(np.mean(probs)) if probs else 0.5, 4),
            dominantTaxel=domName,
        )

    @staticmethod
    def _extractArtifactEvents(
        clipId: str,
        samples: list[TactileFrameSample],
        stepSec: float,
    ) -> list[TactileArtifactEvent]:
        """Group contiguous frame-level artifact flags into discrete timeline events."""
        events: list[TactileArtifactEvent] = []
        for targetFlag, handSide, kindLabel, description in (
            (
                "left_flexion_crosstalk_suppressed",
                "left",
                "flexion_crosstalk_suppressed",
                "Suppressed free-space left finger-flexion glove deformation spike.",
            ),
            (
                "right_flexion_crosstalk_suppressed",
                "right",
                "flexion_crosstalk_suppressed",
                "Suppressed free-space right finger-flexion glove deformation spike.",
            ),
            (
                "left_lateral_blindspot_recovered",
                "left",
                "lateral_blindspot_recovered",
                "Recovered lateral finger-edge left contact via visual overlap + wrist arrest.",
            ),
            (
                "right_lateral_blindspot_recovered",
                "right",
                "lateral_blindspot_recovered",
                "Recovered lateral finger-edge right contact via visual overlap + wrist arrest.",
            ),
        ):
            activeRun: list[TactileFrameSample] = []
            for s in samples:
                if targetFlag in s.artifactFlags:
                    activeRun.append(s)
                elif activeRun:
                    events.append(
                        TactileSignalService._buildArtifactEvent(
                            clipId=clipId,
                            seqNum=len(events) + 1,
                            hand=handSide,  # type: ignore[arg-type]
                            kind=kindLabel,  # type: ignore[arg-type]
                            note=description,
                            runSamples=activeRun,
                            stepSec=stepSec,
                        )
                    )
                    activeRun = []
            if activeRun:
                events.append(
                    TactileSignalService._buildArtifactEvent(
                        clipId=clipId,
                        seqNum=len(events) + 1,
                        hand=handSide,  # type: ignore[arg-type]
                        kind=kindLabel,  # type: ignore[arg-type]
                        note=description,
                        runSamples=activeRun,
                        stepSec=stepSec,
                    )
                )
        events.sort(key=lambda e: e.startSeconds)
        return events

    @staticmethod
    def _buildArtifactEvent(
        clipId: str,
        seqNum: int,
        hand: HandSide,
        kind: str,
        note: str,
        runSamples: list[TactileFrameSample],
        stepSec: float,
    ) -> TactileArtifactEvent:
        """Build a TactileArtifactEvent summary from contiguous flagged frames."""
        peakRaw = max(
            max(s.leftRawAdc if hand == "left" else s.rightRawAdc)
            for s in runSamples
        )
        meanProb = float(
            np.mean(
                [
                    s.leftContactProb if hand == "left" else s.rightContactProb
                    for s in runSamples
                ]
            )
        )
        return TactileArtifactEvent(
            eventId=f"{clipId}.tac{seqNum:02d}",
            hand=hand,
            kind=kind,  # type: ignore[arg-type]
            startSeconds=runSamples[0].timeSeconds,
            endSeconds=round(runSamples[-1].timeSeconds + stepSec, 4),
            peakRawAdc=int(peakRaw),
            meanContactProb=round(meanProb, 4),
            note=note,
        )

    @staticmethod
    def _simulateSingleHandSample(
        activeAction: object | None,
        inFreeSpaceFlexion: bool,
        timeSec: float,
        rng: np.random.Generator,
    ) -> tuple[list[int], float, float]:
        """Simulate 11-channel ADC, visual overlap, and wrist speed for one hand at timeSec."""
        # Slow fabric thermal/mechanical drift (~350-650 ADC)
        drift = 420.0 + 180.0 * math.sin(timeSec * 0.09)
        noise = rng.normal(0.0, 45.0, size=TAXELS_PER_HAND)

        if activeAction is not None:
            verb = str(getattr(activeAction, "verb", "") or "").lower()
            actId = str(getattr(activeAction, "segmentId", ""))
            # Simulate lateral blind spot on ~35% of lateral-prone tool/support actions.
            isLateralBlindSpot = (
                verb in LATERAL_PRONE_VERBS
                and (sum(ord(ch) for ch in actId) % 3 == 0)
            )
            if isLateralBlindSpot:
                # Central palmar pads barely register force (< 950 ADC -> raw false negative!),
                # while visual overlap is high (0.86) and wrist is stabilized (speed ~ 0.09).
                lateralResidual = np.array(
                    [420, 460, 310, 180, 140, 350, 380, 220, 190, 160, 150],
                    dtype=np.float64,
                )
                adc = np.clip(drift + lateralResidual + noise, 0, ADC_MAX_VALUE).astype(int)
                return adc.tolist(), round(float(rng.uniform(0.80, 0.94)), 3), round(float(rng.uniform(0.05, 0.14)), 3)

            # Standard palmar grasp: strong thumb/index/middle tip & thenar force (4800-9200 ADC).
            graspProfile = np.array(
                [6800, 7400, 6100, 3900, 2400, 4200, 4600, 3800, 3500, 2900, 2100],
                dtype=np.float64,
            )
            modulation = 0.85 + 0.15 * math.sin(timeSec * 2.5)
            adc = np.clip(drift + graspProfile * modulation + noise * 3.0, 0, ADC_MAX_VALUE).astype(int)
            return adc.tolist(), round(float(rng.uniform(0.76, 0.95)), 3), round(float(rng.uniform(0.08, 0.22)), 3)

        if inFreeSpaceFlexion:
            # Free-space finger bending stretches fabric uniformly across fingers 0..7 (~4600 ADC -> raw false positive!),
            # while visual hand-object overlap is near zero (0.08) and hand moves in air (speed ~ 0.72).
            flexionPlateau = np.array(
                [4100, 4700, 4850, 4600, 4200, 3600, 3900, 3800, 900, 850, 800],
                dtype=np.float64,
            )
            adc = np.clip(drift + flexionPlateau + noise * 2.0, 0, ADC_MAX_VALUE).astype(int)
            return adc.tolist(), round(float(rng.uniform(0.04, 0.16)), 3), round(float(rng.uniform(0.55, 0.90)), 3)

        # Idle free-space baseline
        adc = np.clip(drift + noise, 0, ADC_MAX_VALUE).astype(int)
        return adc.tolist(), round(float(rng.uniform(0.02, 0.14)), 3), round(float(rng.uniform(0.35, 0.80)), 3)

    @staticmethod
    def _selectFreeSpaceFlexionWindows(
        durationSeconds: float,
        occupied: list[tuple[float, float]],
    ) -> list[tuple[float, float, str]]:
        """Find idle gaps (or early pre-grasp margins) to inject realistic flexion-crosstalk bouts."""
        merged: list[tuple[float, float]] = []
        for s, e in sorted(occupied):
            if merged and s <= merged[-1][1] + 0.05:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for s, e in merged:
            if s - cursor >= 1.2:
                gaps.append((cursor + 0.2, s - 0.2))
            cursor = max(cursor, e)
        if durationSeconds - cursor >= 1.2:
            gaps.append((cursor + 0.2, durationSeconds - 0.2))

        maxEpisodes = (
            8
            if durationSeconds < 120.0
            else min(28, max(10, int(durationSeconds // 50.0)))
        )
        if len(gaps) > maxEpisodes:
            sampledGapIndices = [
                round(i * (len(gaps) - 1) / max(1, maxEpisodes - 1))
                for i in range(maxEpisodes)
            ]
            selectedGaps = [gaps[idx] for idx in dict.fromkeys(sampledGapIndices)]
        else:
            selectedGaps = gaps

        windows: list[tuple[float, float, str]] = []
        for idx, (gs, ge) in enumerate(selectedGaps):
            winEnd = min(ge, gs + 2.4)
            windows.append((gs, winEnd, "left" if idx % 2 == 0 else "right"))

        # Even if actions pack [0, T) tightly on one hand, inactive opposite-hand intervals exist!
        if not windows and durationSeconds >= 6.0:
            windows.append((1.0, min(durationSeconds - 0.5, 3.2), "left"))
            if durationSeconds >= 14.0:
                windows.append((8.0, min(durationSeconds - 0.5, 10.4), "right"))
        return windows

    @staticmethod
    def _selectReferenceRun(
        clip: ClipRecord,
        referenceRunName: str | None,
    ) -> AnnotationRunPayload | None:
        """Locate Ground-Truth, named reference, or 3-pass run to anchor synthetic simulation."""
        if not clip.runs:
            return None
        if referenceRunName:
            named = next((r for r in clip.runs if r.runName == referenceRunName), None)
            if named is not None:
                return named
        return (
            next((r for r in clip.runs if r.isGroundTruth), None)
            or next((r for r in clip.runs if r.telemetry.paradigm == "trs-import"), None)
            or next((r for r in clip.runs if r.telemetry.granularityMode == "adaptive-3-pass"), None)
            or clip.runs[0]
        )

    @staticmethod
    def _parseCsvLog(csvPath: Path) -> list[dict[str, object]]:
        """Parse CSV hardware glove logs with columns publish_time_s, left_0..10, right_0..10."""
        parsed: list[dict[str, object]] = []
        with csvPath.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                pubTime = float(row.get("publish_time_s") or row.get("time_s") or 0.0)
                leftVec = [int(float(row.get(f"left_{k}", 0))) for k in range(TAXELS_PER_HAND)]
                rightVec = [int(float(row.get(f"right_{k}", 0))) for k in range(TAXELS_PER_HAND)]
                parsed.append(
                    {
                        "publish_time_s": pubTime,
                        "left_adc": leftVec,
                        "right_adc": rightVec,
                        "left_overlap": float(row.get("left_visual_overlap", 0.5)),
                        "right_overlap": float(row.get("right_visual_overlap", 0.5)),
                        "left_speed": float(row.get("left_wrist_speed", 0.2)),
                        "right_speed": float(row.get("right_wrist_speed", 0.2)),
                    }
                )
        return parsed

    @staticmethod
    def _parseJsonLog(jsonPath: Path) -> list[dict[str, object]]:
        """Parse JSON array or JSONL hardware glove logs."""
        rawText = jsonPath.read_text(encoding="utf-8").strip()
        items = (
            json.loads(rawText)
            if rawText.startswith("[")
            else [json.loads(line) for line in rawText.splitlines() if line.strip()]
        )
        parsed: list[dict[str, object]] = []
        for item in items:
            pubTime = float(item.get("publish_time_s", item.get("time_s", 0.0)))
            parsed.append(
                {
                    "publish_time_s": pubTime,
                    "left_adc": [int(v) for v in item["left_adc"][:TAXELS_PER_HAND]],
                    "right_adc": [int(v) for v in item["right_adc"][:TAXELS_PER_HAND]],
                    "left_overlap": float(item.get("left_visual_overlap", 0.5)),
                    "right_overlap": float(item.get("right_visual_overlap", 0.5)),
                    "left_speed": float(item.get("left_wrist_speed", 0.2)),
                    "right_speed": float(item.get("right_wrist_speed", 0.2)),
                }
            )
        return parsed
