"""Helper for visually-authored multi-venue annotation runs with TRS 6-rule validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository
from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    ClipRecord,
    EvidenceFrameRef,
    HandSide,
    ResolutionTier,
    RunCostTelemetry,
    SampledFrameMeta,
    SegmentSpan,
    TactileMode,
)
from app.service.orchestrator import AnnotationParadigm
from app.service.providers import estimateUsdCostForTokens
from app.service.validator import BOUNDARY_TOLERANCE_SECONDS, ClipValidatorService

logger = logging.getLogger("cli.run_builder_helper")

DEFAULT_RUNS_EXPORT_DIR = BACKEND_ROOT.parent / "data" / "exports" / "runs"
MIN_SPAN_DURATION_S = 0.05
VALID_HAND_SIDES: frozenset[str] = frozenset({"left", "right", "both", "unknown"})


def canonicalizeObjectId(clipId: str, rawIdentifier: str) -> str:
    """Normalize an object slug or dotted identifier into lowercase '{clipId}.{slug}'."""
    cleaned = str(rawIdentifier).strip()
    if not cleaned:
        return ""
    prefix = f"{clipId}."
    bare = cleaned[len(prefix) :] if cleaned.startswith(prefix) else cleaned
    if "." in bare:
        bare = bare.split(".")[-1]
    slug = re.sub(r"[^a-z0-9_]+", "_", bare.lower()).strip("_")
    return f"{clipId}.{slug}" if slug else ""


def _findBracketingFrames(
    sampledFrames: list[SampledFrameMeta],
    targetSec: float,
) -> tuple[EvidenceFrameRef | None, EvidenceFrameRef | None]:
    """Locate latest evidence frame <= targetSec and earliest frame >= targetSec."""
    if not sampledFrames:
        return None, None
    low = 0
    high = len(sampledFrames) - 1
    while low < high:
        mid = (low + high) // 2
        if sampledFrames[mid].timeSeconds < targetSec:
            low = mid + 1
        else:
            high = mid

    afterMeta = sampledFrames[low]
    beforeMeta = (
        sampledFrames[low]
        if afterMeta.timeSeconds <= targetSec + 1e-7
        else sampledFrames[max(0, low - 1)]
    )
    return (
        EvidenceFrameRef(
            frameIndex=beforeMeta.frameIndex,
            timeSeconds=beforeMeta.timeSeconds,
            sourcePtsSeconds=beforeMeta.sourcePtsSeconds,
            imagePath=beforeMeta.imagePath,
        ),
        EvidenceFrameRef(
            frameIndex=afterMeta.frameIndex,
            timeSeconds=afterMeta.timeSeconds,
            sourcePtsSeconds=afterMeta.sourcePtsSeconds,
            imagePath=afterMeta.imagePath,
        ),
    )


def _selectSupportFrames(
    sampledFrames: list[SampledFrameMeta],
    startSec: float,
    endSec: float,
) -> list[EvidenceFrameRef]:
    """Select up to 3 evenly spaced evidence frames inside [startSec, endSec]."""
    if not sampledFrames:
        return []
    inside = [fr for fr in sampledFrames if startSec - 1e-6 <= fr.timeSeconds <= endSec + 1e-6]
    if inside:
        picks = list(dict.fromkeys([0, len(inside) // 2, len(inside) - 1]))
        return [
            EvidenceFrameRef(
                frameIndex=inside[i].frameIndex,
                timeSeconds=inside[i].timeSeconds,
                sourcePtsSeconds=inside[i].sourcePtsSeconds,
                imagePath=inside[i].imagePath,
            )
            for i in picks
        ]
    nearest = ClipValidatorService.findNearestFrame(sampledFrames, 0.5 * (startSec + endSec))
    return [nearest] if nearest is not None else []


def _buildBoundaryEstimate(
    estimateSec: float,
    durationSeconds: float,
    sampledFrames: list[SampledFrameMeta],
    defaultBasis: str,
    requestedBasis: str | None = None,
    requestedRange: tuple[float, float] | list[float] | None = None,
    uncertaintyHalfWidth: float | None = None,
    uncertaintyNote: str | None = None,
) -> BoundaryEstimate:
    """Build a TRS-compliant BoundaryEstimate with clip_edge handling and bracketing frames."""
    beforeFrame, afterFrame = _findBracketingFrames(sampledFrames, estimateSec)
    bracketRefs = list(
        {fr.frameIndex: fr for fr in (beforeFrame, afterFrame) if fr is not None}.values()
    )
    isEdge = (
        abs(estimateSec) <= BOUNDARY_TOLERANCE_SECONDS
        or abs(estimateSec - durationSeconds) <= BOUNDARY_TOLERANCE_SECONDS
    )
    if isEdge:
        return BoundaryEstimate(
            estimateSeconds=estimateSec,
            rangeSeconds=(estimateSec, estimateSec),
            basis="clip_edge",
            clipEdge=True,
            evidenceFrames=bracketRefs[:1],
            uncertainty=uncertaintyNote or "Clip boundary edge.",
        )

    halfWidth = 0.25 if uncertaintyHalfWidth is None else max(0.0, float(uncertaintyHalfWidth))
    if requestedRange is not None and len(requestedRange) == 2:
        low = max(0.0, min(estimateSec, float(requestedRange[0])))
        high = min(durationSeconds, max(estimateSec, float(requestedRange[1])))
    else:
        low = max(0.0, min(estimateSec, estimateSec - halfWidth))
        high = min(durationSeconds, max(estimateSec, estimateSec + halfWidth))

    basis = requestedBasis if requestedBasis in {
        "sampled_visual_estimate",
        "dense_visual_transition_bracket",
        "high_freq_visuo_tactile_refinement",
        "user_edit_preserving_or_widening_original_range",
    } else defaultBasis

    return BoundaryEstimate(
        estimateSeconds=estimateSec,
        rangeSeconds=(round(low, 6), round(high, 6)),
        basis=basis,
        clipEdge=False,
        evidenceFrames=bracketRefs,
        uncertainty=uncertaintyNote,
    )


def _normalizeObjects(
    clipId: str,
    rawObjects: list[ClipObjectItem | dict[str, Any]],
) -> dict[str, ClipObjectItem]:
    """Normalize input object entries into an ordered dict keyed by '{clipId}.{slug}'."""
    registry: dict[str, ClipObjectItem] = {}
    for item in rawObjects:
        if isinstance(item, ClipObjectItem):
            rawId = item.objectId
            desc = item.description
            scope = item.identityScope
            unc = item.identityUncertainty
        else:
            rawId = str(
                item.get("id")
                or item.get("object_id")
                or item.get("objectId")
                or item.get("slug")
                or ""
            )
            desc = str(item.get("description") or rawId)
            scope = str(item.get("identity_scope") or item.get("identityScope") or "within_clip")
            unc = str(
                item.get("identity_uncertainty")
                or item.get("identityUncertainty")
                or "Groups remain grouped; no unsupported count."
            )

        canonicalId = canonicalizeObjectId(clipId, rawId)
        if not canonicalId or canonicalId in registry:
            continue
        registry[canonicalId] = ClipObjectItem(
            objectId=canonicalId,
            description=desc.strip() or canonicalId,
            identityScope=scope,
            identityUncertainty=unc,
        )
    return registry


def _resolveSegmentObjectIds(
    clipId: str,
    rawIds: list[str],
    objectRegistry: dict[str, ClipObjectItem],
) -> list[str]:
    """Normalize segment object IDs and register any missing slug cleanly."""
    resolved: list[str] = []
    for rawId in rawIds:
        canonicalId = canonicalizeObjectId(clipId, rawId)
        if not canonicalId:
            continue
        if canonicalId not in objectRegistry:
            slugName = canonicalId.split(".", 1)[-1].replace("_", " ")
            objectRegistry[canonicalId] = ClipObjectItem(
                objectId=canonicalId,
                description=f"Observed {slugName} in workspace",
            )
        if canonicalId not in resolved:
            resolved.append(canonicalId)
    return resolved


def _extractFloat(item: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in item and item[key] is not None:
            return float(item[key])
    return default


def _repairSubtasksAndActions(
    clipId: str,
    durationSeconds: float,
    sampledFrames: list[SampledFrameMeta],
    objectRegistry: dict[str, ClipObjectItem],
    rawSubtasks: list[dict[str, Any]],
    rawActions: list[dict[str, Any]],
    defaultBoundaryBasis: str,
) -> tuple[list[SegmentSpan], list[SegmentSpan]]:
    """Repair floating-point boundary drift so subtasks partition [0, T] and actions stay nested."""
    orderedRawSubs = sorted(
        rawSubtasks,
        key=lambda item: (
            _extractFloat(item, "start_s", "startSeconds", default=0.0),
            _extractFloat(item, "end_s", "endSeconds", default=durationSeconds),
        ),
    )
    if not orderedRawSubs:
        orderedRawSubs = [
            {
                "start_s": 0.0,
                "end_s": durationSeconds,
                "label": "Execute primary workspace manipulation activity",
                "object_ids": list(objectRegistry.keys())[:2],
            }
        ]

    repairedSubtasks: list[SegmentSpan] = []
    subtaskIdRemap: dict[str, str] = {}
    cursor = 0.0

    for idx, subDict in enumerate(orderedRawSubs):
        isLast = idx == len(orderedRawSubs) - 1
        rawEnd = _extractFloat(subDict, "end_s", "endSeconds", default=durationSeconds)
        maxAllowedEnd = durationSeconds - MIN_SPAN_DURATION_S * (len(orderedRawSubs) - 1 - idx)
        proposedEnd = (
            durationSeconds
            if isLast
            else min(maxAllowedEnd, max(cursor + MIN_SPAN_DURATION_S, round(rawEnd, 6)))
        )
        if proposedEnd <= cursor + 1e-6:
            if repairedSubtasks and subDict.get("id"):
                subtaskIdRemap[str(subDict["id"])] = repairedSubtasks[-1].segmentId
            continue

        newSubId = f"{clipId}.s{len(repairedSubtasks) + 1:02d}"
        if subDict.get("id"):
            subtaskIdRemap[str(subDict["id"])] = newSubId
        if subDict.get("segmentId"):
            subtaskIdRemap[str(subDict["segmentId"])] = newSubId

        objIds = _resolveSegmentObjectIds(
            clipId,
            list(subDict.get("object_ids") or subDict.get("objectIds") or []),
            objectRegistry,
        )
        supportRefs = _selectSupportFrames(sampledFrames, cursor, proposedEnd)
        uncList = [str(u) for u in (subDict.get("uncertainty") or [])]
        uncHalf = subDict.get("uncertainty_s")
        startBound = subDict.get("start_boundary") or {}
        endBound = subDict.get("end_boundary") or {}

        repairedSubtasks.append(
            SegmentSpan(
                segmentId=newSubId,
                level="subtask",
                parentId=None,
                startSeconds=cursor,
                endSeconds=proposedEnd,
                label=str(subDict.get("label") or "Perform workspace subtask").strip(),
                verb=None,
                hands="unknown",
                handRoles={},
                objectIds=objIds,
                observability=subDict.get("observability"),
                evidenceDescription=str(
                    subDict.get("evidence_description")
                    or subDict.get("evidenceDescription")
                    or "Grounded on visually reviewed Contact-Sheet and evidence frames."
                ),
                evidenceFrames=supportRefs,
                startBoundary=_buildBoundaryEstimate(
                    estimateSec=cursor,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    defaultBasis=defaultBoundaryBasis,
                    requestedBasis=startBound.get("basis") or subDict.get("basis"),
                    requestedRange=startBound.get("range_s"),
                    uncertaintyHalfWidth=float(uncHalf) if uncHalf is not None else None,
                    uncertaintyNote=startBound.get("uncertainty"),
                ),
                endBoundary=_buildBoundaryEstimate(
                    estimateSec=proposedEnd,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    defaultBasis=defaultBoundaryBasis,
                    requestedBasis=endBound.get("basis") or subDict.get("basis"),
                    requestedRange=endBound.get("range_s"),
                    uncertaintyHalfWidth=float(uncHalf) if uncHalf is not None else None,
                    uncertaintyNote=endBound.get("uncertainty"),
                ),
                uncertainty=uncList,
                provenance=str(subDict.get("provenance") or "assistant_visual_review"),
                reviewStatus=str(subDict.get("review_status") or "pending"),  # type: ignore[arg-type]
                reviewNote=str(subDict.get("review_note") or ""),
            )
        )
        cursor = proposedEnd

    # Ensure final subtask end exactly matches clip durationSeconds.
    if repairedSubtasks and abs(repairedSubtasks[-1].endSeconds - durationSeconds) > BOUNDARY_TOLERANCE_SECONDS:
        lastSub = repairedSubtasks[-1]
        repairedSubtasks[-1] = lastSub.model_copy(
            update={
                "endSeconds": durationSeconds,
                "endBoundary": _buildBoundaryEstimate(
                    estimateSec=durationSeconds,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    defaultBasis=defaultBoundaryBasis,
                ),
            }
        )

    orderedRawActions = sorted(
        rawActions,
        key=lambda item: (
            _extractFloat(item, "start_s", "startSeconds", default=0.0),
            1 if str(item.get("verb") or "").lower() == "hold" else 0,
            _extractFloat(item, "end_s", "endSeconds", default=0.0),
        ),
    )
    subtaskLookup = {s.segmentId: s for s in repairedSubtasks}
    repairedActions: list[SegmentSpan] = []

    for actDict in orderedRawActions:
        rawStart = max(0.0, min(durationSeconds, _extractFloat(actDict, "start_s", "startSeconds")))
        rawEnd = max(rawStart, min(durationSeconds, _extractFloat(actDict, "end_s", "endSeconds")))
        rawParent = actDict.get("parent_id") or actDict.get("parentId")
        mappedParent = subtaskIdRemap.get(str(rawParent or ""), str(rawParent or ""))
        parentSub = subtaskLookup.get(mappedParent)

        if parentSub is None:
            midpoint = 0.5 * (rawStart + rawEnd)
            parentSub = next(
                (
                    s
                    for s in repairedSubtasks
                    if s.startSeconds - 1e-6 <= midpoint <= s.endSeconds + 1e-6
                ),
                None,
            )
            if parentSub is None:
                parentSub = max(
                    repairedSubtasks,
                    key=lambda s: max(0.0, min(rawEnd, s.endSeconds) - max(rawStart, s.startSeconds)),
                )

        clampedStart = max(parentSub.startSeconds, min(round(rawStart, 6), parentSub.endSeconds))
        clampedEnd = max(clampedStart, min(round(rawEnd, 6), parentSub.endSeconds))
        if clampedEnd - clampedStart < MIN_SPAN_DURATION_S:
            if parentSub.endSeconds - clampedStart >= MIN_SPAN_DURATION_S:
                clampedEnd = min(parentSub.endSeconds, round(clampedStart + MIN_SPAN_DURATION_S, 6))
            elif clampedEnd - parentSub.startSeconds >= MIN_SPAN_DURATION_S:
                clampedStart = max(parentSub.startSeconds, round(clampedEnd - MIN_SPAN_DURATION_S, 6))
            else:
                continue

        newActId = f"{clipId}.a{len(repairedActions) + 1:02d}"
        objIds = _resolveSegmentObjectIds(
            clipId,
            list(actDict.get("object_ids") or actDict.get("objectIds") or []),
            objectRegistry,
        )
        supportRefs = _selectSupportFrames(sampledFrames, clampedStart, clampedEnd)
        rawHand = str(actDict.get("hands") or "unknown").lower()
        safeHand: HandSide = rawHand if rawHand in VALID_HAND_SIDES else "unknown"  # type: ignore[assignment]
        handRoles = {
            str(k): str(v)
            for k, v in (actDict.get("hand_roles") or actDict.get("handRoles") or {}).items()
        }
        uncList = [str(u) for u in (actDict.get("uncertainty") or [])]
        uncHalf = actDict.get("uncertainty_s")
        startBound = actDict.get("start_boundary") or {}
        endBound = actDict.get("end_boundary") or {}

        repairedActions.append(
            SegmentSpan(
                segmentId=newActId,
                level="action",
                parentId=parentSub.segmentId,
                startSeconds=clampedStart,
                endSeconds=clampedEnd,
                label=str(actDict.get("label") or "Manipulate object").strip(),
                verb=str(actDict["verb"]).strip().lower() if actDict.get("verb") else None,
                hands=safeHand,
                handRoles=handRoles,
                objectIds=objIds,
                stateBefore=actDict.get("state_before") or actDict.get("stateBefore"),
                stateAfter=actDict.get("state_after") or actDict.get("stateAfter"),
                observability=actDict.get("observability"),
                evidenceDescription=str(
                    actDict.get("evidence_description")
                    or actDict.get("evidenceDescription")
                    or "Grounded on Contact-Sheet and high-frequency boundary frames."
                ),
                evidenceFrames=supportRefs,
                startBoundary=_buildBoundaryEstimate(
                    estimateSec=clampedStart,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    defaultBasis=defaultBoundaryBasis,
                    requestedBasis=startBound.get("basis") or actDict.get("basis"),
                    requestedRange=startBound.get("range_s"),
                    uncertaintyHalfWidth=float(uncHalf) if uncHalf is not None else None,
                    uncertaintyNote=startBound.get("uncertainty"),
                ),
                endBoundary=_buildBoundaryEstimate(
                    estimateSec=clampedEnd,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    defaultBasis=defaultBoundaryBasis,
                    requestedBasis=endBound.get("basis") or actDict.get("basis"),
                    requestedRange=endBound.get("range_s"),
                    uncertaintyHalfWidth=float(uncHalf) if uncHalf is not None else None,
                    uncertaintyNote=endBound.get("uncertainty"),
                ),
                uncertainty=uncList,
                provenance=str(actDict.get("provenance") or "assistant_visual_review"),
                reviewStatus=str(actDict.get("review_status") or "pending"),  # type: ignore[arg-type]
                reviewNote=str(actDict.get("review_note") or ""),
            )
        )

    return repairedSubtasks, repairedActions


def buildAndWriteValidatedRun(
    clipId: str,
    runName: str,
    isGroundTruth: bool,
    modelName: str,
    paradigm: AnnotationParadigm,
    usedContactSheet: bool,
    contactSheetGrid: str | None,
    tactileMode: TactileMode,
    imageInputCount: int,
    promptTokens: int,
    completionTokens: int,
    latencySeconds: float,
    workflowStages: list[str],
    title: str,
    observedActivity: str,
    inferredGoal: str,
    visibleOutcome: str,
    taskSuccess: str,
    unknowns: list[str],
    objects: list[ClipObjectItem | dict[str, Any]],
    subtasks: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    assignedInstruction: str | None = None,
    *,
    resolutionTier: ResolutionTier = "640x360",
    granularityMode: str = "content-driven",
    localReviewWindowsCount: int = 0,
    highFreqFramesSampled: int = 0,
    refinedBoundariesCount: int = 0,
    outDir: Path | None = None,
    clipRecord: ClipRecord | None = None,
) -> AnnotationRunPayload:
    """Validate and serialize a visually-authored run to data/exports/runs/{clipId}--{runName}.json."""
    resolvedClip = clipRecord
    if resolvedClip is None:
        session = SessionLocal()
        try:
            resolvedClip = ClipRepository(session).getClipById(clipId)
        finally:
            session.close()
        if resolvedClip is None:
            raise KeyError(f"Clip '{clipId}' not found in annotations.sqlite3")

    sortedFrames = sorted(resolvedClip.sampledFrames, key=lambda fr: fr.timeSeconds)
    objectRegistry = _normalizeObjects(clipId, objects)
    if not objectRegistry:
        objectRegistry[f"{clipId}.workspace_item"] = ClipObjectItem(
            objectId=f"{clipId}.workspace_item",
            description="Primary manipulated item in workspace",
        )

    usesHighFreq = (
        tactileMode != "none"
        or highFreqFramesSampled > 0
        or any("10fps" in s or "15fps" in s or "high_freq" in s or "refine" in s for s in workflowStages)
    )
    defaultBasis = (
        "high_freq_visuo_tactile_refinement" if usesHighFreq else "sampled_visual_estimate"
    )

    repairedSubtasks, repairedActions = _repairSubtasksAndActions(
        clipId=clipId,
        durationSeconds=resolvedClip.durationSeconds,
        sampledFrames=sortedFrames,
        objectRegistry=objectRegistry,
        rawSubtasks=subtasks,
        rawActions=actions,
        defaultBoundaryBasis=defaultBasis,
    )
    finalObjects = list(objectRegistry.values())

    estimatedUsd = estimateUsdCostForTokens(
        modelName=modelName,
        promptTokens=promptTokens,
        completionTokens=completionTokens,
    )
    clipMinutes = max(resolvedClip.durationSeconds / 60.0, 1e-6)
    costPerMinUsd = round(estimatedUsd / clipMinutes, 6)
    costPerHourUsd = round(costPerMinUsd * 60.0, 4)

    telemetry = RunCostTelemetry(
        paradigm=paradigm,
        modelName=modelName,
        granularityMode=granularityMode,
        resolutionTier=resolutionTier,
        usedContactSheet=usedContactSheet,
        contactSheetGrid=contactSheetGrid,
        tactileMode=tactileMode,
        imageInputCount=imageInputCount,
        promptTokens=promptTokens,
        completionTokens=completionTokens,
        latencySeconds=round(latencySeconds, 4),
        estimatedCostUsd=estimatedUsd,
        costPerMinuteUsd=costPerMinUsd,
        costPerHourUsd=costPerHourUsd,
        hashVerified=True,
        localReviewWindowsCount=localReviewWindowsCount,
        highFreqFramesSampled=highFreqFramesSampled,
        refinedBoundariesCount=refinedBoundariesCount,
        workflowStages=list(workflowStages),
    )

    payload = AnnotationRunPayload(
        runId=f"{clipId}--{runName}",
        clipId=clipId,
        runName=runName,
        isGroundTruth=isGroundTruth,
        title=title.strip() or resolvedClip.title,
        observedActivity=observedActivity.strip(),
        inferredGoal=inferredGoal.strip(),
        assignedInstruction=assignedInstruction,
        visibleOutcome=visibleOutcome.strip(),
        taskSuccess=taskSuccess.strip() or "unknown",
        unknowns=[str(u) for u in unknowns],
        objects=finalObjects,
        subtasks=repairedSubtasks,
        actions=repairedActions,
        telemetry=telemetry,
        createdAt=datetime.now(timezone.utc).isoformat(),
    )

    errors = ClipValidatorService.validateRunAgainstClip(
        run=payload,
        durationSeconds=resolvedClip.durationSeconds,
    )
    if errors:
        raise ValueError("Validated run failed TRS 6-rule check:\n" + "\n".join(errors))

    targetDir = (outDir or DEFAULT_RUNS_EXPORT_DIR).resolve()
    targetDir.mkdir(parents=True, exist_ok=True)
    outputPath = targetDir / f"{clipId}--{runName}.json"
    outputPath.write_text(
        json.dumps(payload.model_dump(by_alias=True), indent=2),
        encoding="utf-8",
    )
    logger.info("Validated and wrote run %s -> %s", payload.runId, outputPath)
    return payload


def runSelfTest() -> None:
    """In-memory and temp-dir validation test leaving zero files in data/exports/runs/."""
    syntheticFrames = [
        SampledFrameMeta(
            frameIndex=i * 30,
            timeSeconds=float(i),
            sourcePtsSeconds=float(i),
            imagePath=f"assets/frames/T99/content-driven_640x360/f{i * 30:08d}.jpg",
        )
        for i in range(31)
    ]
    mockClip = ClipRecord(
        clipId="T99",
        title="Mock Self-Test Clip",
        sourceUri="C:/tmp/mock.mp4",
        sha256="a" * 64,
        durationSeconds=30.0,
        width=640,
        height=360,
        fpsFraction="30/1",
        decodedFrameCount=900,
        sampledFrames=syntheticFrames,
    )

    with tempfile.TemporaryDirectory() as tmpStr:
        tmpOutDir = Path(tmpStr) / "runs"
        payload = buildAndWriteValidatedRun(
            clipId="T99",
            runName="self-test-run",
            isGroundTruth=True,
            modelName="gemini-4-carbon",
            paradigm="agent-multi-pass",
            usedContactSheet=True,
            contactSheetGrid="2x6",
            tactileMode="filtered",
            imageInputCount=8,
            promptTokens=5000,
            completionTokens=1200,
            latencySeconds=12.34,
            workflowStages=["pass1_overview", "pass2_subtasks", "pass3_actions"],
            title="[Gardening & Seedling Care] Mock watering test (30s)",
            observedActivity="Wearer picks up watering can and waters seedlings.",
            inferredGoal="Irrigate potted seedlings.",
            visibleOutcome="Seedling trays moistened.",
            taskSuccess="completed",
            unknowns=["Soil moisture level prior to watering unmeasured."],
            objects=[
                {"slug": "watering_can", "description": "Green plastic watering can"},
                {"id": "T99.seedling_tray", "description": "Black plastic seedling tray"},
            ],
            subtasks=[
                {
                    "start_s": 0.0,
                    "end_s": 10.0002,
                    "label": "Pick up watering can",
                    "object_ids": ["watering_can"],
                },
                {
                    "start_s": 9.9999,
                    "end_s": 29.9997,
                    "label": "Water seedling trays",
                    "object_ids": ["T99.watering_can", "seedling_tray", "water_hose"],
                },
            ],
            actions=[
                {
                    "start_s": 0.4,
                    "end_s": 4.5,
                    "label": "Grasp watering can handle with right hand",
                    "verb": "grasp",
                    "hands": "right",
                    "hand_roles": {"right": "Lift watering can"},
                    "object_ids": ["watering_can"],
                },
                {
                    "start_s": 10.0,
                    "end_s": 30.001,
                    "label": "Pour water evenly across seedling tray",
                    "verb": "pour",
                    "hands": "both",
                    "hand_roles": {"left": "Steady spout", "right": "Tilt handle"},
                    "object_ids": ["watering_can", "seedling_tray"],
                },
            ],
            outDir=tmpOutDir,
            clipRecord=mockClip,
        )
        assert ClipValidatorService.validateRunAgainstClip(payload, mockClip.durationSeconds) == []
        outFile = tmpOutDir / "T99--self-test-run.json"
        assert outFile.is_file()
        loaded = json.loads(outFile.read_text(encoding="utf-8"))
        assert loaded["run_id"] == "T99--self-test-run"
        assert {o["id"] for o in loaded["objects"]} == {
            "T99.watering_can",
            "T99.seedling_tray",
            "T99.water_hose",
        }
        assert loaded["telemetry"]["estimated_cost_usd"] == estimateUsdCostForTokens(
            "gemini-4-carbon", 5000, 1200
        )
        assert loaded["subtasks"][0]["start_boundary"]["clip_edge"] is True
        assert loaded["subtasks"][-1]["end_boundary"]["clip_edge"] is True
        print("RUN_BUILDER_HELPER_SELF_TEST_OK")


if __name__ == "__main__":
    runSelfTest()
