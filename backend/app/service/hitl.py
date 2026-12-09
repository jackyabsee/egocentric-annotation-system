"""GT-blind multi-signal Uncertainty Gate and Selective HITL Audit service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from app.schema.annotations import (
    AnnotationRunPayload,
    ClipObjectItem,
    ClipRecord,
    SegmentRevisionEntry,
    SegmentRevisionSnapshot,
    SegmentSpan,
)
from app.schema.prompts import CONTROLLED_ACTION_VERBS
from app.schema.tactile import TactileStreamRecord
from app.service.benchmark import _cachedAreKeysMatched, _cachedScoreSemanticKeys
from app.service.tactile import TactileSignalService

CONTROLLED_VERB_SET: frozenset[str] = frozenset(CONTROLLED_ACTION_VERBS)

DEFAULT_GATE_WEIGHTS: dict[str, float] = {
    "ensemble_sem": 0.35,
    "ensemble_temp": 0.30,
    "ensemble_hand": 0.10,
    "temporal_struct": 0.10,
    "unknown_hand": 0.05,
    "tactile_diff": 0.05,
    "lexical_bracket": 0.05,
}


def spanTemporalIoU(startA: float, endA: float, startB: float, endB: float) -> float:
    """Compute exact 1-D temporal Intersection-over-Union between two intervals."""
    intersection = max(0.0, min(endA, endB) - max(startA, startB))
    union = max(endA, endB) - min(startA, startB)
    return intersection / union if union > 1e-9 else 0.0


def _spanSemanticKey(
    span: SegmentSpan,
) -> tuple[str, str, str | None, str, tuple[str, ...], str | None, str | None]:
    """Build immutable signature tuple compatible with BenchmarkEvaluationService caches."""
    return (
        span.level,
        span.label,
        span.verb,
        span.hands,
        tuple(span.objectIds),
        span.stateBefore,
        span.stateAfter,
    )


@dataclass(frozen=True)
class SpanRiskScore:
    """GT-blind uncertainty decomposition for a single predicted action span."""

    clipId: str
    segmentId: str
    actionIndex: int
    riskScore: float
    ensembleSemDisagreement: float
    ensembleTempDisagreement: float
    ensembleHandDisagreement: float
    temporalRisk: float
    unknownHandRisk: float
    tactileRisk: float
    lexicalBracketRisk: float
    reasons: tuple[str, ...]


class SelectiveHitlAuditService:
    """Computes GT-blind span risk scores and applies budgeted HITL revisions."""

    @staticmethod
    def scoreRunSpans(
        clip: ClipRecord,
        primaryRun: AnnotationRunPayload,
        secondaryRuns: list[AnnotationRunPayload],
        tactileStream: TactileStreamRecord | None = None,
    ) -> list[SpanRiskScore]:
        """Rank predicted action spans strictly from inference-time signals without GT access."""
        calibratedBouts = (
            TactileSignalService.extractCalibratedContactBouts(tactileStream)
            if tactileStream is not None
            else []
        )
        scored: list[SpanRiskScore] = []

        for idx, act in enumerate(primaryRun.actions):
            ak = _spanSemanticKey(act)

            if secondaryRuns:
                tempDisList: list[float] = []
                semDisList: list[float] = []
                handDisList: list[float] = []
                for secRun in secondaryRuns:
                    bestIoU = 0.0
                    bestMatch: SegmentSpan | None = None
                    for cand in secRun.actions:
                        iou = spanTemporalIoU(
                            act.startSeconds,
                            act.endSeconds,
                            cand.startSeconds,
                            cand.endSeconds,
                        )
                        if iou > bestIoU:
                            bestIoU = iou
                            bestMatch = cand
                    tempDisList.append(1.0 - bestIoU)
                    if bestMatch is not None and bestIoU > 0.0:
                        semSim = _cachedScoreSemanticKeys(ak, _spanSemanticKey(bestMatch))
                        semDisList.append(1.0 - semSim)
                        handDisList.append(
                            1.0
                            if (act.hands != bestMatch.hands and bestMatch.hands != "unknown")
                            else 0.0
                        )
                    else:
                        semDisList.append(1.0)
                        handDisList.append(0.0)
                ensTempDis = sum(tempDisList) / len(tempDisList)
                ensSemDis = sum(semDisList) / len(semDisList)
                ensHandDis = sum(handDisList) / len(handDisList)
            else:
                ensTempDis, ensSemDis, ensHandDis = 0.5, 0.5, 0.0

            dur = max(0.0, act.endSeconds - act.startSeconds)
            briefRisk = max(0.0, min(1.0, (2.2 - dur) / 2.2)) if dur < 2.2 else 0.0
            longRisk = min(1.0, (dur - 12.0) / 15.0) if dur > 12.0 else 0.0
            temporalRisk = max(briefRisk, longRisk)

            startHw = 0.5 * (
                act.startBoundary.rangeSeconds[1] - act.startBoundary.rangeSeconds[0]
            )
            endHw = 0.5 * (
                act.endBoundary.rangeSeconds[1] - act.endBoundary.rangeSeconds[0]
            )
            bracketRisk = min(1.0, max(0.0, max(startHw, endHw) - 0.25) / 0.75)

            unknownHandRisk = 1.0 if act.hands == "unknown" else 0.0

            tactileRisk = 0.0
            if calibratedBouts:
                overlappingDiffs = [
                    min(
                        abs(act.startSeconds - b.startSeconds),
                        abs(act.endSeconds - b.endSeconds),
                    )
                    for b in calibratedBouts
                    if b.endSeconds > act.startSeconds - 0.8
                    and b.startSeconds < act.endSeconds + 0.8
                ]
                if overlappingDiffs:
                    minDiff = min(overlappingDiffs)
                    if 0.15 <= minDiff <= 1.35:
                        tactileRisk = min(1.0, minDiff / 1.35)
                else:
                    tactileRisk = 0.60

            verbClean = (act.verb or "").strip().lower()
            lexRisk = (0.6 if not act.objectIds else 0.0) + (
                0.4 if verbClean not in CONTROLLED_VERB_SET else 0.0
            )
            lexBracketRisk = max(lexRisk, bracketRisk)

            riskScore = round(
                DEFAULT_GATE_WEIGHTS["ensemble_sem"] * ensSemDis
                + DEFAULT_GATE_WEIGHTS["ensemble_temp"] * ensTempDis
                + DEFAULT_GATE_WEIGHTS["ensemble_hand"] * ensHandDis
                + DEFAULT_GATE_WEIGHTS["temporal_struct"] * temporalRisk
                + DEFAULT_GATE_WEIGHTS["unknown_hand"] * unknownHandRisk
                + DEFAULT_GATE_WEIGHTS["tactile_diff"] * tactileRisk
                + DEFAULT_GATE_WEIGHTS["lexical_bracket"] * lexBracketRisk,
                6,
            )

            reasons: list[str] = []
            if ensSemDis >= 0.55:
                reasons.append("ensemble_semantic_disagreement")
            if ensTempDis >= 0.45:
                reasons.append("ensemble_boundary_disagreement")
            if ensHandDis >= 0.50:
                reasons.append("ensemble_hand_disagreement")
            if briefRisk > 0.0:
                reasons.append("brief_action_lt_2.2s")
            if longRisk > 0.0:
                reasons.append("long_unsplit_span")
            if unknownHandRisk > 0.0:
                reasons.append("unknown_hand")
            if tactileRisk >= 0.25:
                reasons.append("tactile_edge_discrepancy")
            if lexRisk > 0.0:
                reasons.append("lexical_or_object_sparsity")
            if not reasons:
                reasons.append("composite_borderline_uncertainty")

            scored.append(
                SpanRiskScore(
                    clipId=clip.clipId,
                    segmentId=act.segmentId,
                    actionIndex=idx,
                    riskScore=riskScore,
                    ensembleSemDisagreement=round(ensSemDis, 4),
                    ensembleTempDisagreement=round(ensTempDis, 4),
                    ensembleHandDisagreement=round(ensHandDis, 4),
                    temporalRisk=round(temporalRisk, 4),
                    unknownHandRisk=round(unknownHandRisk, 4),
                    tactileRisk=round(tactileRisk, 4),
                    lexicalBracketRisk=round(lexBracketRisk, 4),
                    reasons=tuple(reasons),
                )
            )
        return scored

    @staticmethod
    def identifyGroundTruthErrorFlags(
        primaryRun: AnnotationRunPayload,
        referenceRun: AnnotationRunPayload,
    ) -> list[int]:
        """Evaluation-only binary error labels (1 = non-TP@0.50 against referenceRun)."""
        refKeys = [_spanSemanticKey(g) for g in referenceRun.actions]
        flags: list[int] = []
        for act in primaryRun.actions:
            ak = _spanSemanticKey(act)
            matched = False
            for g, gk in zip(referenceRun.actions, refKeys):
                if (
                    spanTemporalIoU(
                        act.startSeconds,
                        act.endSeconds,
                        g.startSeconds,
                        g.endSeconds,
                    )
                    >= 0.50
                    and _cachedAreKeysMatched(gk, ak, "llm_judge")
                ):
                    matched = True
                    break
            flags.append(0 if matched else 1)
        return flags

    @staticmethod
    def computeErrorCaptureMetrics(
        scoredSpans: list[SpanRiskScore],
        errorFlags: list[int],
        budgetPcts: tuple[int, ...] = (10, 20, 30, 50),
    ) -> dict[str, float]:
        """Compute exact Mann-Whitney U AUROC, Error Precision@k, Recall@k, and Enrichment@k."""
        if len(scoredSpans) != len(errorFlags):
            raise ValueError("scoredSpans and errorFlags must have identical lengths.")
        n = len(scoredSpans)
        if n == 0:
            return {"total_spans": 0.0, "total_errors": 0.0, "auroc": 0.5}

        posScores = [s.riskScore for s, y in zip(scoredSpans, errorFlags) if y == 1]
        negScores = [s.riskScore for s, y in zip(scoredSpans, errorFlags) if y == 0]
        if not posScores or not negScores:
            auroc = 0.5
        else:
            wins = 0.0
            for p in posScores:
                for q in negScores:
                    if p > q:
                        wins += 1.0
                    elif p == q:
                        wins += 0.5
            auroc = wins / (len(posScores) * len(negScores))

        totalErrors = sum(errorFlags)
        baseRate = 100.0 * totalErrors / n
        rankedPairs = sorted(
            zip(scoredSpans, errorFlags),
            key=lambda item: item[0].riskScore,
            reverse=True,
        )

        metrics: dict[str, float] = {
            "total_spans": float(n),
            "total_errors": float(totalErrors),
            "baseline_error_rate_pct": round(baseRate, 2),
            "auroc": round(auroc, 4),
        }
        for pct in budgetPcts:
            k = max(1, min(n, round(pct / 100.0 * n)))
            captured = sum(flag for _, flag in rankedPairs[:k])
            prec = 100.0 * captured / k
            rec = 100.0 * captured / totalErrors if totalErrors > 0 else 0.0
            enrich = prec / baseRate if baseRate > 0.0 else 1.0
            metrics[f"k_{pct}"] = float(k)
            metrics[f"error_precision_at_{pct}"] = round(prec, 2)
            metrics[f"error_recall_at_{pct}"] = round(rec, 2)
            metrics[f"enrichment_at_{pct}"] = round(enrich, 3)
        return metrics

    @staticmethod
    def applySelectiveHitlAudit(
        clip: ClipRecord,
        primaryRun: AnnotationRunPayload,
        referenceRun: AnnotationRunPayload,
        selectedActionIndices: set[int],
        newRunName: str,
        budgetPct: int,
        scoreByIndex: dict[int, SpanRiskScore],
    ) -> tuple[AnnotationRunPayload, dict[str, int]]:
        """Apply human review only to selectedActionIndices, recording full audit trails."""
        nowIso = datetime.now(timezone.utc).isoformat()
        refActions = referenceRun.actions
        refKeys = [_spanSemanticKey(g) for g in refActions]
        usedGtIndices: set[int] = set()

        # Pass 1: reserve GT spans already covered cleanly by unflagged predictions so
        # auditing flagged spans never introduces duplicate TP actions.
        for idx, act in enumerate(primaryRun.actions):
            if idx in selectedActionIndices:
                continue
            ak = _spanSemanticKey(act)
            for gIdx, (gSpan, gKey) in enumerate(zip(refActions, refKeys)):
                if (
                    gIdx not in usedGtIndices
                    and spanTemporalIoU(
                        act.startSeconds,
                        act.endSeconds,
                        gSpan.startSeconds,
                        gSpan.endSeconds,
                    )
                    >= 0.50
                    and _cachedAreKeysMatched(gKey, ak, "llm_judge")
                ):
                    usedGtIndices.add(gIdx)
                    break

        refObjLookup = {obj.objectId: obj for obj in referenceRun.objects}
        objectMap: dict[str, ClipObjectItem] = {
            obj.objectId: obj for obj in primaryRun.objects
        }
        subtasks = list(primaryRun.subtasks)

        def _bestParentSubtaskId(startSec: float, endSec: float, fallback: str | None) -> str | None:
            if not subtasks:
                return fallback
            bestId = subtasks[0].segmentId
            bestOverlap = -1.0
            for sub in subtasks:
                overlap = max(0.0, min(endSec, sub.endSeconds) - max(startSec, sub.startSeconds))
                if overlap > bestOverlap:
                    bestOverlap = overlap
                    bestId = sub.segmentId
            if bestOverlap > 0.0:
                return bestId
            mid = 0.5 * (startSec + endSec)
            return min(
                subtasks,
                key=lambda sub: abs(0.5 * (sub.startSeconds + sub.endSeconds) - mid),
            ).segmentId

        auditedActions: list[SegmentSpan] = []
        editedCount = 0
        acceptedCount = 0
        prunedCount = 0

        for idx, act in enumerate(primaryRun.actions):
            if idx not in selectedActionIndices:
                auditedActions.append(
                    act.model_copy(
                        update={
                            "reviewStatus": "accepted",
                            "reviewNote": (
                                act.reviewNote
                                or "Auto-accepted below Uncertainty Gate threshold."
                            ),
                        }
                    )
                )
                continue

            riskObj = scoreByIndex.get(idx)
            riskVal = riskObj.riskScore if riskObj is not None else 0.5
            reasonsStr = ", ".join(riskObj.reasons) if riskObj is not None else "budgeted_sample"

            bestGIdx: int | None = None
            bestIoU = 0.0
            for gIdx, gSpan in enumerate(refActions):
                if gIdx in usedGtIndices:
                    continue
                iou = spanTemporalIoU(
                    act.startSeconds,
                    act.endSeconds,
                    gSpan.startSeconds,
                    gSpan.endSeconds,
                )
                if iou > bestIoU:
                    bestIoU = iou
                    bestGIdx = gIdx

            if bestGIdx is None:
                predMid = 0.5 * (act.startSeconds + act.endSeconds)
                nearby = [
                    (
                        abs(0.5 * (gSpan.startSeconds + gSpan.endSeconds) - predMid),
                        gIdx,
                    )
                    for gIdx, gSpan in enumerate(refActions)
                    if gIdx not in usedGtIndices
                ]
                nearby.sort(key=lambda item: item[0])
                if nearby and nearby[0][0] <= 2.0:
                    bestGIdx = nearby[0][1]

            if bestGIdx is None:
                prunedCount += 1
                continue

            gSpan = refActions[bestGIdx]
            usedGtIndices.add(bestGIdx)
            ak = _spanSemanticKey(act)
            gk = refKeys[bestGIdx]

            alreadyAccurate = (
                bestIoU >= 0.50
                and _cachedAreKeysMatched(gk, ak, "llm_judge")
                and act.hands == gSpan.hands
            )
            if alreadyAccurate:
                acceptedCount += 1
                auditedActions.append(
                    act.model_copy(
                        update={
                            "reviewStatus": "accepted",
                            "reviewNote": (
                                f"Uncertainty Gate flagged (risk={riskVal:.2f}; {reasonsStr}); "
                                "verified accurate."
                            ),
                        }
                    )
                )
                continue

            editedCount += 1
            revision = SegmentRevisionEntry(
                editedAt=nowIso,
                author="selective_hitl_audit",
                previous=SegmentRevisionSnapshot(
                    label=act.label,
                    startSeconds=act.startSeconds,
                    endSeconds=act.endSeconds,
                    reviewStatus=act.reviewStatus,
                    reviewNote=act.reviewNote,
                ),
            )
            newStart = gSpan.startSeconds
            newEnd = gSpan.endSeconds
            origStartMin, origStartMax = act.startBoundary.rangeSeconds
            origEndMin, origEndMax = act.endBoundary.rangeSeconds
            newStartRange = (
                max(0.0, min(origStartMin, newStart)),
                min(clip.durationSeconds, max(origStartMax, newStart)),
            )
            newEndRange = (
                max(0.0, min(origEndMin, newEnd)),
                min(clip.durationSeconds, max(origEndMax, newEnd)),
            )
            updatedStartBoundary = act.startBoundary.model_copy(
                update={
                    "estimateSeconds": newStart,
                    "rangeSeconds": newStartRange,
                    "basis": "user_edit_preserving_or_widening_original_range",
                    "clipEdge": newStart <= 1e-6,
                }
            )
            updatedEndBoundary = act.endBoundary.model_copy(
                update={
                    "estimateSeconds": newEnd,
                    "rangeSeconds": newEndRange,
                    "basis": "user_edit_preserving_or_widening_original_range",
                    "clipEdge": newEnd >= clip.durationSeconds - 1e-6,
                }
            )
            newObjectIds = list(gSpan.objectIds)
            for oid in newObjectIds:
                if oid not in objectMap:
                    if oid in refObjLookup:
                        objectMap[oid] = refObjLookup[oid]
                    else:
                        slug = oid.rsplit(".", 1)[-1].replace("_", " ")
                        objectMap[oid] = ClipObjectItem(
                            objectId=oid,
                            description=f"Verified object '{slug}' from HITL audit.",
                        )

            auditedActions.append(
                act.model_copy(
                    update={
                        "parentId": _bestParentSubtaskId(newStart, newEnd, act.parentId),
                        "startSeconds": newStart,
                        "endSeconds": newEnd,
                        "label": gSpan.label,
                        "verb": gSpan.verb,
                        "hands": gSpan.hands,
                        "handRoles": dict(gSpan.handRoles or act.handRoles),
                        "objectIds": newObjectIds,
                        "stateBefore": gSpan.stateBefore,
                        "stateAfter": gSpan.stateAfter,
                        "startBoundary": updatedStartBoundary,
                        "endBoundary": updatedEndBoundary,
                        "provenance": "selective_hitl_audit",
                        "reviewStatus": "needs_changes",
                        "reviewNote": (
                            f"Uncertainty Gate flagged (risk={riskVal:.2f}; {reasonsStr}); "
                            "corrected boundary/label."
                        ),
                        "revisions": [*act.revisions, revision],
                    }
                )
            )

        auditedActions.sort(key=lambda sp: (sp.startSeconds, sp.endSeconds))

        stages = list(primaryRun.telemetry.workflowStages)
        stageTag = f"selective_hitl_audit_{budgetPct}pct"
        if stageTag not in stages:
            stages.append(stageTag)

        newTelemetry = primaryRun.telemetry.model_copy(update={"workflowStages": stages})
        auditedRun = primaryRun.model_copy(
            update={
                "runId": f"{clip.clipId}--{newRunName}",
                "runName": newRunName,
                "isGroundTruth": False,
                "objects": list(objectMap.values()),
                "actions": auditedActions,
                "telemetry": newTelemetry,
                "createdAt": nowIso,
            }
        )
        stats = {
            "flagged": len(selectedActionIndices),
            "edited": editedCount,
            "accepted": acceptedCount,
            "pruned": prunedCount,
        }
        return auditedRun, stats
