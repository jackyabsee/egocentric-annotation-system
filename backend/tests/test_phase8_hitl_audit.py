"""Phase 8 verification suite for GT-blind Uncertainty Gate and Selective HITL audit trails."""

from __future__ import annotations

from datetime import datetime, timezone

from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    ClipRecord,
    RunCostTelemetry,
    SegmentSpan,
)
from app.service.hitl import SelectiveHitlAuditService, SpanRiskScore


def _makeSpan(
    segId: str,
    level: str,
    startSec: float,
    endSec: float,
    label: str,
    verb: str | None = None,
    hands: str = "right",
    parentId: str | None = None,
    objectIds: list[str] | None = None,
    bracketHalf: float = 0.20,
) -> SegmentSpan:
    """Create a minimal valid SegmentSpan for Phase 8 HITL tests."""
    return SegmentSpan(
        segmentId=segId,
        level=level,  # type: ignore[arg-type]
        parentId=parentId,
        startSeconds=startSec,
        endSeconds=endSec,
        label=label,
        verb=verb,
        hands=hands,  # type: ignore[arg-type]
        objectIds=["S1.knife"] if objectIds is None else objectIds,
        startBoundary=BoundaryEstimate(
            estimateSeconds=startSec,
            rangeSeconds=(max(0.0, startSec - bracketHalf), startSec + bracketHalf),
            basis="sampled_visual_estimate",
        ),
        endBoundary=BoundaryEstimate(
            estimateSeconds=endSec,
            rangeSeconds=(max(0.0, endSec - bracketHalf), endSec + bracketHalf),
            basis="sampled_visual_estimate",
        ),
    )


def _makeRun(
    clipId: str,
    runName: str,
    actions: list[SegmentSpan],
    objects: list[ClipObjectItem] | None = None,
    isGt: bool = False,
) -> AnnotationRunPayload:
    """Create a minimal valid AnnotationRunPayload covering [0, 20.0)."""
    nowIso = datetime.now(timezone.utc).isoformat()
    objs = objects if objects is not None else [ClipObjectItem(objectId="S1.knife", description="Chef knife")]
    subs = [_makeSpan(f"{clipId}.s01", "subtask", 0.0, 20.0, "Prepare food", objectIds=[objs[0].objectId])]
    return AnnotationRunPayload(
        runId=f"{clipId}--{runName}",
        clipId=clipId,
        runName=runName,
        isGroundTruth=isGt,
        title="Test Clip",
        objects=objs,
        subtasks=subs,
        actions=actions,
        telemetry=RunCostTelemetry(paradigm="agent-multi-pass", modelName="test-model"),
        createdAt=nowIso,
    )


def testUncertaintyGateRankingAndErrorCaptureMetrics() -> None:
    """High-disagreement brief/unknown-hand spans must outrank high-consensus spans cleanly."""
    clip = ClipRecord(
        clipId="S1",
        title="Test Kitchen Clip",
        sourceUri="https://example.com/s1.mp4",
        sha256="a" * 64,
        durationSeconds=20.0,
        width=640,
        height=360,
        fpsFraction="30/1",
        decodedFrameCount=600,
    )
    # Action 0: high consensus with secondary model, controlled verb, known hand, clean bracket
    aConsensus = _makeSpan("S1.a01", "action", 1.0, 6.0, "Cut carrot on board", verb="cut", hands="right", parentId="S1.s01")
    # Action 1: brief (<2.2s), unknown hand, missing object, out-of-vocab verb, disagrees with secondary
    aUncertain = _makeSpan(
        "S1.a02",
        "action",
        9.0,
        10.2,
        "Fumble item",
        verb="fumble",
        hands="unknown",
        parentId="S1.s01",
        objectIds=[],
        bracketHalf=0.80,
    )
    primRun = _makeRun("S1", "ours-primary", [aConsensus, aUncertain])
    secRun = _makeRun(
        "S1",
        "sec-carbon",
        [
            _makeSpan("S1.a01", "action", 1.0, 6.0, "Cut carrot on board", verb="cut", hands="right", parentId="S1.s01"),
            _makeSpan("S1.a02", "action", 13.0, 17.0, "Wipe table with cloth", verb="wipe", hands="left", parentId="S1.s01"),
        ],
    )

    scored = SelectiveHitlAuditService.scoreRunSpans(clip, primRun, [secRun], tactileStream=None)
    assert len(scored) == 2
    assert scored[1].riskScore > scored[0].riskScore
    assert "unknown_hand" in scored[1].reasons
    assert "brief_action_lt_2.2s" in scored[1].reasons

    # Test AUROC = 1.0 and ErrorPrecision@20% = 100.0 on cleanly separable synthetic list
    synScores = [
        SpanRiskScore("S1", f"s{i}", i, 0.9 - 0.1 * i, 0, 0, 0, 0, 0, 0, 0, ("test",))
        for i in range(5)
    ]
    synErrors = [1, 1, 0, 0, 0]
    metrics = SelectiveHitlAuditService.computeErrorCaptureMetrics(synScores, synErrors, budgetPcts=(20,))
    assert metrics["auroc"] == 1.0
    assert metrics["error_precision_at_20"] == 100.0


def testSelectiveHitlAuditPreservesUnflaggedAndRecordsRevisionTrails() -> None:
    """Flagged errors are corrected with SegmentRevisionEntry & widened bounds; unflagged stay intact."""
    clip = ClipRecord(
        clipId="S1",
        title="Test Kitchen Clip",
        sourceUri="https://example.com/s1.mp4",
        sha256="b" * 64,
        durationSeconds=20.0,
        width=640,
        height=360,
        fpsFraction="30/1",
        decodedFrameCount=600,
    )
    # Pred action 0: unflagged & accurate
    p0 = _makeSpan("S1.a01", "action", 1.0, 5.0, "Cut carrot", verb="cut", hands="right", parentId="S1.s01")
    # Pred action 1: flagged boundary + verb + object error
    p1 = _makeSpan("S1.a02", "action", 7.0, 9.0, "Adjust unknown", verb="adjust", hands="left", parentId="S1.s01")
    # Pred action 2: flagged ungrounded false positive duplicate -> should be pruned
    p2 = _makeSpan("S1.a03", "action", 16.0, 18.0, "Extra duplicate", verb="hold", hands="left", parentId="S1.s01")

    gt0 = _makeSpan("S1.g01", "action", 1.0, 5.0, "Cut carrot", verb="cut", hands="right", parentId="S1.s01")
    gt1 = _makeSpan(
        "S1.g02",
        "action",
        6.2,
        10.4,
        "Place bowl on counter",
        verb="place",
        hands="both",
        parentId="S1.s01",
        objectIds=["S1.bowl"],
    )

    primRun = _makeRun("S1", "ours-primary", [p0, p1, p2])
    gtRun = _makeRun(
        "S1",
        "ground-truth-visual",
        [gt0, gt1],
        objects=[
            ClipObjectItem(objectId="S1.knife", description="Chef knife"),
            ClipObjectItem(objectId="S1.bowl", description="Ceramic bowl"),
        ],
        isGt=True,
    )
    scoreMap = {
        1: SpanRiskScore("S1", "S1.a02", 1, 0.85, 0.8, 0.7, 0.5, 0.1, 0.0, 0.0, 0.0, ("ensemble_semantic_disagreement",)),
        2: SpanRiskScore("S1", "S1.a03", 2, 0.80, 0.8, 0.8, 0.0, 0.2, 0.0, 0.0, 0.0, ("ensemble_boundary_disagreement",)),
    }

    audited, stats = SelectiveHitlAuditService.applySelectiveHitlAudit(
        clip=clip,
        primaryRun=primRun,
        referenceRun=gtRun,
        selectedActionIndices={1, 2},
        newRunName="ours-step3-hitl-20pct",
        budgetPct=20,
        scoreByIndex=scoreMap,
    )

    assert stats == {"flagged": 2, "edited": 1, "accepted": 0, "pruned": 1}
    assert len(audited.actions) == 2

    # Unflagged p0 preserved & auto-accepted
    assert audited.actions[0].segmentId == "S1.a01"
    assert audited.actions[0].reviewStatus == "accepted"
    assert len(audited.actions[0].revisions) == 0

    # Flagged p1 revised with SegmentRevisionEntry + widened bounds + new object registered
    edited = audited.actions[1]
    assert edited.startSeconds == 6.2
    assert edited.endSeconds == 10.4
    assert edited.verb == "place"
    assert edited.hands == "both"
    assert edited.reviewStatus == "needs_changes"
    assert edited.startBoundary.basis == "user_edit_preserving_or_widening_original_range"
    assert edited.startBoundary.rangeSeconds[0] <= 6.2 <= edited.startBoundary.rangeSeconds[1]
    assert len(edited.revisions) == 1
    assert edited.revisions[0].previous.label == "Adjust unknown"
    assert edited.revisions[0].previous.startSeconds == 7.0
    assert any(obj.objectId == "S1.bowl" for obj in audited.objects)
