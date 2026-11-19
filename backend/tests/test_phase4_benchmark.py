"""Phase 4 verification suite for segmentation metrics, Pareto frontier, and benchmark APIs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.benchmarks import getBenchmarkService
from app.api.clips import getClipService
from app.main import createApp
from app.model.entities import Base
from app.repository.storage import BenchmarkRepository, ClipRepository
from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    ClipRecord,
    RunCostTelemetry,
    SegmentSpan,
)
from app.service.benchmark import BenchmarkEvaluationService
from app.service.clips import ClipManagementService


def _makeSpan(
    segId: str,
    level: str,
    startSec: float,
    endSec: float,
    label: str,
    verb: str | None = None,
    hands: str = "right",
    parentId: str | None = None,
    objectId: str = "C1.item",
) -> SegmentSpan:
    """Create a valid minimal SegmentSpan for analytical metric verification."""
    return SegmentSpan(
        segmentId=segId,
        level=level,  # type: ignore[arg-type]
        parentId=parentId,
        startSeconds=startSec,
        endSeconds=endSec,
        label=label,
        verb=verb,
        hands=hands,  # type: ignore[arg-type]
        objectIds=[objectId],
        startBoundary=BoundaryEstimate(
            estimateSeconds=startSec,
            rangeSeconds=(startSec, startSec),
            basis="sampled_visual_estimate",
        ),
        endBoundary=BoundaryEstimate(
            estimateSeconds=endSec,
            rangeSeconds=(endSec, endSec),
            basis="sampled_visual_estimate",
        ),
    )


def testAnalyticalSegmentationMetricsAndSynonymMatching() -> None:
    """Verify exact mathematical formulas for tIoU, F1@tau, Edit Score, MoF, and Boundary Error."""
    assert BenchmarkEvaluationService.computeTemporalIoU(0.0, 10.0, 5.0, 15.0) == pytest.approx(
        5.0 / 15.0
    )
    assert BenchmarkEvaluationService.computeTemporalIoU(0.0, 4.0, 5.0, 9.0) == 0.0

    gtActions = [
        _makeSpan("C1.a01", "action", 0.0, 10.0, "Cut sausage on board", verb="cut", hands="right", parentId="C1.s01"),
        _makeSpan("C1.a02", "action", 10.0, 20.0, "Stir egg in pan", verb="stir", hands="both", parentId="C1.s01"),
    ]
    # Candidate 1: synonym verbs ('slice' == 'cut', 'toss' == 'stir') with slight 1s boundary shift at 10s -> 11s.
    candActions = [
        _makeSpan("C1.a01", "action", 0.0, 11.0, "Slice sausage pieces", verb="slice", hands="right", parentId="C1.s01"),
        _makeSpan("C1.a02", "action", 11.0, 20.0, "Toss omelet in wok", verb="toss", hands="left", parentId="C1.s01"),
    ]

    # tIoU(a01) = 10/11 = 0.909 >= 0.75; tIoU(a02) = 9/10 = 0.90 >= 0.75.
    metricsSem = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=20.0,
        referenceSpans=gtActions,
        candidateSpans=candActions,
        matchMode="verb_or_token",
        evaluateHands=True,
    )
    assert metricsSem.f1At50 == pytest.approx(100.0)
    assert metricsSem.f1At75 == pytest.approx(100.0)
    assert metricsSem.editScore == pytest.approx(100.0)
    assert metricsSem.mofAccuracy == pytest.approx(95.0, abs=1.5)
    assert metricsSem.handAccuracy == pytest.approx(50.0, abs=1.5)  # [0,10) matches right; [10,20) mismatches gt='both'
    assert metricsSem.meanBoundaryErrorSeconds == pytest.approx(0.5)

    # Under strict_verb_hand, second span fails hand match ('both' != 'left') -> TP=1, FP=1, FN=1 => F1=50%.
    metricsStrict = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=20.0,
        referenceSpans=gtActions,
        candidateSpans=candActions,
        matchMode="strict_verb_hand",
        evaluateHands=True,
    )
    assert metricsStrict.f1At50 == pytest.approx(50.0)

    # Over-segmentation check: splitting 1 GT action [0, 10) into 4 fragments penalizes F1 and Edit Score.
    oversegPreds = [
        _makeSpan(f"C1.a0{k}", "action", (k - 1) * 2.5, k * 2.5, "Cut item", verb="cut", parentId="C1.s01")
        for k in range(1, 5)
    ]
    oversegMetrics = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=10.0,
        referenceSpans=[gtActions[0]],
        candidateSpans=oversegPreds,
        matchMode="verb_or_token",
    )
    assert oversegMetrics.oversegmentationRatio == pytest.approx(4.0)
    assert oversegMetrics.f1At50 == 0.0  # Max fragment tIoU is 2.5 / 10.0 = 0.25 < 0.50
    assert oversegMetrics.editScore == pytest.approx(25.0)  # 1 match, 3 insertions -> (1 - 3/4) * 100


def testParetoFrontierSuitePersistenceExportsAndEndpoints(tmp_path: Path) -> None:
    """Verify Pareto dominance, SQLite suite persistence, CSV/MD/LaTeX exports, and REST APIs."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase4.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    sessionMaker = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = sessionMaker()

    clipRepo = ClipRepository(session)
    benchRepo = BenchmarkRepository(session)
    clipService = ClipManagementService(clipRepo)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

    clip = ClipRecord(
        clipId="B1",
        title="Benchmark synthetic clip",
        sourceUri="https://example.com/b1.mp4",
        sha256="a" * 64,
        durationSeconds=20.0,
        width=640,
        height=360,
        fpsFraction="30/1",
        decodedFrameCount=600,
    )
    clipRepo.upsertClip(clip)

    nowIso = datetime.now(timezone.utc).isoformat()
    commonObjects = [ClipObjectItem(objectId="B1.item", description="Target object")]
    fullSubtask = [_makeSpan("B1.s01", "subtask", 0.0, 20.0, "Prepare and stir item", objectId="B1.item")]
    gtActions = [
        _makeSpan("B1.a01", "action", 0.0, 10.0, "Cut item", verb="cut", hands="right", parentId="B1.s01", objectId="B1.item"),
        _makeSpan("B1.a02", "action", 10.0, 20.0, "Stir item", verb="stir", hands="both", parentId="B1.s01", objectId="B1.item"),
    ]

    # Ground Truth run
    gtRun = AnnotationRunPayload(
        runId="B1--gt",
        clipId="B1",
        runName="manual-ground-truth",
        isGroundTruth=True,
        title="Benchmark synthetic clip",
        objects=commonObjects,
        subtasks=fullSubtask,
        actions=gtActions,
        telemetry=RunCostTelemetry(
            paradigm="manual",
            modelName="human-expert",
            costPerMinuteUsd=0.0,
        ),
        createdAt=nowIso,
    )
    clipService.registerRun("B1", gtRun)

    # Candidate A: Cheap & Fast ($0.01/min, moderate accuracy: 1 coarse whole-clip action) -> Pareto optimal!
    cheapRun = AnnotationRunPayload(
        runId="B1--cheap",
        clipId="B1",
        runName="gemini-flash-whole-clip",
        title="Cheap run",
        objects=commonObjects,
        subtasks=fullSubtask,
        actions=[
            _makeSpan("B1.a01", "action", 0.0, 20.0, "Cut item", verb="cut", hands="right", parentId="B1.s01", objectId="B1.item")
        ],
        telemetry=RunCostTelemetry(
            paradigm="vlm-zero-shot",
            modelName="gemini-2.5-flash",
            imageInputCount=1,
            estimatedCostUsd=0.0033,
            costPerMinuteUsd=0.01,
        ),
        createdAt=nowIso,
    )
    clipService.registerRun("B1", cheapRun)

    # Candidate B: High Accuracy Agent ($0.05/min, near-perfect accuracy) -> Pareto optimal!
    agentRun = AnnotationRunPayload(
        runId="B1--agent",
        clipId="B1",
        runName="agent-3pass-contact-sheet",
        title="Agent run",
        objects=commonObjects,
        subtasks=fullSubtask,
        actions=gtActions,
        telemetry=RunCostTelemetry(
            paradigm="agent-multi-pass",
            modelName="gemini-2.5-flash",
            usedContactSheet=True,
            contactSheetGrid="5x3",
            imageInputCount=4,
            estimatedCostUsd=0.0167,
            costPerMinuteUsd=0.05,
        ),
        createdAt=nowIso,
    )
    clipService.registerRun("B1", agentRun)

    # Candidate C: Expensive Single-Frame ($0.20/min, worse than Agent) -> Strictly Dominated!
    dominatedRun = AnnotationRunPayload(
        runId="B1--dominated",
        clipId="B1",
        runName="vlm-10f-raw-frames-expensive",
        title="Dominated run",
        objects=commonObjects,
        subtasks=fullSubtask,
        actions=[
            _makeSpan("B1.a01", "action", 0.0, 14.0, "Cut item", verb="cut", hands="right", parentId="B1.s01", objectId="B1.item"),
            _makeSpan("B1.a02", "action", 14.0, 20.0, "Stir item", verb="stir", hands="both", parentId="B1.s01", objectId="B1.item"),
        ],
        telemetry=RunCostTelemetry(
            paradigm="vlm-zero-shot",
            modelName="gemini-2.5-pro",
            usedContactSheet=False,
            imageInputCount=60,
            estimatedCostUsd=0.0667,
            costPerMinuteUsd=0.20,
        ),
        createdAt=nowIso,
    )
    clipService.registerRun("B1", dominatedRun)

    suite = benchService.runAndPersistSuite(
        suiteName="preliminary-cost-vs-accuracy",
        clipIds=["B1"],
        matchMode="verb_or_token",
    )
    assert len(suite.entries) == 3
    paretoSet = set(suite.paretoRunIds)
    assert "B1--cheap" in paretoSet
    assert "B1--agent" in paretoSet
    assert "B1--dominated" not in paretoSet

    # Verify Markdown, CSV, and LaTeX booktabs formatters
    mdText = benchService.formatSuiteAsMarkdown(suite)
    latexText = benchService.formatSuiteAsLatexBooktabs(suite)
    assert "| `B1` |" in mdText
    assert r"\toprule" in latexText and r"\bottomrule" in latexText

    # Verify FastAPI read-only benchmark endpoints
    testApp = createApp(artifactsRootDir=tmp_path / "artifacts")
    testApp.dependency_overrides[getClipService] = lambda: clipService
    testApp.dependency_overrides[getBenchmarkService] = lambda: benchService
    client = TestClient(testApp)

    suitesResp = client.get("/api/benchmarks")
    assert suitesResp.status_code == 200
    assert len(suitesResp.json()) == 1

    liveResp = client.get("/api/benchmarks/live/B1?match_mode=strict_verb_hand")
    assert liveResp.status_code == 200
    assert liveResp.json()["match_mode"] == "strict_verb_hand"

    csvResp = client.get(f"/api/benchmarks/{suite.suiteId}/export/csv")
    assert csvResp.status_code == 200
    assert "clip_id,reference_run,candidate_run" in csvResp.text
