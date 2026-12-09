"""Phase 7 verification suite for 2026-11-14 weekly-report alignment:
1. 9-stage visuo-tactile workflow (hash check, contact sheet, 2x11 tactile, local review, 10fps high-freq refinement).
2. 5 weekly-report metrics (LLM-judge Semantic F1, duration-stratified F1, MoF/boundary F1@0.5s, density/bimanual attribution, $/hr & tactile gain).
3. In-the-wild cross-scene generalization service and FastAPI endpoint.
"""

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
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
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
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import (
    WORKFLOW_STAGES_9PASS,
    AnnotationJobConfig,
    AnnotationOrchestratorService,
)
from app.service.providers import HeuristicDryRunProvider
from app.service.tactile import TactileSignalService
from app.service.validator import ClipValidatorService

SAMPLE_VIDEO_PATH = Path(
    r"C:\Users\jacky\OneDrive\文件\DSC4116 Data Science Capstone\Video\S01_tabletop_manipulation_1239s.mp4"
)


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
    stateBefore: str | None = None,
    stateAfter: str | None = None,
) -> SegmentSpan:
    """Create a valid minimal SegmentSpan for Phase 7 verification."""
    return SegmentSpan(
        segmentId=segId,
        level=level,  # type: ignore[arg-type]
        parentId=parentId,
        startSeconds=startSec,
        endSeconds=endSec,
        label=label,
        verb=verb,
        hands=hands,  # type: ignore[arg-type]
        objectIds=objectIds or ["W1.wok"],
        stateBefore=stateBefore,
        stateAfter=stateAfter,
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


def testNineStageVisuoTactileWorkflowOnSampleVideo(tmp_path: Path) -> None:
    """Verify all 9 stages from Figure 3 execute on real MP4 frames with localized 10fps refinement."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase7_9stage.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    artifactsDir = tmp_path / "data"
    clipRepo = ClipRepository(session)
    tacRepo = TactileRepository(session)
    clipService = ClipManagementService(clipRepo)
    tacService = TactileSignalService(clipRepo, tacRepo)
    ingestionService = VideoIngestionService(artifactsRootDir=artifactsDir)

    ingested = ingestionService.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="S1_9STAGE",
        title="Sample Video 1 (24s 9-stage slice)",
        resolutionTier="640x360",
        buildContactSheets=True,
        maxDurationSeconds=24.0,
    )
    clipRepo.upsertClip(ingested)

    # Stage 1 Hash Verification positive and negative checks
    assert ingestionService.verifyVideoHash(SAMPLE_VIDEO_PATH, ingested.sha256) is True
    assert ingestionService.verifyVideoHash(SAMPLE_VIDEO_PATH, "0" * 64) is False
    assert ingested.sampling.baseFramesExtracted > 0

    # Stage 4: Attach 2x11 tactile stream
    tacService.synthesizeRealisticGloveStream(
        clipId="S1_9STAGE",
        sampleRateHz=10.0,
        randomSeed=42,
    )

    orchestrator = AnnotationOrchestratorService(
        clipService=clipService,
        ingestionService=ingestionService,
        provider=HeuristicDryRunProvider(modelName="gemini-2.5-flash"),
        artifactsRootDir=artifactsDir,
        tactileService=tacService,
    )
    completedRun = orchestrator.executeAnnotationJob(
        AnnotationJobConfig(
            clipId="S1_9STAGE",
            runName="agent-9stage-filtered",
            paradigm="agent-multi-pass",
            resolutionTier="640x360",
            useContactSheets=True,
            tactileMode="filtered",
            enableHighFreqRefinement=True,
            verifyHash=True,
        )
    )

    assert ClipValidatorService.validateRunAgainstClip(completedRun, ingested.durationSeconds) == []
    assert completedRun.telemetry.hashVerified is True
    assert completedRun.telemetry.workflowStages == list(WORKFLOW_STAGES_9PASS)
    assert completedRun.telemetry.localReviewWindowsCount > 0
    assert completedRun.telemetry.highFreqFramesSampled > 0
    assert completedRun.telemetry.costPerHourUsd == pytest.approx(
        completedRun.telemetry.costPerMinuteUsd * 60.0,
        abs=1e-3,
    )

    highFreqDir = artifactsDir / "assets" / "frames" / "S1_9STAGE" / "highfreq_640x360"
    assert highFreqDir.is_dir()
    assert len(list(highFreqDir.glob("*.jpg"))) > 0
    assert any(
        act.startBoundary.basis == "high_freq_visuo_tactile_refinement"
        or act.endBoundary.basis == "high_freq_visuo_tactile_refinement"
        for act in completedRun.actions
    )
    session.close()


def testFiveWeeklyReportMetricsAndTactileGain(tmp_path: Path) -> None:
    """Verify Semantic F1 (LLM Judge), duration strata (<2s / 2-20s / >20s), sharpness, density, and tactile gain."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase7_metrics.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    clipRepo = ClipRepository(session)
    benchRepo = BenchmarkRepository(session)
    clipService = ClipManagementService(clipRepo)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

    clipRepo.upsertClip(
        ClipRecord(
            clipId="M_STRATA",
            title="Variable duration bimanual clip",
            sourceUri="https://example.com/strata.mp4",
            sha256="d" * 64,
            durationSeconds=35.0,
            width=640,
            height=360,
            fpsFraction="30/1",
            decodedFrameCount=1050,
        )
    )
    nowIso = datetime.now(timezone.utc).isoformat()
    objs = [
        ClipObjectItem(objectId="M_STRATA.wok", description="Cast-iron wok"),
        ClipObjectItem(objectId="M_STRATA.spatula", description="Metal spatula"),
    ]
    gtSubs = [
        _makeSpan("M_STRATA.s01", "subtask", 0.0, 35.0, "Stir-fry and plate dish", objectIds=["M_STRATA.wok"]),
    ]
    gtActs = [
        # Brief (< 2.0s)
        _makeSpan(
            "M_STRATA.a01",
            "action",
            1.0,
            2.4,
            "Grasp metal spatula",
            verb="grasp",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.spatula"],
        ),
        # Medium (2-20s)
        _makeSpan(
            "M_STRATA.a02",
            "action",
            3.0,
            11.0,
            "Season greens in wok",
            verb="pour",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok"],
            stateBefore="Raw greens",
            stateAfter="Seasoned greens",
        ),
        # Sustained (> 20s) with concurrent left hand support
        _makeSpan(
            "M_STRATA.a03",
            "action",
            12.0,
            34.0,
            "Stir-fry greens continuously with spatula",
            verb="stir",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok", "M_STRATA.spatula"],
        ),
        _makeSpan(
            "M_STRATA.a04",
            "action",
            12.0,
            34.0,
            "Hold wok handle steady",
            verb="hold",
            hands="left",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok"],
        ),
    ]
    clipService.registerRun(
        "M_STRATA",
        AnnotationRunPayload(
            runId="M_STRATA--gt",
            clipId="M_STRATA",
            runName="manual-gt",
            isGroundTruth=True,
            title="GT",
            objects=objs,
            subtasks=gtSubs,
            actions=gtActs,
            telemetry=RunCostTelemetry(paradigm="manual", modelName="human-expert"),
            createdAt=nowIso,
        ),
    )

    # Vision-only candidate misses brief <2s regrip and has coarse +/-1.2s boundaries
    visionOnlyActs = [
        _makeSpan(
            "M_STRATA.a01",
            "action",
            3.8,
            10.0,
            "Pour oil into wok",
            verb="pour",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok"],
            stateBefore="Raw greens",
            stateAfter="Seasoned greens",
        ),
        _makeSpan(
            "M_STRATA.a02",
            "action",
            13.2,
            32.8,
            "Mix vegetables in pan",
            verb="mix",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok", "M_STRATA.spatula"],
        ),
    ]
    clipService.registerRun(
        "M_STRATA",
        AnnotationRunPayload(
            runId="M_STRATA--vision",
            clipId="M_STRATA",
            runName="agent-vision-only",
            title="Vision Only",
            objects=objs,
            subtasks=gtSubs,
            actions=visionOnlyActs,
            telemetry=RunCostTelemetry(
                paradigm="agent-multi-pass",
                modelName="gemini-2.5-flash",
                tactileMode="none",
                costPerMinuteUsd=0.0011,
            ),
            createdAt=nowIso,
        ),
    )

    # Filtered visuo-tactile candidate recovers brief <2s grasp, tight boundaries, and left-hand hold
    tacFilteredActs = [
        _makeSpan(
            "M_STRATA.a01",
            "action",
            1.05,
            2.35,
            "Pick up metal spatula",
            verb="grab",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.spatula"],
        ),
        _makeSpan(
            "M_STRATA.a02",
            "action",
            3.05,
            10.95,
            "Season greens in wok",
            verb="pour",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok"],
            stateBefore="Raw greens",
            stateAfter="Seasoned greens",
        ),
        _makeSpan(
            "M_STRATA.a03",
            "action",
            12.10,
            33.90,
            "Toss greens continuously with spatula",
            verb="toss",
            hands="right",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok", "M_STRATA.spatula"],
        ),
        _makeSpan(
            "M_STRATA.a04",
            "action",
            12.10,
            33.90,
            "Stabilize wok handle",
            verb="hold",
            hands="left",
            parentId="M_STRATA.s01",
            objectIds=["M_STRATA.wok"],
        ),
    ]
    clipService.registerRun(
        "M_STRATA",
        AnnotationRunPayload(
            runId="M_STRATA--tac-filtered",
            clipId="M_STRATA",
            runName="agent-tac-filtered",
            title="Visuo-Tactile Filtered",
            objects=objs,
            subtasks=gtSubs,
            actions=tacFilteredActs,
            telemetry=RunCostTelemetry(
                paradigm="agent-multi-pass",
                modelName="gemini-2.5-flash",
                tactileMode="filtered",
                costPerMinuteUsd=0.0013,
            ),
            createdAt=nowIso,
        ),
    )

    suite = benchService.runAndPersistSuite(
        suiteName="phase7-weekly-metrics",
        clipIds=["M_STRATA"],
        matchMode="llm_judge",
    )
    byName = {e.candidateRunName: e for e in suite.entries}
    tacEntry = byName["agent-tac-filtered"]
    visEntry = byName["agent-vision-only"]

    assert tacEntry.actionMetrics.semanticF1 == pytest.approx(100.0)
    assert tacEntry.actionMetrics.briefActionF1 == pytest.approx(100.0)
    assert tacEntry.actionMetrics.mediumActionF1 == pytest.approx(100.0)
    assert tacEntry.actionMetrics.sustainedActionF1 == pytest.approx(100.0)
    assert tacEntry.actionMetrics.boundaryF1At500ms == pytest.approx(100.0)
    assert tacEntry.actionMetrics.bimanualAttributionF1 > visEntry.actionMetrics.bimanualAttributionF1
    assert tacEntry.actionMetrics.gtSegmentsPerMin == pytest.approx(round(4 / (35.0 / 60.0), 2))
    assert tacEntry.tactileGainF1 > 0.0
    assert tacEntry.tactileBoundaryGainSeconds > 0.0
    assert tacEntry.telemetry.costPerHourUsd == pytest.approx(0.0013 * 60.0, abs=1e-4)

    csvOut = benchService.formatSuiteAsCsv(suite)
    mdOut = benchService.formatSuiteAsMarkdown(suite)
    texOut = benchService.formatSuiteAsLatexBooktabs(suite)
    assert "cost_per_hour_usd" in csvOut and "tactile_gain_f1" in csvOut
    assert "$/hr" in mdOut and "Sem F1" in mdOut
    assert "$/hr" in texOut and "SemF1" in texOut
    session.close()


def testInTheWildSceneGeneralizationServiceAndEndpoint(tmp_path: Path) -> None:
    """Verify multi-scene cross-environment validation and /api/benchmarks/scene-generalization/{clipId}."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase7_scenes.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    clipRepo = ClipRepository(session)
    benchRepo = BenchmarkRepository(session)
    clipService = ClipManagementService(clipRepo)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

    clipRepo.upsertClip(
        ClipRecord(
            clipId="WILD1",
            title="Multi-station household manipulation",
            sourceUri="https://example.com/wild1.mp4",
            sha256="e" * 64,
            durationSeconds=30.0,
            width=640,
            height=360,
            fpsFraction="30/1",
            decodedFrameCount=900,
        )
    )
    nowIso = datetime.now(timezone.utc).isoformat()
    objs = [
        ClipObjectItem(objectId="WILD1.wok", description="Cooking wok"),
        ClipObjectItem(objectId="WILD1.cleaver", description="Kitchen cleaver"),
        ClipObjectItem(objectId="WILD1.rack", description="Balcony drying rack"),
    ]
    subs = [
        _makeSpan("WILD1.s01", "subtask", 0.0, 10.0, "Stir-fry greens in wok at stove", objectIds=["WILD1.wok"]),
        _makeSpan("WILD1.s02", "subtask", 10.0, 20.0, "Chop garlic on cutting board at sink", objectIds=["WILD1.cleaver"]),
        _makeSpan("WILD1.s03", "subtask", 20.0, 30.0, "Hang laundry on balcony drying rack", objectIds=["WILD1.rack"]),
    ]
    gtActs = [
        _makeSpan("WILD1.a01", "action", 1.0, 9.0, "Stir greens in wok", verb="stir", hands="right", parentId="WILD1.s01", objectIds=["WILD1.wok"]),
        _makeSpan("WILD1.a02", "action", 11.0, 19.0, "Chop garlic on board", verb="cut", hands="right", parentId="WILD1.s02", objectIds=["WILD1.cleaver"]),
        _makeSpan("WILD1.a03", "action", 21.0, 29.0, "Lift hanger onto balcony rack", verb="lift", hands="both", parentId="WILD1.s03", objectIds=["WILD1.rack"]),
    ]
    clipService.registerRun(
        "WILD1",
        AnnotationRunPayload(
            runId="WILD1--gt",
            clipId="WILD1",
            runName="gt",
            isGroundTruth=True,
            title="GT",
            objects=objs,
            subtasks=subs,
            actions=gtActs,
            telemetry=RunCostTelemetry(paradigm="manual", modelName="human-expert"),
            createdAt=nowIso,
        ),
    )

    clipService.registerRun(
        "WILD1",
        AnnotationRunPayload(
            runId="WILD1--vision",
            clipId="WILD1",
            runName="agent-vision",
            title="Vision",
            objects=objs,
            subtasks=subs,
            actions=[
                _makeSpan("WILD1.a01", "action", 1.0, 9.0, "Stir greens in wok", verb="stir", hands="right", parentId="WILD1.s01", objectIds=["WILD1.wok"]),
                _makeSpan("WILD1.a02", "action", 15.0, 19.0, "Chop garlic", verb="cut", hands="right", parentId="WILD1.s02", objectIds=["WILD1.cleaver"]),
            ],
            telemetry=RunCostTelemetry(paradigm="agent-multi-pass", modelName="gemini-2.5-flash", tactileMode="none"),
            createdAt=nowIso,
        ),
    )
    clipService.registerRun(
        "WILD1",
        AnnotationRunPayload(
            runId="WILD1--filtered",
            clipId="WILD1",
            runName="agent-tac-filtered",
            title="Filtered",
            objects=objs,
            subtasks=subs,
            actions=gtActs,
            telemetry=RunCostTelemetry(paradigm="agent-multi-pass", modelName="gemini-2.5-flash", tactileMode="filtered"),
            createdAt=nowIso,
        ),
    )

    report = benchService.evaluateSceneGeneralization("WILD1", matchMode="llm_judge")
    assert report.scenesEvaluated == 3
    categories = [sl.environmentCategory for sl in report.runSummaries[0].sceneSlices]
    assert categories == [
        "Kitchen Stove Stir-Fry",
        "Tabletop Prep & Sink",
        "Balcony Drying Rack",
    ]
    topSummary = report.runSummaries[0]
    assert topSummary.candidateRunName == "agent-tac-filtered"
    assert topSummary.generalizationConsistencyScore == pytest.approx(100.0)
    mdScene = benchService.formatSceneGeneralizationAsMarkdown(report)
    assert "In-the-Wild Scene Generalization Report" in mdScene

    testApp = createApp(artifactsRootDir=tmp_path / "artifacts")
    testApp.dependency_overrides[getClipService] = lambda: clipService
    testApp.dependency_overrides[getBenchmarkService] = lambda: benchService
    client = TestClient(testApp)

    resp = client.get("/api/benchmarks/scene-generalization/WILD1?match_mode=llm_judge")
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenes_evaluated"] == 3
    assert len(body["run_summaries"]) == 2
    session.close()
