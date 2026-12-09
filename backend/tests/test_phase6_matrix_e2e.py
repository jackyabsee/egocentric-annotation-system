"""Phase 6 end-to-end verification of the unified content-driven Multi-Model Capstone benchmark matrix."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.model.entities import Base
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    EgoAtlasClipSchema,
    RunCostTelemetry,
    SegmentSpan,
)
from app.service.benchmark import BenchmarkEvaluationService
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import AnnotationJobConfig, AnnotationOrchestratorService
from app.service.tactile import TactileSignalService
from app.service.validator import ClipValidatorService
from cli.run_matrix import CAPSTONE_4X4_MATRIX, instantiateMatrixProvider

SAMPLE_VIDEO_PATH = Path(
    r"C:\Users\jacky\OneDrive\文件\DSC4116 Data Science Capstone\Video\S01_tabletop_manipulation_1239s.mp4"
)


def testMultiModelMatrixPricingTactileAndParetoExports(tmp_path: Path) -> None:
    """Execute all 10 model runs of CAPSTONE_4X4_MATRIX on a local MP4 slice and verify invariants."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase6_e2e.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    artifactsDir = tmp_path / "data"
    clipRepo = ClipRepository(session)
    tacRepo = TactileRepository(session)
    benchRepo = BenchmarkRepository(session)

    clipService = ClipManagementService(clipRepo)
    tacService = TactileSignalService(clipRepo, tacRepo)
    ingestionService = VideoIngestionService(artifactsRootDir=artifactsDir)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

    # Ingest a 12-second real MP4 slice with 640x360 dense frames and 5x3 Contact Sheets.
    ingested = ingestionService.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="P6",
        title="Phase 6 Multi-Model E2E Slice",
        resolutionTier="640x360",
        buildContactSheets=True,
        maxDurationSeconds=12.0,
    )
    clipRepo.upsertClip(ingested)
    dur = ingested.durationSeconds

    # Register a manual Ground-Truth reference run (Paradigm 1: Manual).
    nowIso = datetime.now(timezone.utc).isoformat()
    gtObjects = [ClipObjectItem(objectId="P6.tool", description="Kitchen manipulation utensil")]
    gtSubtasks = [
        SegmentSpan(
            segmentId="P6.s01",
            level="subtask",
            parentId=None,
            startSeconds=0.0,
            endSeconds=dur,
            label="Prepare and manipulate item in workspace",
            objectIds=["P6.tool"],
            startBoundary=BoundaryEstimate(estimateSeconds=0.0, rangeSeconds=(0.0, 0.0), basis="clip_edge", clipEdge=True),
            endBoundary=BoundaryEstimate(estimateSeconds=dur, rangeSeconds=(dur, dur), basis="clip_edge", clipEdge=True),
        )
    ]
    gtActions = [
        SegmentSpan(
            segmentId="P6.a01",
            level="action",
            parentId="P6.s01",
            startSeconds=2.5,
            endSeconds=6.0,
            label="Grasp utensil with right hand",
            verb="grasp",
            hands="right",
            objectIds=["P6.tool"],
            startBoundary=BoundaryEstimate(estimateSeconds=2.5, rangeSeconds=(2.4, 2.6), basis="sampled_visual_estimate"),
            endBoundary=BoundaryEstimate(estimateSeconds=6.0, rangeSeconds=(5.9, 6.1), basis="sampled_visual_estimate"),
        ),
        SegmentSpan(
            segmentId="P6.a03",
            level="action",
            parentId="P6.s01",
            startSeconds=7.0,
            endSeconds=min(dur - 0.5, 11.0),
            label="Cut ingredient using lateral pinch",
            verb="cut",
            hands="both",
            objectIds=["P6.tool"],
            startBoundary=BoundaryEstimate(estimateSeconds=7.0, rangeSeconds=(6.9, 7.1), basis="sampled_visual_estimate"),
            endBoundary=BoundaryEstimate(
                estimateSeconds=min(dur - 0.5, 11.0),
                rangeSeconds=(min(dur - 0.6, 10.9), min(dur - 0.4, 11.1)),
                basis="sampled_visual_estimate",
            ),
        ),
    ]
    clipService.registerRun(
        "P6",
        AnnotationRunPayload(
            runId="P6--manual-gt",
            clipId="P6",
            runName="manual-ground-truth",
            isGroundTruth=True,
            title="Manual Ground Truth",
            objects=gtObjects,
            subtasks=gtSubtasks,
            actions=gtActions,
            telemetry=RunCostTelemetry(
                paradigm="manual",
                modelName="human-expert",
                costPerMinuteUsd=0.0,
            ),
            createdAt=nowIso,
        ),
    )

    # Synthesize synchronized 2x11 palmar tactile stream.
    tacService.synthesizeRealisticGloveStream(clipId="P6", sampleRateHz=5.0, randomSeed=42)

    # Execute all 10 model runs of CAPSTONE_4X4_MATRIX.
    for spec in CAPSTONE_4X4_MATRIX:
        provider = instantiateMatrixProvider(providerMode="dry-run", spec=spec, baseUrl=None)
        orchestrator = AnnotationOrchestratorService(
            clipService=clipService,
            ingestionService=ingestionService,
            provider=provider,
            artifactsRootDir=artifactsDir,
            tactileService=tacService,
        )
        completed = orchestrator.executeAnnotationJob(
            AnnotationJobConfig(
                clipId="P6",
                runName=spec.runName,
                paradigm=spec.paradigm,
                resolutionTier=spec.resolutionTier,
                useContactSheets=spec.useContactSheets,
                tactileMode=spec.tactileMode,
                maxDurationSeconds=dur,
            )
        )
        assert ClipValidatorService.validateRunAgainstClip(completed, dur) == []
        exported = clipService.exportRunAsEgoAtlasClip("P6", completed.runId)
        assert ClipValidatorService.validateEgoAtlasClip(EgoAtlasClipSchema.model_validate(exported)) == []

    storedClip = clipService.getClipOrRaise("P6")
    runsByName = {r.runName: r for r in storedClip.runs}
    assert len(runsByName) == 1 + len(CAPSTONE_4X4_MATRIX)

    # Verify Scene Grounding & Bounded Stroke Duration on real video frames
    proRun = runsByName["model-gemini-2.5-pro-agent-tac-filtered"]
    objIdsFlat = [obj.objectId.lower() for obj in proRun.objects]
    assert any("wok" in oid or "spatula" in oid for oid in objIdsFlat)
    assert all((act.endSeconds - act.startSeconds) <= 25.0 for act in proRun.actions)

    # Verify Paradigm Cost Scaling: Qwen2.5-VL Local SFT ($0) < Gemini 2.5 Flash < Gemini 2.5 Pro
    costQwen = runsByName["model-qwen2.5-vl-7b-lora-sft-tac-filtered"].telemetry.costPerMinuteUsd
    costFlash = runsByName["model-gemini-2.5-flash-agent-tac-filtered"].telemetry.costPerMinuteUsd
    costPro = runsByName["model-gemini-2.5-pro-agent-tac-filtered"].telemetry.costPerMinuteUsd
    assert costQwen == 0.0
    assert 0.0 < costFlash < costPro

    # Persist and export full Multi-Model Benchmark Suite
    report = benchService.runAndPersistSuite(
        suiteName="phase6-e2e-multi-model-matrix",
        clipIds=["P6"],
        matchMode="temporal_structure_only",
    )
    assert len(report.entries) == len(CAPSTONE_4X4_MATRIX)
    assert len(report.paretoRunIds) >= 2

    benchByName = {entry.candidateRunName: entry for entry in report.entries}
    assert (
        benchByName["model-gemini-2.5-flash-agent-tac-filtered"].actionMetrics.f1At50
        >= benchByName["model-gemini-2.5-flash-agent-tac-raw"].actionMetrics.f1At50
    )

    csvOut = benchService.formatSuiteAsCsv(report)
    mdOut = benchService.formatSuiteAsMarkdown(report)
    texOut = benchService.formatSuiteAsLatexBooktabs(report)
    assert "model_name" in csvOut
    assert "tactile_mode" in csvOut
    assert "| Model |" in mdOut
    assert "| Tactile |" in mdOut
    assert "| Granularity |" not in mdOut
    assert "Model" in texOut
    assert "Tactile" in texOut
    session.close()
