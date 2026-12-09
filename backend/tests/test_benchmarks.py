"""Verification suite for Perceptron EgoHome's official Permissible Subsegment Jaccard (PSJ) metric."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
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
from app.schema.benchmarks import LabelMatchMode
from app.service.benchmark import BenchmarkEvaluationService
from app.service.clips import ClipManagementService


def _span(
    segId: str,
    startSec: float,
    endSec: float,
    label: str,
    *,
    level: str = "action",
    verb: str | None = None,
    hands: str = "both",
    parentId: str | None = "E1.s01",
    objectIds: list[str] | None = None,
) -> SegmentSpan:
    """Create a valid minimal SegmentSpan for EgoHome PSJ unit tests."""
    return SegmentSpan(
        segmentId=segId,
        level=level,  # type: ignore[arg-type]
        parentId=parentId if level == "action" else None,
        startSeconds=startSec,
        endSeconds=endSec,
        label=label,
        verb=verb,
        hands=hands,  # type: ignore[arg-type]
        objectIds=objectIds if objectIds is not None else [],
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


@pytest.mark.parametrize("matchMode", ["verb_or_token", "llm_judge"])
@pytest.mark.parametrize("explicitCandidateVerbs", [True, False])
def testEgoHomeTable2SweepingTheStairsAllFourCases(
    matchMode: LabelMatchMode,
    explicitCandidateVerbs: bool,
) -> None:
    """Verify Perceptron EgoHome Table 2 ('sweeping the stairs') Cases A, B, C, and D."""
    gold = [
        _span(
            "E1.g01",
            0.0,
            5.0,
            "sweeping the stairs",
            verb="sweep",
            objectIds=["E1.stairs", "E1.broom"],
        )
    ]

    # Case A: Exact 0-5s match ("sweeping the stairs") -> PSJ == 100.0
    caseA = [
        _span(
            "E1.a01",
            0.0,
            5.0,
            "sweeping the stairs",
            verb="sweep" if explicitCandidateVerbs else None,
            objectIds=["E1.stairs", "E1.broom"] if explicitCandidateVerbs else [],
        )
    ]
    metricsA = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=5.0,
        referenceSpans=gold,
        candidateSpans=caseA,
        matchMode=matchMode,
    )
    assert metricsA.permissibleSubsegmentJaccard == pytest.approx(100.0)
    assert metricsA.f1At75 == pytest.approx(100.0)

    # Case B: Valid finer sub-step decomposition:
    # 0-2s "sweeping the top stair", 2-5s "sweeping the bottom stair"
    # -> PSJ == 100.0 while 1-to-1 f1At75 == 0.0!
    caseB = [
        _span(
            "E1.b01",
            0.0,
            2.0,
            "sweeping the top stair",
            verb="sweep" if explicitCandidateVerbs else None,
            objectIds=["E1.stairs"] if explicitCandidateVerbs else [],
        ),
        _span(
            "E1.b02",
            2.0,
            5.0,
            "sweeping the bottom stair",
            verb="sweep" if explicitCandidateVerbs else None,
            objectIds=["E1.stairs"] if explicitCandidateVerbs else [],
        ),
    ]
    metricsB = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=5.0,
        referenceSpans=gold,
        candidateSpans=caseB,
        matchMode=matchMode,
    )
    assert metricsB.permissibleSubsegmentJaccard == pytest.approx(100.0)
    assert metricsB.f1At75 == pytest.approx(0.0)

    # Case C: Partial match + distinct follow-up phase:
    # 0-3s "sweeping the stairs", 3-5s "putting the broom away"
    # -> PSJ == 60.0 ((3 + 3) / (5 + 5)) even when E1.broom is shared!
    caseC = [
        _span(
            "E1.c01",
            0.0,
            3.0,
            "sweeping the stairs",
            verb="sweep" if explicitCandidateVerbs else None,
            objectIds=["E1.stairs", "E1.broom"],
        ),
        _span(
            "E1.c02",
            3.0,
            5.0,
            "putting the broom away",
            verb="put" if explicitCandidateVerbs else None,
            objectIds=["E1.broom"],
        ),
    ]
    metricsC = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=5.0,
        referenceSpans=gold,
        candidateSpans=caseC,
        matchMode=matchMode,
    )
    assert metricsC.permissibleSubsegmentJaccard == pytest.approx(60.0)

    # Case D: Wrong action involving the same tool:
    # 0-5s "carrying the broom" -> PSJ == 0.0
    caseD = [
        _span(
            "E1.d01",
            0.0,
            5.0,
            "carrying the broom",
            verb="carry" if explicitCandidateVerbs else None,
            objectIds=["E1.broom"],
        )
    ]
    metricsD = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=5.0,
        referenceSpans=gold,
        candidateSpans=caseD,
        matchMode=matchMode,
    )
    assert metricsD.permissibleSubsegmentJaccard == pytest.approx(0.0)


def testSymmetricCoarserDecompositionOverlapClampingAndEmptyEdgeCases() -> None:
    """Verify PSJ symmetry for coarser predictions, bimanual overlap clamping, and empty sets."""
    # Empty set handling
    assert BenchmarkEvaluationService.computePermissibleSubsegmentJaccard([], []) == 100.0
    singleGold = [_span("E1.g01", 0.0, 5.0, "sweeping the stairs", verb="sweep")]
    assert BenchmarkEvaluationService.computePermissibleSubsegmentJaccard(singleGold, []) == 0.0
    assert BenchmarkEvaluationService.computePermissibleSubsegmentJaccard([], singleGold) == 0.0

    # Non-overlapping identical labels -> 0.0
    disjointPred = [_span("E1.p01", 6.0, 10.0, "sweeping the stairs", verb="sweep")]
    assert (
        BenchmarkEvaluationService.computePermissibleSubsegmentJaccard(singleGold, disjointPred)
        == 0.0
    )

    # Coarser candidate vs finer reference spans -> symmetric PSJ == 100.0, f1At75 == 0.0
    fineGold = [
        _span("E1.g01", 0.0, 2.0, "sweeping the top stair", verb="sweep"),
        _span("E1.g02", 2.0, 5.0, "sweeping the bottom stair", verb="sweep"),
    ]
    coarsePred = [_span("E1.p01", 0.0, 5.0, "sweeping the stairs", verb="sweep")]
    coarseMetrics = BenchmarkEvaluationService.computeLevelMetrics(
        durationSeconds=5.0,
        referenceSpans=fineGold,
        candidateSpans=coarsePred,
        matchMode="verb_or_token",
    )
    assert coarseMetrics.permissibleSubsegmentJaccard == pytest.approx(100.0)
    assert coarseMetrics.f1At75 == pytest.approx(0.0)

    # Concurrent overlapping bimanual candidate spans must clamp cov_g(g_i) <= dur(g_i)
    concurrentPreds = [
        _span("E1.pL", 0.0, 5.0, "sweeping the stairs", verb="sweep", hands="left"),
        _span("E1.pR", 0.0, 5.0, "sweeping the stairs", verb="sweep", hands="right"),
    ]
    clampedPsj = BenchmarkEvaluationService.computePermissibleSubsegmentJaccard(
        singleGold,
        concurrentPreds,
        matchMode="verb_or_token",
    )
    # cov_g = min(5, 10) = 5; cov_p = 5 + 5 = 10; totalDur = 5 + 10 = 15 -> 100.0%
    assert clampedPsj == pytest.approx(100.0)


def testPsjSerializationCsvExportAndLiveBenchmarkApi(tmp_path: Path) -> None:
    """Verify permissible_subsegment_jaccard alias serialization, CSV column, and REST endpoint."""
    dbUrl = f"sqlite:///{(tmp_path / 'psj_bench.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    clipRepo = ClipRepository(session)
    benchRepo = BenchmarkRepository(session)
    clipService = ClipManagementService(clipRepo)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

    clipRepo.upsertClip(
        ClipRecord(
            clipId="EGO_STAIRS",
            title="EgoHome Table 2 Sweeping Stairs",
            sourceUri="https://example.com/stairs.mp4",
            sha256="f" * 64,
            durationSeconds=5.0,
            width=640,
            height=360,
            fpsFraction="30/1",
            decodedFrameCount=150,
        )
    )
    nowIso = datetime.now(timezone.utc).isoformat()
    objs = [
        ClipObjectItem(objectId="EGO_STAIRS.stairs", description="Household staircase"),
        ClipObjectItem(objectId="EGO_STAIRS.broom", description="Household broom"),
    ]
    subs = [
        _span(
            "EGO_STAIRS.s01",
            0.0,
            5.0,
            "sweeping the stairs",
            level="subtask",
            objectIds=["EGO_STAIRS.stairs", "EGO_STAIRS.broom"],
        )
    ]

    clipService.registerRun(
        "EGO_STAIRS",
        AnnotationRunPayload(
            runId="EGO_STAIRS--gt",
            clipId="EGO_STAIRS",
            runName="gt-gold",
            isGroundTruth=True,
            title="Gold",
            objects=objs,
            subtasks=subs,
            actions=[
                _span(
                    "EGO_STAIRS.g01",
                    0.0,
                    5.0,
                    "sweeping the stairs",
                    verb="sweep",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.stairs", "EGO_STAIRS.broom"],
                )
            ],
            telemetry=RunCostTelemetry(paradigm="manual", modelName="human-expert"),
            createdAt=nowIso,
        ),
    )

    candidateRuns = [
        (
            "case-b-substeps",
            [
                _span(
                    "EGO_STAIRS.b01",
                    0.0,
                    2.0,
                    "sweeping the top stair",
                    verb="sweep",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.stairs"],
                ),
                _span(
                    "EGO_STAIRS.b02",
                    2.0,
                    5.0,
                    "sweeping the bottom stair",
                    verb="sweep",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.stairs"],
                ),
            ],
            100.0,
        ),
        (
            "case-c-partial",
            [
                _span(
                    "EGO_STAIRS.c01",
                    0.0,
                    3.0,
                    "sweeping the stairs",
                    verb="sweep",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.stairs", "EGO_STAIRS.broom"],
                ),
                _span(
                    "EGO_STAIRS.c02",
                    3.0,
                    5.0,
                    "putting the broom away",
                    verb="put",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.broom"],
                ),
            ],
            60.0,
        ),
        (
            "case-d-wrong-verb",
            [
                _span(
                    "EGO_STAIRS.d01",
                    0.0,
                    5.0,
                    "carrying the broom",
                    verb="carry",
                    parentId="EGO_STAIRS.s01",
                    objectIds=["EGO_STAIRS.broom"],
                )
            ],
            0.0,
        ),
    ]
    for runName, actions, _ in candidateRuns:
        clipService.registerRun(
            "EGO_STAIRS",
            AnnotationRunPayload(
                runId=f"EGO_STAIRS--{runName}",
                clipId="EGO_STAIRS",
                runName=runName,
                title=runName,
                objects=objs,
                subtasks=subs,
                actions=actions,
                telemetry=RunCostTelemetry(
                    paradigm="agent-multi-pass",
                    modelName="gemini-4-carbon",
                    costPerMinuteUsd=0.01,
                ),
                createdAt=nowIso,
            ),
        )

    suite = benchService.runAndPersistSuite(
        suiteName="egohome-psj-verification",
        clipIds=["EGO_STAIRS"],
        matchMode="verb_or_token",
    )
    csvText = benchService.formatSuiteAsCsv(suite)
    rowsByName = {
        row["candidate_run"]: row
        for row in csv.DictReader(io.StringIO(csvText))
    }
    assert float(rowsByName["case-b-substeps"]["permissible_subsegment_jaccard"]) == pytest.approx(
        100.0
    )
    assert float(rowsByName["case-c-partial"]["permissible_subsegment_jaccard"]) == pytest.approx(
        60.0
    )
    assert float(rowsByName["case-d-wrong-verb"]["permissible_subsegment_jaccard"]) == pytest.approx(
        0.0
    )

    testApp = createApp(artifactsRootDir=tmp_path / "artifacts")
    testApp.dependency_overrides[getClipService] = lambda: clipService
    testApp.dependency_overrides[getBenchmarkService] = lambda: benchService
    client = TestClient(testApp)

    liveResp = client.get("/api/benchmarks/live/EGO_STAIRS?match_mode=llm_judge")
    assert liveResp.status_code == 200
    entriesByName = {e["candidate_run_name"]: e for e in liveResp.json()["entries"]}
    assert entriesByName["case-b-substeps"]["action_metrics"][
        "permissible_subsegment_jaccard"
    ] == pytest.approx(100.0)
    assert entriesByName["case-c-partial"]["action_metrics"][
        "permissible_subsegment_jaccard"
    ] == pytest.approx(60.0)
    assert entriesByName["case-d-wrong-verb"]["action_metrics"][
        "permissible_subsegment_jaccard"
    ] == pytest.approx(0.0)
    session.close()


def testNineLarkVenuesAndS1SceneCategoryRules() -> None:
    """Verify SCENE_CATEGORY_RULES classifies all 9 Lark venues while preserving S1 categories."""
    venueSamples = [
        (
            "Prune yellowing Areca palm frond with pruning shears in greenhouse nursery",
            ["S6.potted_palm", "S6.pruning_shears"],
            "Gardening & Seedling Care",
        ),
        (
            "Pipette colored reagent into test tube rack and titrate under burette",
            ["S19.test_tube_rack", "S19.plastic_dropper_pipette"],
            "Lab & Electronics Debugging",
        ),
        (
            "Tighten concealed hinge screw on wooden panel and assemble drawer frame",
            ["S14.wooden_panel", "S14.concealed_hinge"],
            "Furniture Repair & Assembly",
        ),
        (
            "Stir noodle boiler wells with cooking chopsticks and scrape prep counter",
            ["S21.noodle_boiler", "S21.prep_counter"],
            "Home Kitchen & Cooking",
        ),
        (
            "Take down garments from overhead rack with clothes pole and pack laundry basket",
            ["S7.clothes_pole", "S7.laundry_basket"],
            "Home Tidying & Laundry",
        ),
        (
            "Pipe whipped cream frosting on sponge cake on turntable",
            ["S4.sponge_cake", "S4.piping_bag"],
            "Baking & Cake Making",
        ),
        (
            "Unscrew e-bike footwell fairing and probe PCB with digital multimeter",
            ["S5.ebike_frame", "S17.digital_multimeter"],
            "Appliance, Digital & E-Bike Repair",
        ),
        (
            "Slice floral foam with foam knife and insert pink carnations into flower pot",
            ["S11.floral_foam", "S11.flower_pot"],
            "Floristry & Potted Plants",
        ),
        (
            "Cut green PPR pipe with pipe cutter and heat-fuse elbow on fusion welder",
            ["S2.ppr_pipe", "S2.fusion_welder"],
            "Renovation Plumbing & Electrical",
        ),
        # Existing S1 household scene coverage
        (
            "Stir-fry greens in wok at stove",
            ["S1.wok", "S1.spatula"],
            "Kitchen Stove Stir-Fry",
        ),
        (
            "Chop scallions with cleaver on cutting board at sink",
            ["S1.cutting_board", "S1.cleaver"],
            "Tabletop Prep & Sink",
        ),
        (
            "Clip damp socks onto hanger on balcony drying rack",
            ["S1.drying_rack", "S1.socks"],
            "Balcony Drying Rack",
        ),
        # CyberCap T1-T22 venue coverage
        (
            "Restock snack pack onto retail shelf and check price tag expiry",
            ["T1.snack_pack", "T1.display_shelf"],
            "Snack Shop & Retail Shelving",
        ),
        (
            "Perform two-wheeler vehicle inspection on brake lever and tire valve",
            ["T3.brake_lever", "T3.front_wheel"],
            "Two-wheeler Maintenance & Inspection",
        ),
        (
            "Clear clutter near community space bulletin board and trim shrub in landscaping",
            ["T5.bulletin_board", "T6.shrub"],
            "Community Space & Facility Care",
        ),
    ]
    for idx, (label, objs, expectedCategory) in enumerate(venueSamples, start=1):
        sub = _span(
            f"V.{idx:02d}",
            0.0,
            10.0,
            label,
            level="subtask",
            objectIds=objs,
        )
        assert BenchmarkEvaluationService._classifyEnvironmentCategory(sub) == expectedCategory

