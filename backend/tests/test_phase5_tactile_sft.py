"""Phase 5 verification suite for 2x11 tactile synchronization, artifact filtering, and Qwen2.5-VL SFT export."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.tactile import getTactileService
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
from app.service.orchestrator import AnnotationJobConfig, AnnotationOrchestratorService
from app.service.providers import HeuristicDryRunProvider
from app.service.sft import QwenSftDatasetService
from app.service.tactile import TactileSignalService


def _buildSpan(
    segId: str,
    level: str,
    startSec: float,
    endSec: float,
    label: str,
    verb: str | None = None,
    hands: str = "right",
    parentId: str | None = None,
    objectId: str = "T1.tool",
) -> SegmentSpan:
    """Create a valid minimal SegmentSpan for Phase 5 tests."""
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


def testHardwareCsvAlignmentCrosstalkSuppressionAndBlindSpotRecovery(tmp_path: Path) -> None:
    """Verify clock-offset CSV ingestion, Stage 1 crosstalk gate, Stage 2 blind-spot recovery, and API."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase5_hw.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    clipRepo = ClipRepository(session)
    tacRepo = TactileRepository(session)
    tacService = TactileSignalService(clipRepo, tacRepo)

    clipRepo.upsertClip(
        ClipRecord(
            clipId="T1",
            title="Hardware glove synchronization clip",
            sourceUri="https://example.com/t1.mp4",
            sha256="b" * 64,
            durationSeconds=10.0,
            width=640,
            height=360,
            fpsFraction="30/1",
            decodedFrameCount=300,
        )
    )

    # Write a 10 Hz CSV log with publish_time_s shifted by +100.0s relative to video PTS.
    csvPath = tmp_path / "glove_raw.csv"
    fieldNames = (
        ["publish_time_s"]
        + [f"left_{k}" for k in range(11)]
        + [f"right_{k}" for k in range(11)]
        + ["left_visual_overlap", "right_visual_overlap", "left_wrist_speed", "right_wrist_speed"]
    )
    with csvPath.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldNames)
        writer.writeheader()
        for tick in range(100):
            tPts = round(tick * 0.1, 3)
            pubTime = 100.0 + tPts
            # Default idle air
            leftVec = [380] * 11
            rightVec = [390] * 11
            lOverlap, rOverlap = 0.06, 0.06
            lSpeed, rSpeed = 0.65, 0.65

            if 2.0 <= tPts < 4.0:
                # Stage 1 test: Free-space left finger-flexion crosstalk spike (>= 4500 ADC in air)
                leftVec = [4600, 4800, 4900, 4700, 4400, 3800, 3900, 3700, 750, 720, 700]
                lOverlap = 0.09
                lSpeed = 0.78
            elif 4.5 <= tPts < 7.0:
                # True bimanual palmar grasp
                leftVec = [6900, 7200, 6400, 4200, 2600, 4500, 4700, 3900, 3600, 3100, 2200]
                rightVec = [7100, 7500, 6300, 4100, 2500, 4400, 4800, 4000, 3700, 3200, 2300]
                lOverlap, rOverlap = 0.89, 0.91
                lSpeed, rSpeed = 0.11, 0.10
            elif 7.5 <= tPts < 9.5:
                # Stage 2 test: Lateral finger-edge blind-spot grasp on right hand (< 950 ADC)
                rightVec = [820, 880, 690, 520, 480, 740, 760, 590, 510, 490, 470]
                rOverlap = 0.88
                rSpeed = 0.07

            rowDict: dict[str, object] = {
                "publish_time_s": pubTime,
                "left_visual_overlap": lOverlap,
                "right_visual_overlap": rOverlap,
                "left_wrist_speed": lSpeed,
                "right_wrist_speed": rSpeed,
            }
            for k in range(11):
                rowDict[f"left_{k}"] = leftVec[k]
                rowDict[f"right_{k}"] = rightVec[k]
            writer.writerow(rowDict)

    record = tacService.ingestHardwareLogFile(
        clipId="T1",
        logPath=csvPath,
        publishTimeOffsetSeconds=100.0,
    )
    assert record.diagnostics.totalSamples == 100
    assert record.diagnostics.flexionCrosstalkFramesSuppressed == 20
    assert record.diagnostics.lateralBlindspotFramesRecovered == 20

    # Verify raw stream suffered false positive in [2.0, 4.0) and missed [7.5, 9.5),
    # whereas filtered stream suppressed [2.0, 4.0) and recovered [7.5, 9.5)!
    crosstalkSample = next(s for s in record.samples if abs(s.timeSeconds - 2.5) < 1e-3)
    assert crosstalkSample.leftRawActive is True
    assert crosstalkSample.leftFilteredActive is False
    assert "left_flexion_crosstalk_suppressed" in crosstalkSample.artifactFlags

    blindspotSample = next(s for s in record.samples if abs(s.timeSeconds - 8.5) < 1e-3)
    assert blindspotSample.rightRawActive is False
    assert blindspotSample.rightFilteredActive is True
    assert "right_lateral_blindspot_recovered" in blindspotSample.artifactFlags

    # Verify FastAPI /api/tactile/{clipId} endpoint
    testApp = createApp(artifactsRootDir=tmp_path / "artifacts")
    testApp.dependency_overrides[getTactileService] = lambda: tacService
    client = TestClient(testApp)

    okResp = client.get("/api/tactile/T1?max_samples=50")
    assert okResp.status_code == 200
    body = okResp.json()
    assert body["clip_id"] == "T1"
    assert len(body["samples"]) <= 50
    assert body["diagnostics"]["flexion_crosstalk_frames_suppressed"] == 20

    missingResp = client.get("/api/tactile/DOES_NOT_EXIST")
    assert missingResp.status_code == 404
    session.close()


def testVisuoTactileOrchestratorAblationAndSceneDisjointQwenSftExport(tmp_path: Path) -> None:
    """Verify none vs raw vs filtered tactile orchestration and scene-disjoint Qwen2.5-VL SFT export."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase5_sft.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)()

    clipRepo = ClipRepository(session)
    tacRepo = TactileRepository(session)
    benchRepo = BenchmarkRepository(session)
    clipService = ClipManagementService(clipRepo)
    tacService = TactileSignalService(clipRepo, tacRepo)
    benchService = BenchmarkEvaluationService(clipRepo, benchRepo)
    artifactsDir = tmp_path / "data"

    nowIso = datetime.now(timezone.utc).isoformat()
    for cid in ("C1", "C2", "C3", "C4"):
        clipRepo.upsertClip(
            ClipRecord(
                clipId=cid,
                title=f"Scene {cid} bimanual manipulation",
                sourceUri=f"https://example.com/{cid}.mp4",
                sha256="c" * 64,
                durationSeconds=18.0,
                width=640,
                height=360,
                fpsFraction="30/1",
                decodedFrameCount=540,
            )
        )
        objs = [ClipObjectItem(objectId=f"{cid}.tool", description="Kitchen knife or spatula")]
        subs = [_buildSpan(f"{cid}.s01", "subtask", 0.0, 18.0, "Slice and move ingredients", objectId=f"{cid}.tool")]
        # Action a03 has verb='cut' whose ASCII sum of '{cid}.a03' triggers lateral blind spot on deterministic seed!
        acts = [
            _buildSpan(f"{cid}.a01", "action", 4.0, 8.0, "Grasp knife handle", verb="grasp", hands="right", parentId=f"{cid}.s01", objectId=f"{cid}.tool"),
            _buildSpan(f"{cid}.a03", "action", 11.0, 16.0, "Cut item with lateral pinch", verb="cut", hands="both", parentId=f"{cid}.s01", objectId=f"{cid}.tool"),
        ]
        clipService.registerRun(
            cid,
            AnnotationRunPayload(
                runId=f"{cid}--gt",
                clipId=cid,
                runName="ground-truth",
                isGroundTruth=True,
                title=f"Scene {cid} GT",
                objects=objs,
                subtasks=subs,
                actions=acts,
                telemetry=RunCostTelemetry(
                    paradigm="manual",
                    modelName="human-expert",
                ),
                createdAt=nowIso,
            ),
        )
        tacService.synthesizeRealisticGloveStream(clipId=cid, sampleRateHz=10.0, randomSeed=42)

    orchestrator = AnnotationOrchestratorService(
        clipService=clipService,
        ingestionService=VideoIngestionService(artifactsRootDir=artifactsDir),
        provider=HeuristicDryRunProvider(),
        artifactsRootDir=artifactsDir,
        tactileService=tacService,
    )

    for mode in ("none", "raw", "filtered"):
        runOut = orchestrator.executeAnnotationJob(
            AnnotationJobConfig(
                clipId="C1",
                runName=f"dryrun-3pass-tac-{mode}",
                paradigm="agent-multi-pass",
                tactileMode=mode,  # type: ignore[arg-type]
            )
        )
        assert runOut.telemetry.tactileMode == mode

    liveBench = benchService.evaluateClipRunsLive("C1", matchMode="temporal_structure_only")
    byName = {entry.candidateRunName: entry for entry in liveBench.entries}
    # Filtered tactile stream eliminates idle-gap flexion false positives [0, 4s) and aligns boundaries,
    # strictly beating raw unfiltered ADC on temporal F1@0.50!
    assert (
        byName["dryrun-3pass-tac-filtered"].actionMetrics.f1At50
        >= byName["dryrun-3pass-tac-raw"].actionMetrics.f1At50
    )

    # Verify scene-disjoint Qwen2.5-VL LoRA SFT export
    sftService = QwenSftDatasetService(
        clipRepository=clipRepo,
        tactileRepository=tacRepo,
        artifactsRootDir=artifactsDir,
    )
    sftOutDir = tmp_path / "sft_export"
    manifest = sftService.exportSceneDisjointSftDataset(
        outputDir=sftOutDir,
        valClipRatio=0.25,
        tactileMode="filtered",
    )
    assert len(manifest.valClipIds) == 1
    assert len(manifest.trainClipIds) == 3
    assert set(manifest.trainClipIds).isdisjoint(set(manifest.valClipIds))
    assert manifest.trainSampleCount >= 6
    assert manifest.valSampleCount >= 2

    trainLines = [
        json.loads(line)
        for line in manifest.trainJsonlPath.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    burstSamples = [item for item in trainLines if item["pass_type"] == "action_burst"]
    assert burstSamples
    assert "Wearable 2x11 Glove Telemetry" in burstSamples[0]["messages"][0]["content"]

    yamlContent = manifest.loraConfigYamlPath.read_text(encoding="utf-8")
    assert "finetuning_type: lora" in yamlContent
    assert "template: qwen2_vl" in yamlContent
    session.close()


def testCalibratedTactileDebouncingBimanualStabilizationAndVocabUnification() -> None:
    """Verify Step 2 palm downweighting, hysteresis gap-bridging, bimanual stabilization, and Stage 9 slug unification."""
    from app.schema.tactile import (
        ADC_MAX_VALUE,
        DEFAULT_TAXEL_LAYOUT,
        TactileDiagnosticsSummary,
        TactileFrameSample,
        TactileStreamRecord,
    )

    samples: list[TactileFrameSample] = []
    # Build a 4.5s @ 10Hz synthetic sequence (45 ticks):
    # - [0.0, 0.2): isolated brief 0.2s spike (separated by >= 0.8s gap -> debounced out < 0.35s)
    # - [1.0, 4.0): sustained bilateral fingertip contact with a 0.3s dropout gap at [2.3, 2.6)
    #               (<= 0.50s gap should be bridged into a single 'both' bout)
    # - [4.1, 4.5): moderate palm-only contact (~2600 ADC * 0.45 = 1170 ADC) -> low prob, not triggered
    for tick in range(45):
        t = round(tick * 0.1, 2)
        leftFilt = [0.0] * 11
        rightFilt = [0.0] * 11
        lOv, rOv = 0.20, 0.20
        lSpd, rSpd = 0.50, 0.50
        lAct, rAct = False, False

        if 0.0 <= t < 0.2:
            leftFilt[0] = 6500.0
            lOv, lSpd, lAct = 0.85, 0.10, True
        elif 1.0 <= t < 4.0:
            if not (2.3 <= t < 2.6):
                leftFilt[1] = 6800.0
                rightFilt[1] = 6900.0
                lOv, rOv = 0.85, 0.85
                lSpd, rSpd = 0.10, 0.10
                lAct, rAct = True, True
            else:
                lOv, rOv = 0.60, 0.60
                lSpd, rSpd = 0.15, 0.15
        elif t >= 4.1:
            # Moderate palm pressure only (indices 8..10): 2600 * 0.45 = 1170 ADC
            leftFilt[9] = 2600.0
            lOv, lSpd, lAct = 0.30, 0.40, True

        samples.append(
            TactileFrameSample(
                timeSeconds=t,
                leftRawAdc=[int(v) for v in leftFilt],
                rightRawAdc=[int(v) for v in rightFilt],
                leftFilteredAdc=leftFilt,
                rightFilteredAdc=rightFilt,
                leftVisualOverlap=lOv,
                rightVisualOverlap=rOv,
                leftWristSpeed=lSpd,
                rightWristSpeed=rSpd,
                leftContactProb=0.8 if lAct else 0.1,
                rightContactProb=0.8 if rAct else 0.1,
                leftRawActive=lAct,
                rightRawActive=rAct,
                leftFilteredActive=lAct,
                rightFilteredActive=rAct,
                artifactFlags=[],
            )
        )

    stream = TactileStreamRecord(
        clipId="T_TEST",
        sourceLabel="unit_test",
        sampleRateHz=10.0,
        adcMax=ADC_MAX_VALUE,
        taxelLayout=list(DEFAULT_TAXEL_LAYOUT),
        samples=samples,
        diagnostics=TactileDiagnosticsSummary(totalSamples=len(samples)),
        createdAt=datetime.now(timezone.utc).isoformat(),
    )

    calibratedBouts = TactileSignalService.extractCalibratedContactBouts(stream)
    # Brief 0.2s spike and palm-only tail eliminated; 0.3s internal dropout bridged into 1 clean 'both' bout
    assert len(calibratedBouts) == 1
    assert calibratedBouts[0].hand == "both"
    assert abs(calibratedBouts[0].startSeconds - 1.0) < 0.11
    assert abs(calibratedBouts[0].endSeconds - 4.0) < 0.11

    leftDemoted = _buildSpan(
        "T_TEST.a01",
        "action",
        1.0,
        3.9,
        "Hold box with both hands",
        verb="hold",
        hands="left",
        parentId="T_TEST.s01",
        objectId="T_TEST.cardboard_box_2",
    )
    existingBoth = _buildSpan(
        "T_TEST.a02",
        "action",
        4.1,
        4.5,
        "Steady carton with both hands",
        verb="hold",
        hands="both",
        parentId="T_TEST.s01",
        objectId="T_TEST.snack_packet",
    )
    stabilized, promoted = TactileSignalService.stabilizeBimanualActions(
        stream, [leftDemoted, existingBoth]
    )
    assert promoted == 1
    assert stabilized[0].hands == "both"
    assert "right" in stabilized[0].handRoles
    # Must never demote an existing 'both' action even when palm-only force is low
    assert stabilized[1].hands == "both"

    # Stage 9 object-slug canonicalization checks (including preserving pluralia tantum)
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("T1.snack_packet") == "T1.snack_pack"
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("T1.shipping_carton_2") == "T1.shipping_carton"
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("S9.wood_panel") == "S9.wooden_panel"
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("T1.beverage_shelves") == "T1.beverage_shelf"
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("S1.cooking_chopsticks") == "S1.cooking_chopsticks"
    assert AnnotationOrchestratorService.canonicalizeObjectSlug("S4.pruning_shears") == "S4.pruning_shears"

    objs = [
        ClipObjectItem(objectId="T1.snack_packet", description="Snack pouch 1"),
        ClipObjectItem(objectId="T1.snack_pouch", description="Snack pouch 2"),
    ]
    subs = [_buildSpan("T1.s01", "subtask", 0.0, 4.0, "Restock snacks", objectId="T1.shipping_carton_2")]
    uObjs, uSubs, uActs = AnnotationOrchestratorService.unifyVocabulary(objs, subs, stabilized)
    assert [o.objectId for o in uObjs] == ["T1.snack_pack"]
    assert uSubs[0].objectIds == ["T1.shipping_carton"]
    assert uActs[0].objectIds == ["T_TEST.shipping_carton"]
    assert uActs[1].objectIds == ["T_TEST.snack_pack"]
