"""Phase 1 verification suite covering TRS parity, multi-run storage, bimanual overlap, and video ingest."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.clips import getClipService
from app.main import createApp
from app.model.entities import Base
from app.repository.storage import ClipRepository
from app.schema.annotations import (
    BoundaryEstimate,
    ClipObjectItem,
    SegmentEditRequest,
    SegmentSpan,
)
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.validator import ClipValidatorService

TRS_ANNOTATIONS_PATH = Path(
    r"C:\Users\jacky\.gemini\antigravity\brain\4134b4df-ef26-4c2d-8da1-417eb9043737\scratch\trs_demo\data_annotations.json"
)
SAMPLE_VIDEO_PATH = Path(
    r"C:\Users\jacky\OneDrive\文件\DSC4116 Data Science Capstone\Video\S01_tabletop_manipulation_1239s.mp4"
)


@pytest.fixture()
def isolatedService(tmp_path: Path) -> ClipManagementService:
    """Create an isolated SQLite database and ClipManagementService per test."""
    dbUrl = f"sqlite:///{(tmp_path / 'test.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    sessionMaker = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = sessionMaker()
    return ClipManagementService(ClipRepository(session))


def testTrsDatasetImportAndSideBySideMultiRunStorage(
    isolatedService: ClipManagementService,
) -> None:
    """Verify all 6 official ego-atlas-public clips pass 6-rule validation and support multiple runs."""
    importedFirst = isolatedService.importEgoAtlasDataset(
        annotationsJsonPath=TRS_ANNOTATIONS_PATH,
        runName="trs-baseline",
    )
    assert len(importedFirst) == 6

    # Import a second run version side-by-side onto the same 6 clips.
    isolatedService.importEgoAtlasDataset(
        annotationsJsonPath=TRS_ANNOTATIONS_PATH,
        runName="agent-candidate-v1",
    )
    clipM7 = isolatedService.getClipOrRaise("M7")
    assert len(clipM7.runs) == 2
    assert {r.runName for r in clipM7.runs} == {"trs-baseline", "agent-candidate-v1"}

    # Promoting one run to Ground Truth clears any previous Ground Truth flag.
    firstRunId = clipM7.runs[0].runId
    secondRunId = clipM7.runs[1].runId
    isolatedService.promoteGroundTruth("M7", firstRunId)
    isolatedService.promoteGroundTruth("M7", secondRunId)
    refreshedM7 = isolatedService.getClipOrRaise("M7")
    gtRuns = [r for r in refreshedM7.runs if r.isGroundTruth]
    assert len(gtRuns) == 1
    assert gtRuns[0].runId == secondRunId


def testValidatorCatchesInvariantViolations(
    isolatedService: ClipManagementService,
) -> None:
    """Verify the 6-rule validator rejects gaps, unknown object IDs, and escaped actions."""
    isolatedService.importEgoAtlasDataset(TRS_ANNOTATIONS_PATH, runName="trs-baseline")
    clipM7 = isolatedService.getClipOrRaise("M7")
    baseRun = clipM7.runs[0]

    # 1. Unknown object foreign key
    badObjRun = baseRun.model_copy(deep=True)
    badObjRun.actions[0].objectIds.append("M7.nonexistent_gadget")
    errorsObj = ClipValidatorService.validateRunAgainstClip(badObjRun, clipM7.durationSeconds)
    assert any("unknown object ID" in msg for msg in errorsObj)

    # 2. Subtask partition gap
    gapRun = baseRun.model_copy(deep=True)
    gapRun.subtasks[0].endSeconds = 1.5
    gapRun.subtasks[0].endBoundary.estimateSeconds = 1.5
    errorsGap = ClipValidatorService.validateRunAgainstClip(gapRun, clipM7.durationSeconds)
    assert any("without gaps or overlaps" in msg for msg in errorsGap)

    # 3. Action escaping parent subtask
    escapedRun = baseRun.model_copy(deep=True)
    escapedRun.actions[0].endSeconds = escapedRun.subtasks[0].endSeconds + 5.0
    escapedRun.actions[0].endBoundary.estimateSeconds = escapedRun.actions[0].endSeconds
    escapedRun.actions[0].endBoundary.rangeSeconds = (0.0, clipM7.durationSeconds)
    errorsEscaped = ClipValidatorService.validateRunAgainstClip(
        escapedRun,
        clipM7.durationSeconds,
    )
    assert any("within its parent subtask" in msg for msg in errorsEscaped)


def testLinkedSubtaskBoundaryEditMaintainsPartition(
    isolatedService: ClipManagementService,
) -> None:
    """Verify shifting a subtask boundary automatically updates its neighbor and logs revisions."""
    isolatedService.importEgoAtlasDataset(TRS_ANNOTATIONS_PATH, runName="hitl-draft")
    clipE3 = isolatedService.getClipOrRaise("E3")
    run = clipE3.runs[0]
    firstSub = run.subtasks[0]
    secondSub = run.subtasks[1]
    # Pick a new boundary that still contains child actions of s01 and s02.
    s01ChildMaxEnd = max(
        (a.endSeconds for a in run.actions if a.parentId == firstSub.segmentId),
        default=0.5,
    )
    s02ChildMinStart = min(
        (a.startSeconds for a in run.actions if a.parentId == secondSub.segmentId),
        default=secondSub.endSeconds - 0.1,
    )
    newBoundary = round(0.5 * (s01ChildMaxEnd + s02ChildMinStart), 3)
    if abs(newBoundary - firstSub.endSeconds) < 1e-5:
        newBoundary = firstSub.endSeconds

    updatedRun = isolatedService.editRunSegment(
        clipId="E3",
        runId=run.runId,
        segmentId=firstSub.segmentId,
        editRequest=SegmentEditRequest(
            label="Updated opening subtask",
            startSeconds=0.0,
            endSeconds=newBoundary,
            reviewStatus="accepted",
            reviewNote="Verified coupled boundary in unit test.",
        ),
    )
    assert updatedRun.subtasks[0].endSeconds == newBoundary
    assert updatedRun.subtasks[1].startSeconds == newBoundary
    assert updatedRun.subtasks[0].reviewStatus == "accepted"
    assert len(updatedRun.subtasks[0].revisions) >= 1


def testContentDrivenConcurrentBimanualOverlapSpansValidateCleanly() -> None:
    """Verify content-driven variable-length subtasks and concurrent OVERLAP actions pass TRS rules."""
    objects = [
        ClipObjectItem(objectId="C1.knife", description="Chef knife"),
        ClipObjectItem(objectId="C1.sausage", description="Sausage on board"),
    ]
    subtasks = [
        SegmentSpan(
            segmentId="C1.s01",
            level="subtask",
            parentId=None,
            startSeconds=0.0,
            endSeconds=2.15,
            label="Approach counter and acquire knife",
            objectIds=["C1.knife"],
            startBoundary=BoundaryEstimate(
                estimateSeconds=0.0,
                rangeSeconds=(0.0, 0.0),
                basis="clip_edge",
                clipEdge=True,
            ),
            endBoundary=BoundaryEstimate(
                estimateSeconds=2.15,
                rangeSeconds=(2.0, 3.0),
                basis="sampled_visual_estimate",
            ),
        ),
        SegmentSpan(
            segmentId="C1.s02",
            level="subtask",
            parentId=None,
            startSeconds=2.15,
            endSeconds=28.4,
            label="Chop sausage on cutting board",
            objectIds=["C1.knife", "C1.sausage"],
            startBoundary=BoundaryEstimate(
                estimateSeconds=2.15,
                rangeSeconds=(2.0, 3.0),
                basis="sampled_visual_estimate",
            ),
            endBoundary=BoundaryEstimate(
                estimateSeconds=28.4,
                rangeSeconds=(28.4, 28.4),
                basis="clip_edge",
                clipEdge=True,
            ),
        ),
    ]
    # Concurrent bimanual OVERLAP: right hand cuts while left hand holds/feeds simultaneously.
    actions = [
        SegmentSpan(
            segmentId="C1.a01",
            level="action",
            parentId="C1.s02",
            startSeconds=2.15,
            endSeconds=28.4,
            label="Cut sausage into slices with knife",
            verb="cut",
            hands="right",
            objectIds=["C1.knife", "C1.sausage"],
            startBoundary=BoundaryEstimate(
                estimateSeconds=2.15,
                rangeSeconds=(2.0, 3.0),
                basis="sampled_visual_estimate",
            ),
            endBoundary=BoundaryEstimate(
                estimateSeconds=28.4,
                rangeSeconds=(28.4, 28.4),
                basis="clip_edge",
                clipEdge=True,
            ),
        ),
        SegmentSpan(
            segmentId="C1.a02",
            level="action",
            parentId="C1.s02",
            startSeconds=2.15,
            endSeconds=28.4,
            label="Hold and feed sausage steadily under knife",
            verb="hold",
            hands="left",
            objectIds=["C1.sausage"],
            startBoundary=BoundaryEstimate(
                estimateSeconds=2.15,
                rangeSeconds=(2.0, 3.0),
                basis="sampled_visual_estimate",
            ),
            endBoundary=BoundaryEstimate(
                estimateSeconds=28.4,
                rangeSeconds=(28.4, 28.4),
                basis="clip_edge",
                clipEdge=True,
            ),
        ),
    ]
    errors = ClipValidatorService.validateSegments(28.4, objects, subtasks, actions)
    assert errors == []


def testFastApiEndpointsAndSampleVideoContactSheets(
    isolatedService: ClipManagementService,
    tmp_path: Path,
) -> None:
    """Verify REST endpoints and real MP4 Contact-Sheet extraction on Sample video 1.mp4."""
    isolatedService.importEgoAtlasDataset(TRS_ANNOTATIONS_PATH, runName="trs-baseline")

    # Test real MP4 ingestion + 5x3 Contact Sheet generation on first 20s of Sample video 1.mp4
    ingestion = VideoIngestionService(artifactsRootDir=tmp_path / "artifacts")
    clipRecord = ingestion.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="S1",
        title="Sample video 1 (20s slice)",
        granularityMode="adaptive-3-pass",
        resolutionTier="320x200",
        buildContactSheets=True,
        gridColumns=5,
        gridRows=3,
        maxDurationSeconds=20.0,
    )
    isolatedService.repository.upsertClip(clipRecord)
    assert len(clipRecord.sampledFrames) >= 30
    assert len(clipRecord.contactSheets) >= 2
    firstSheetFile = (tmp_path / "artifacts") / clipRecord.contactSheets[0].imagePath
    assert firstSheetFile.is_file()

    # Wire FastAPI TestClient to isolatedService
    testApp = createApp(artifactsRootDir=tmp_path / "artifacts")
    testApp.dependency_overrides[getClipService] = lambda: isolatedService
    client = TestClient(testApp)

    healthResp = client.get("/api/health")
    assert healthResp.status_code == 200

    listResp = client.get("/api/clips")
    assert listResp.status_code == 200
    assert len(listResp.json()) == 7  # 6 TRS clips + S1

    m7Data = client.get("/api/clips/M7").json()
    runId = m7Data["runs"][0]["run_id"]

    csvResp = client.get(f"/api/clips/M7/runs/{runId}/export/csv")
    assert csvResp.status_code == 200
    assert csvResp.text.startswith("clip_id,segment_id,level,parent_id,start_s,end_s")
