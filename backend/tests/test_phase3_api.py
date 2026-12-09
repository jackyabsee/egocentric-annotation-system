"""Phase 3 backend verification for local MP4 byte-range streaming and HITL workbench APIs."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.clips import getClipService
from app.main import createApp
from app.model.entities import Base
from app.repository.storage import ClipRepository
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService

SAMPLE_VIDEO_PATH = Path(
    r"C:\Users\jacky\OneDrive\文件\DSC4116 Data Science Capstone\Video\S01_tabletop_manipulation_1239s.mp4"
)
TRS_ANNOTATIONS_PATH = Path(
    r"C:\Users\jacky\.gemini\antigravity\brain\4134b4df-ef26-4c2d-8da1-417eb9043737\scratch\trs_demo\data_annotations.json"
)


def testLocalMp4ByteRangeStreamAndRemote404(tmp_path: Path) -> None:
    """Verify local MP4 clips support HTTP 206 Range seeking while remote CDN clips return 404."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase3.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    sessionMaker = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = sessionMaker()

    artifactsDir = tmp_path / "artifacts"
    clipService = ClipManagementService(ClipRepository(session))
    clipService.importEgoAtlasDataset(TRS_ANNOTATIONS_PATH, runName="trs-baseline")

    ingestion = VideoIngestionService(artifactsRootDir=artifactsDir)
    localClip = ingestion.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="S1_LOCAL",
        granularityMode="task-overview",
        resolutionTier="320x200",
        buildContactSheets=False,
        maxDurationSeconds=5.0,
    )
    clipService.repository.upsertClip(localClip)

    testApp = createApp(artifactsRootDir=artifactsDir)
    testApp.dependency_overrides[getClipService] = lambda: clipService
    client = TestClient(testApp)

    # HTTP Range request for first 1024 bytes of local MP4
    rangeResp = client.get(
        "/api/clips/S1_LOCAL/video",
        headers={"Range": "bytes=0-1023"},
    )
    assert rangeResp.status_code == 206
    assert rangeResp.headers["content-type"].startswith("video/mp4")
    assert len(rangeResp.content) == 1024

    # Remote TRS clip should return 404 on /video (browser streams directly from clip.source HTTPS URL)
    remoteResp = client.get("/api/clips/M7/video")
    assert remoteResp.status_code == 404
