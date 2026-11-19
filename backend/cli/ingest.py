"""Standalone CLI for importing TRS bundles, profiling videos, and building Contact Sheets."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository
from app.schema.annotations import SampledFrameMeta
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService

logger = logging.getLogger("cli.ingest")


def parseEvidenceFromDataJs(dataJsPath: Path) -> dict[str, list[SampledFrameMeta]]:
    """Extract window.PUBLIC_EVIDENCE from a TRS data.js bundle if provided."""
    rawText = dataJsPath.read_text(encoding="utf-8")
    marker = "window.PUBLIC_EVIDENCE = "
    markerIndex = rawText.find(marker)
    if markerIndex == -1:
        raise ValueError(f"Could not locate {marker!r} inside {dataJsPath}")
    jsonPayload = rawText[markerIndex + len(marker) :].strip().rstrip(";")
    parsedMap = json.loads(jsonPayload)
    return {
        clipId: [SampledFrameMeta.model_validate(item) for item in frameList]
        for clipId, frameList in parsedMap.items()
    }


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI subcommands for TRS bundle import and local MP4 ingestion."""
    parser = argparse.ArgumentParser(
        description="CLI ingestion and Contact-Sheet builder for egocentric recordings."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    importCmd = subparsers.add_parser(
        "import-trs",
        help="Validate and import an ego-atlas v0.3.0 annotations.json bundle.",
    )
    importCmd.add_argument("--annotations", type=Path, required=True)
    importCmd.add_argument("--data-js", type=Path, default=None)
    importCmd.add_argument("--run-name", type=str, default="trs-reference-v0.3.0")

    videoCmd = subparsers.add_parser(
        "ingest-video",
        help="Profile a local MP4, extract dense content-driven frames, and build Contact Sheets.",
    )
    videoCmd.add_argument("--video", type=Path, required=True)
    videoCmd.add_argument("--clip-id", type=str, required=True)
    videoCmd.add_argument("--title", type=str, default=None)
    videoCmd.add_argument(
        "--resolution",
        choices=["1920x1080", "640x360", "320x200", "native"],
        default="640x360",
    )
    videoCmd.add_argument("--grid-cols", type=int, default=5)
    videoCmd.add_argument("--grid-rows", type=int, default=3)
    videoCmd.add_argument("--max-duration-s", type=float, default=None)
    videoCmd.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
    )

    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Execute the requested CLI subcommand and log structured diagnostics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    session = SessionLocal()
    try:
        repository = ClipRepository(session)
        clipService = ClipManagementService(repository)

        if args.command == "import-trs":
            evidenceMap = (
                parseEvidenceFromDataJs(args.data_js) if args.data_js is not None else None
            )
            imported = clipService.importEgoAtlasDataset(
                annotationsJsonPath=args.annotations,
                evidenceMap=evidenceMap,
                runName=args.run_name,
            )
            logger.info(
                "Successfully imported %d TRS clips: %s",
                len(imported),
                [c.clipId for c in imported],
            )
            return 0

        if args.command == "ingest-video":
            ingestionService = VideoIngestionService(artifactsRootDir=args.artifacts_dir)
            clipRecord = ingestionService.ingestVideoClip(
                videoPath=args.video,
                clipId=args.clip_id,
                title=args.title,
                resolutionTier=args.resolution,
                buildContactSheets=True,
                gridColumns=args.grid_cols,
                gridRows=args.grid_rows,
                maxDurationSeconds=args.max_duration_s,
            )
            persisted = repository.upsertClip(clipRecord)
            logger.info(
                "Persisted clip %s | sha256=%s | duration=%.2fs | frames=%d | sheets=%d",
                persisted.clipId,
                persisted.sha256[:12],
                persisted.durationSeconds,
                len(persisted.sampledFrames),
                len(persisted.contactSheets),
            )
            return 0

        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
