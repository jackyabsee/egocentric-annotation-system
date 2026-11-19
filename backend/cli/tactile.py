"""Standalone CLI for 2x11 tactile glove log alignment, synthesis, and artifact filtering."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository, TactileRepository
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.tactile")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define subcommands for hardware log alignment and realistic 2x11 glove synthesis."""
    parser = argparse.ArgumentParser(
        description=(
            "Synchronize or synthesize wearable 2x11 ADC tactile glove streams with "
            "Stage 1 flexion-crosstalk gating and Stage 2 lateral blind-spot recovery."
        )
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    ingestParser = subparsers.add_parser(
        "ingest-log",
        help="Align a real CSV/JSON/JSONL 2x11 ADC hardware glove log onto a clip timeline.",
    )
    ingestParser.add_argument("--clip-id", type=str, required=True, help="Target clip ID (e.g., S1).")
    ingestParser.add_argument(
        "--log-path",
        type=Path,
        required=True,
        help="Path to hardware tactile log (.csv, .json, or .jsonl).",
    )
    ingestParser.add_argument(
        "--publish-offset-s",
        type=float,
        default=0.0,
        help="Clock offset (t_pub - t_pts) subtracted from publish_time_s.",
    )
    ingestParser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Optional path to export the processed TactileStreamRecord JSON.",
    )

    synthParser = subparsers.add_parser(
        "synthesize",
        help="Synthesize a physics-grounded 2x11 ADC glove stream with crosstalk & blind spots.",
    )
    synthParser.add_argument("--clip-id", type=str, required=True, help="Target clip ID (e.g., M7, S1).")
    synthParser.add_argument(
        "--reference-run-name",
        type=str,
        default=None,
        help="Optional run name used to anchor palmar grasps, idle air, and lateral blind spots.",
    )
    synthParser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=10.0,
        help="Target tactile sampling frequency in Hz (default 10.0).",
    )
    synthParser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for noise and kinematic overlap.",
    )
    synthParser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Optional path to export the synthesized TactileStreamRecord JSON.",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Execute tactile ingestion or synthesis and persist to SQLite."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    session = SessionLocal()
    try:
        service = TactileSignalService(
            clipRepository=ClipRepository(session),
            tactileRepository=TactileRepository(session),
        )
        if args.subcommand == "ingest-log":
            record = service.ingestHardwareLogFile(
                clipId=args.clip_id,
                logPath=args.log_path,
                publishTimeOffsetSeconds=args.publish_offset_s,
            )
        else:
            record = service.synthesizeRealisticGloveStream(
                clipId=args.clip_id,
                referenceRunName=args.reference_run_name,
                sampleRateHz=args.sample_rate_hz,
                randomSeed=args.seed,
            )

        logger.info(
            "Persisted 2x11 tactile stream for %s | source=%s | samples=%d (%.2f Hz) | "
            "raw_bouts=%d | filtered_bouts=%d | crosstalk_suppressed=%d | blindspot_recovered=%d",
            record.clipId,
            record.sourceLabel,
            record.diagnostics.totalSamples,
            record.sampleRateHz,
            len(record.rawContactBouts),
            len(record.filteredContactBouts),
            record.diagnostics.flexionCrosstalkFramesSuppressed,
            record.diagnostics.lateralBlindspotFramesRecovered,
        )

        if args.export_json is not None:
            args.export_json.parent.mkdir(parents=True, exist_ok=True)
            args.export_json.write_text(
                record.model_dump_json(by_alias=True, indent=2),
                encoding="utf-8",
            )
            logger.info("Exported TactileStreamRecord JSON to %s", args.export_json)
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
