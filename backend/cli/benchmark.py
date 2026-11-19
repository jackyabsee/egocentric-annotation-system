"""Standalone CLI for running quantitative multi-paradigm and multi-granularity benchmarks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository
from app.service.benchmark import BenchmarkEvaluationService

logger = logging.getLogger("cli.benchmark")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI flags for executing and exporting quantitative benchmark suites."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute F1@{10,25,50,75}, MoF, Edit Score, Boundary Error, Hand Accuracy, "
            "and Cost-per-Minute Pareto frontiers across stored annotation runs."
        )
    )
    parser.add_argument(
        "--suite-name",
        type=str,
        required=True,
        help="Unique name for the persisted benchmark suite report.",
    )
    parser.add_argument(
        "--clip-ids",
        nargs="*",
        default=None,
        help="Optional space-separated clip IDs (defaults to all clips with >= 2 runs).",
    )
    parser.add_argument(
        "--reference-run-name",
        type=str,
        default=None,
        help="Optional explicit reference run name (defaults to Ground Truth or TRS baseline).",
    )
    parser.add_argument(
        "--match-mode",
        choices=["verb_or_token", "strict_verb_hand", "temporal_structure_only", "llm_judge"],
        default="verb_or_token",
        help="Semantic equivalence criterion between predicted and reference spans.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional path to export benchmark results as CSV.",
    )
    parser.add_argument(
        "--export-md",
        type=Path,
        default=None,
        help="Optional path to export benchmark results as GitHub-Flavored Markdown.",
    )
    parser.add_argument(
        "--export-latex",
        type=Path,
        default=None,
        help="Optional path to export publication-ready LaTeX booktabs table.",
    )
    parser.add_argument(
        "--export-scene-md",
        type=Path,
        default=None,
        help="Optional path to export In-the-Wild Scene Generalization Markdown report.",
    )
    parser.add_argument(
        "--scene-clip-id",
        type=str,
        default=None,
        help="Clip ID used when generating --export-scene-md (defaults to first clip in suite).",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Execute benchmark evaluation suite, persist to SQLite, and write optional exports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    session = SessionLocal()
    try:
        service = BenchmarkEvaluationService(
            clipRepository=ClipRepository(session),
            benchmarkRepository=BenchmarkRepository(session),
        )
        report = service.runAndPersistSuite(
            suiteName=args.suite_name,
            clipIds=args.clip_ids,
            referenceRunName=args.reference_run_name,
            matchMode=args.match_mode,
        )

        if args.export_csv is not None:
            args.export_csv.parent.mkdir(parents=True, exist_ok=True)
            args.export_csv.write_text(service.formatSuiteAsCsv(report), encoding="utf-8")
            logger.info("Exported benchmark CSV to %s", args.export_csv)

        if args.export_md is not None:
            args.export_md.parent.mkdir(parents=True, exist_ok=True)
            args.export_md.write_text(
                service.formatSuiteAsMarkdown(report),
                encoding="utf-8",
            )
            logger.info("Exported benchmark Markdown to %s", args.export_md)

        if args.export_latex is not None:
            args.export_latex.parent.mkdir(parents=True, exist_ok=True)
            args.export_latex.write_text(
                service.formatSuiteAsLatexBooktabs(report),
                encoding="utf-8",
            )
            logger.info("Exported LaTeX booktabs table to %s", args.export_latex)

        if args.export_scene_md is not None:
            targetSceneClip = args.scene_clip_id or (
                report.clipIds[0] if report.clipIds else None
            )
            if not targetSceneClip:
                raise ValueError("No clip ID available for --export-scene-md.")
            sceneReport = service.evaluateSceneGeneralization(
                clipId=targetSceneClip,
                matchMode=args.match_mode,
            )
            args.export_scene_md.parent.mkdir(parents=True, exist_ok=True)
            args.export_scene_md.write_text(
                service.formatSceneGeneralizationAsMarkdown(sceneReport),
                encoding="utf-8",
            )
            logger.info("Exported Scene Generalization Markdown to %s", args.export_scene_md)

        for note in report.summaryNotes:
            logger.info("Summary: %s", note)

        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
