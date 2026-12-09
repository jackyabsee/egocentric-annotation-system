"""Standalone CLI for executing content-driven multi-model VLM and 3-pass agentic annotation runs."""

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
from app.repository.storage import ClipRepository, TactileRepository
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import AnnotationJobConfig, AnnotationOrchestratorService
from app.service.providers import (
    GeminiVisionProvider,
    HeuristicDryRunProvider,
    OpenAiCompatibleVisionProvider,
    VisionModelProvider,
)
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.annotate")

DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai-compatible": "qwen2.5-vl-7b",
    "dry-run": "heuristic-motion-v1",
}


def buildProvider(
    providerKind: str,
    modelName: str | None,
    baseUrl: str | None,
) -> VisionModelProvider:
    """Instantiate the requested VisionModelProvider using environment credentials."""
    resolvedModel = modelName or DEFAULT_MODEL_BY_PROVIDER[providerKind]
    if providerKind == "gemini":
        return GeminiVisionProvider(modelName=resolvedModel)
    if providerKind == "openai-compatible":
        return OpenAiCompatibleVisionProvider(modelName=resolvedModel, baseUrl=baseUrl)
    if providerKind == "dry-run":
        return HeuristicDryRunProvider(modelName=resolvedModel)
    raise ValueError(f"Unsupported provider kind: {providerKind}")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI flags for automated content-driven multi-model video annotation."""
    parser = argparse.ArgumentParser(
        description=(
            "Execute content-driven single-pass VLM or 3-pass agentic annotation on an ingested clip "
            "and store the resulting run side-by-side in the database."
        )
    )
    parser.add_argument("--clip-id", type=str, required=True, help="Target clip ID (e.g., S1, M7).")
    parser.add_argument(
        "--run-name",
        type=str,
        required=True,
        help="Unique side-by-side run name (e.g., gemini-2.5-flash-3pass).",
    )
    parser.add_argument(
        "--paradigm",
        choices=["manual", "vlm-zero-shot", "vlm-single-pass", "agent-multi-pass", "qwen-vl-sft"],
        default=None,
        help="Benchmark paradigm tag (defaults to qwen-vl-sft for openai-compatible, else agent-multi-pass).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai-compatible", "dry-run"],
        default="dry-run",
        help="Model backend provider (credentials read from GEMINI_API_KEY / QWEN_VL_API_KEY).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model identifier override (e.g., gemini-2.5-pro, qwen2.5-vl-7b).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL override for local Qwen2.5-VL vLLM/Ollama.",
    )
    parser.add_argument(
        "--resolution",
        choices=["1920x1080", "640x360", "320x200", "native"],
        default="640x360",
        help="Frame/tile spatial resolution tier.",
    )
    parser.add_argument(
        "--use-contact-sheets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack frames into timestamped R x C Contact Sheets (--no-contact-sheets to disable).",
    )
    parser.add_argument(
        "--no-contact-sheets",
        dest="use_contact_sheets",
        action="store_false",
        help="Shorthand alias to disable Contact-Sheet tiling and send raw single frames.",
    )
    parser.add_argument("--grid-cols", type=int, default=5, help="Contact-sheet column count.")
    parser.add_argument("--grid-rows", type=int, default=3, help="Contact-sheet row count.")
    parser.add_argument(
        "--contact-sheet-grid",
        type=str,
        default=None,
        help="Optional explicit Contact-Sheet grid/FPS tag (e.g., 2x6@1fps, 2x4@2fps, 2x3@2fps).",
    )
    parser.add_argument(
        "--tactile-mode",
        choices=["none", "raw", "filtered"],
        default="none",
        help="Tactile sensor conditioning mode (Phase 5 integration hook).",
    )
    parser.add_argument(
        "--high-freq-refinement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stages 6-8 Local Review, High-Freq Sampling, and Temporal Refinement.",
    )
    parser.add_argument(
        "--verify-hash",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stage 1 SHA-256 container integrity verification before annotation.",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="Optional duration cap in seconds for fast pilot experiments on long videos.",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Optional assigned task instruction metadata.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root directory holding cached assets/frames and assets/sheets.",
    )
    parser.add_argument(
        "--mark-ground-truth",
        action="store_true",
        help="Designate the completed run as the Ground Truth reference for this clip.",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Optional path to export the completed run in ego-atlas v0.3.0 JSON format.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Optional path to export the completed run in 10-column TRS CSV format.",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, execute the annotation pipeline, and persist/export results."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    resolvedParadigm = args.paradigm or (
        "qwen-vl-sft"
        if args.provider == "openai-compatible"
        else "agent-multi-pass"
    )
    provider = buildProvider(
        providerKind=args.provider,
        modelName=args.model,
        baseUrl=args.base_url,
    )

    session = SessionLocal()
    try:
        repository = ClipRepository(session)
        tactileRepository = TactileRepository(session)
        clipService = ClipManagementService(repository)
        tactileService = TactileSignalService(repository, tactileRepository)
        ingestionService = VideoIngestionService(artifactsRootDir=args.artifacts_dir)
        orchestrator = AnnotationOrchestratorService(
            clipService=clipService,
            ingestionService=ingestionService,
            provider=provider,
            artifactsRootDir=args.artifacts_dir,
            tactileService=tactileService,
        )

        jobConfig = AnnotationJobConfig(
            clipId=args.clip_id,
            runName=args.run_name,
            paradigm=resolvedParadigm,  # type: ignore[arg-type]
            resolutionTier=args.resolution,
            useContactSheets=bool(args.use_contact_sheets),
            gridColumns=args.grid_cols,
            gridRows=args.grid_rows,
            contactSheetGridTag=args.contact_sheet_grid,
            tactileMode=args.tactile_mode,
            maxDurationSeconds=args.max_duration_s,
            assignedInstruction=args.instruction,
            enableHighFreqRefinement=bool(args.high_freq_refinement),
            verifyHash=bool(args.verify_hash),
        )
        completedRun = orchestrator.executeAnnotationJob(jobConfig)
        if args.mark_ground_truth:
            repository.markRunAsGroundTruth(args.clip_id, completedRun.runId)
            logger.info("Marked run %s as Ground Truth for clip %s", completedRun.runId, args.clip_id)

        if args.export_json is not None:
            args.export_json.parent.mkdir(parents=True, exist_ok=True)
            exportedDict = clipService.exportRunAsEgoAtlasClip(
                clipId=args.clip_id,
                runId=completedRun.runId,
            )
            args.export_json.write_text(
                json.dumps(exportedDict, indent=2),
                encoding="utf-8",
            )
            logger.info("Exported ego-atlas v0.3.0 clip JSON to %s", args.export_json)

        if args.export_csv is not None:
            args.export_csv.parent.mkdir(parents=True, exist_ok=True)
            csvContent = clipService.exportRunAsCsv(
                clipId=args.clip_id,
                runId=completedRun.runId,
            )
            args.export_csv.write_text(csvContent, encoding="utf-8")
            logger.info("Exported 10-column TRS CSV to %s", args.export_csv)

        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
