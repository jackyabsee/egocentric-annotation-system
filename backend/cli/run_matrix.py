"""Phase 6 batch CLI executing the full 4-Paradigm x 4-Dimension Capstone benchmark matrix."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.annotations import GranularityMode, ResolutionTier, TactileMode
from app.schema.benchmarks import LabelMatchMode
from app.service.benchmark import BenchmarkEvaluationService
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import (
    AnnotationJobConfig,
    AnnotationOrchestratorService,
    AnnotationParadigm,
)
from app.service.providers import (
    GeminiVisionProvider,
    HeuristicDryRunProvider,
    OpenAiCompatibleVisionProvider,
    VisionModelProvider,
)
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.run_matrix")


@dataclass(frozen=True)
class MatrixExperimentSpec:
    """Single model + paradigm cell in the unified content-driven Capstone benchmark matrix."""

    runName: str
    paradigm: AnnotationParadigm
    simulatedModelName: str
    granularityMode: str = "content-driven"
    resolutionTier: ResolutionTier = "640x360"
    useContactSheets: bool = True
    tactileMode: TactileMode = "none"
    requiresLocalVideo: bool = False


CAPSTONE_MODEL_MATRIX: tuple[MatrixExperimentSpec, ...] = (
    # 1. Single-Pass Content-Driven Zero-Shot VLM Comparison across Models ($0.00 to Pro)
    MatrixExperimentSpec(
        runName="model-qwen2.5-vl-7b-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="qwen2.5-vl-7b",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-2.5-flash-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="gemini-2.5-flash",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-qwen2.5-vl-72b-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="qwen2.5-vl-72b",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-3.0-flash-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="gemini-3.0-flash",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-2.5-pro-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="gemini-2.5-pro",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-3.5-flash-zeroshot",
        paradigm="vlm-zero-shot",
        simulatedModelName="gemini-3.5-flash",
        tactileMode="none",
    ),
    # 2. 3-Pass Progressive Agentic & Tactile Ablation across Models
    MatrixExperimentSpec(
        runName="model-gemini-2.5-flash-agent-vision",
        paradigm="agent-multi-pass",
        simulatedModelName="gemini-2.5-flash",
        tactileMode="none",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-2.5-flash-agent-tac-raw",
        paradigm="agent-multi-pass",
        simulatedModelName="gemini-2.5-flash",
        tactileMode="raw",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-2.5-flash-agent-tac-filtered",
        paradigm="agent-multi-pass",
        simulatedModelName="gemini-2.5-flash",
        tactileMode="filtered",
    ),
    # 3. Domain Fine-Tuned Qwen2.5-VL LoRA SFT ($0.00/hr local) & Frontier Pro Visuo-Tactile Ceilings
    MatrixExperimentSpec(
        runName="model-qwen2.5-vl-7b-lora-sft-tac-filtered",
        paradigm="qwen-vl-sft",
        simulatedModelName="qwen2.5-vl-7b-ego-lora",
        tactileMode="filtered",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-2.5-pro-agent-tac-filtered",
        paradigm="agent-multi-pass",
        simulatedModelName="gemini-2.5-pro",
        tactileMode="filtered",
    ),
    MatrixExperimentSpec(
        runName="model-gemini-3.1-pro-agent-tac-filtered",
        paradigm="agent-multi-pass",
        simulatedModelName="gemini-3.1-pro",
        tactileMode="filtered",
    ),
)

CAPSTONE_4X4_MATRIX = CAPSTONE_MODEL_MATRIX


def instantiateMatrixProvider(
    providerMode: str,
    spec: MatrixExperimentSpec,
    baseUrl: str | None,
) -> VisionModelProvider:
    """Create the VisionModelProvider for a matrix cell using live APIs or priced dry-run simulation."""
    if providerMode == "dry-run":
        return HeuristicDryRunProvider(modelName=spec.simulatedModelName)
    if providerMode == "live":
        if spec.simulatedModelName.lower().startswith("qwen") or spec.paradigm == "qwen-vl-sft":
            return OpenAiCompatibleVisionProvider(
                modelName=spec.simulatedModelName,
                baseUrl=baseUrl,
            )
        return GeminiVisionProvider(modelName=spec.simulatedModelName)
    raise ValueError(f"Unsupported matrix provider mode: {providerMode}")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI arguments for the Phase 6 4x4 Capstone benchmark matrix runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Execute the unified content-driven Multi-Model Benchmark Matrix across Zero-Shot VLMs, "
            "Qwen2.5-VL LoRA SFT, and 3-Pass Visuo-Tactile Agentic pipelines."
        )
    )
    parser.add_argument(
        "--clip-ids",
        nargs="+",
        required=True,
        help="One or more clip IDs to run through the 4x4 matrix (e.g., M7 S1).",
    )
    parser.add_argument(
        "--suite-name",
        type=str,
        default="phase6-full-4x4-capstone-matrix",
        help="Persisted BenchmarkSuiteReport name.",
    )
    parser.add_argument(
        "--provider-mode",
        choices=["dry-run", "live"],
        default="dry-run",
        help="Use offline priced telemetry simulation ('dry-run') or live VLM APIs ('live').",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL for Qwen2.5-VL in live mode.",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="Optional duration cap in seconds for fast pilot sweeps on 20-minute clips.",
    )
    parser.add_argument(
        "--match-mode",
        choices=["verb_or_token", "strict_verb_hand", "temporal_structure_only", "llm_judge"],
        default="temporal_structure_only",
        help="Benchmark evaluation match criterion.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root directory holding cached frames and Contact Sheets.",
    )
    parser.add_argument(
        "--export-prefix",
        type=Path,
        default=None,
        help="Optional path prefix (without extension) to write .csv, .md, and .tex reports.",
    )
    parser.add_argument(
        "--export-scene-generalization",
        action="store_true",
        help="Also export per-clip In-the-Wild Scene Generalization Markdown reports when --export-prefix is set.",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Execute all applicable 4x4 matrix cells, persist the suite report, and write exports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        tacRepo = TactileRepository(session)
        benchRepo = BenchmarkRepository(session)
        clipService = ClipManagementService(clipRepo)
        tacService = TactileSignalService(clipRepo, tacRepo)
        ingestionService = VideoIngestionService(artifactsRootDir=args.artifacts_dir)
        benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

        for clipId in args.clip_ids:
            clip = clipService.getClipOrRaise(clipId)
            hasLocalMp4 = Path(clip.sourceUri).is_file()

            # Ensure clip has a synchronized 2x11 tactile stream before running tactile cells.
            if tacService.getStreamForClip(clipId) is None:
                tacService.synthesizeRealisticGloveStream(clipId=clipId, sampleRateHz=10.0, randomSeed=42)

            for spec in CAPSTONE_4X4_MATRIX:
                if spec.requiresLocalVideo and not hasLocalMp4:
                    logger.info(
                        "Skipping local-MP4 resolution cell '%s' on remote clip '%s'.",
                        spec.runName,
                        clipId,
                    )
                    continue

                provider = instantiateMatrixProvider(
                    providerMode=args.provider_mode,
                    spec=spec,
                    baseUrl=args.base_url,
                )
                orchestrator = AnnotationOrchestratorService(
                    clipService=clipService,
                    ingestionService=ingestionService,
                    provider=provider,
                    artifactsRootDir=args.artifacts_dir,
                    tactileService=tacService,
                )
                orchestrator.executeAnnotationJob(
                    AnnotationJobConfig(
                        clipId=clipId,
                        runName=spec.runName,
                        paradigm=spec.paradigm,
                        granularityMode=spec.granularityMode,
                        resolutionTier=spec.resolutionTier,
                        useContactSheets=spec.useContactSheets,
                        tactileMode=spec.tactileMode,
                        maxDurationSeconds=args.max_duration_s,
                    )
                )

        matchMode: LabelMatchMode = args.match_mode
        suiteReport = benchService.runAndPersistSuite(
            suiteName=args.suite_name,
            clipIds=list(args.clip_ids),
            matchMode=matchMode,
        )

        if args.export_prefix is not None:
            args.export_prefix.parent.mkdir(parents=True, exist_ok=True)
            csvPath = args.export_prefix.with_suffix(".csv")
            mdPath = args.export_prefix.with_suffix(".md")
            texPath = args.export_prefix.with_suffix(".tex")

            csvPath.write_text(benchService.formatSuiteAsCsv(suiteReport), encoding="utf-8")
            mdPath.write_text(benchService.formatSuiteAsMarkdown(suiteReport), encoding="utf-8")
            texPath.write_text(
                benchService.formatSuiteAsLatexBooktabs(suiteReport),
                encoding="utf-8",
            )
            logger.info("Exported 4x4 matrix reports to %s.{csv,md,tex}", args.export_prefix)

            if args.export_scene_generalization:
                for clipId in args.clip_ids:
                    sceneReport = benchService.evaluateSceneGeneralization(
                        clipId=clipId,
                        matchMode=matchMode,
                    )
                    scenePath = args.export_prefix.with_name(
                        f"{args.export_prefix.name}_scene_generalization_{clipId}.md"
                    )
                    scenePath.write_text(
                        benchService.formatSceneGeneralizationAsMarkdown(sceneReport),
                        encoding="utf-8",
                    )
                    logger.info("Exported scene generalization report to %s", scenePath)

        for summaryLine in suiteReport.summaryNotes:
            logger.info("Matrix Summary: %s", summaryLine)
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
