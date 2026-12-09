"""Resumable Base vs. LoRA SFT evaluation and benchmark CLI over the 12 held-out validation clips."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import statistics
import sys
import time
import httpx

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.benchmarks import BenchmarkSuiteReport, PairwiseRunEvaluation
from app.service.benchmark import BenchmarkEvaluationService
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import (
    AnnotationJobConfig,
    AnnotationOrchestratorService,
    AnnotationParadigm,
)
from app.service.providers import OpenAiCompatibleVisionProvider
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.eval_qwen_val12")

DEFAULT_MANIFEST_PATH = (
    BACKEND_ROOT.parent / "data" / "sft_qwen2_5_vl" / "sft_dataset_manifest.json"
)
DEFAULT_ARTIFACTS_DIR = BACKEND_ROOT.parent / "data"
DEFAULT_EXPORTS_DIR = BACKEND_ROOT.parent / "data" / "exports"
SUITE_NAME = "Qwen2.5-VL Base vs LoRA SFT (12 Held-Out Clips)"
CARBON_REFERENCE_RUN = "ours-3pass-2x6-10fps-carbon"


@dataclass(frozen=True)
class ModelEvalSpec:
    """Configuration for a single Qwen evaluation arm."""

    runName: str
    modelId: str
    paradigm: AnnotationParadigm


def loadValClipIds(manifestPath: Path, overrideClips: list[str] | None) -> list[str]:
    """Load held-out validation clip IDs from the SFT manifest or apply CLI subset override."""
    manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
    valIds = [str(cid) for cid in manifest.get("val_clip_ids", [])]
    if not valIds:
        raise ValueError(f"No val_clip_ids found in manifest: {manifestPath}")
    if not overrideClips:
        return valIds
    unknown = [cid for cid in overrideClips if cid not in valIds]
    if unknown:
        logger.warning("Subset contains IDs outside manifest val_clip_ids: %s", unknown)
    return [str(cid) for cid in overrideClips]


def verifyEndpointModels(baseUrl: str, requiredModels: list[str]) -> list[str]:
    """Verify tunnel reachability via GET /models and ensure requested model IDs are served."""
    modelsUrl = f"{baseUrl.rstrip('/')}/models"
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(modelsUrl)
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Failed to query {modelsUrl}: {exc}") from exc

    servedIds = [str(item.get("id", "")) for item in payload.get("data", [])]
    missing = [m for m in requiredModels if m not in servedIds]
    if missing:
        raise RuntimeError(
            f"Requested model(s) {missing} not served at {modelsUrl}. Served models: {servedIds}"
        )
    logger.info("Verified vLLM endpoint %s | served models: %s", baseUrl, servedIds)
    return servedIds


def loadTimingLog(timingPath: Path) -> dict[str, dict[str, dict[str, object]]]:
    """Load persisted wall-clock timing records if present."""
    if not timingPath.is_file():
        return {}
    try:
        data = json.loads(timingPath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def saveTimingLog(timingPath: Path, records: dict[str, dict[str, dict[str, object]]]) -> None:
    """Persist per-run per-clip wall-clock timing records as formatted JSON."""
    timingPath.parent.mkdir(parents=True, exist_ok=True)
    timingPath.write_text(json.dumps(records, indent=2), encoding="utf-8")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI flags for resumable held-out Qwen Base vs. LoRA SFT evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run resumable 3-pass Base vs. LoRA SFT evaluation across the 12 held-out "
            "validation clips via an OpenAI-compatible vLLM endpoint and export benchmarks."
        )
    )
    parser.add_argument(
        "--base-url",
        type=str,
        required=True,
        help="OpenAI-compatible vLLM base URL (e.g., https://xxx.trycloudflare.com/v1).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="qwen2.5-vl-7b",
        help="Served base model identifier on vLLM (default: qwen2.5-vl-7b).",
    )
    parser.add_argument(
        "--lora-model",
        type=str,
        default="qwen2.5-vl-7b-ego-lora",
        help="Served LoRA adapter model identifier on vLLM (default: qwen2.5-vl-7b-ego-lora).",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip evaluating the zero-shot base model arm.",
    )
    parser.add_argument(
        "--skip-lora",
        action="store_true",
        help="Skip evaluating the fine-tuned LoRA SFT model arm.",
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Optional subset of clip IDs (e.g., --clips S1) overriding the 12 val clips.",
    )
    parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=1.50,
        help="Colab GPU hourly rate in USD used to compute local GPU $/h (default: 1.50).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run clips even if the target run_name already exists in SQLite.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to sft_dataset_manifest.json defining val_clip_ids.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Data directory holding cached assets and annotations.sqlite3.",
    )
    return parser


def computeRunGpuHourlyUsd(
    entries: list[PairwiseRunEvaluation],
    timingRecords: dict[str, dict[str, object]],
    gpuHourlyUsd: float,
) -> tuple[float, float]:
    """Compute (effective_gpu_usd_per_hr, total_wall_seconds) across a run's evaluated clips."""
    totalDurationS = sum(e.clipDurationSeconds for e in entries)
    totalWallS = 0.0
    for entry in entries:
        rec = timingRecords.get(entry.clipId)
        wall = float(rec.get("wall_seconds", 0.0)) if rec else 0.0
        if wall <= 0.0:
            wall = float(entry.telemetry.latencySeconds)
        totalWallS += wall
    if totalDurationS <= 0.0 or totalWallS <= 0.0:
        return 0.0, totalWallS
    hoursPerVideoHour = totalWallS / totalDurationS
    return round(hoursPerVideoHour * gpuHourlyUsd, 4), round(totalWallS, 2)


def printComparisonSummary(
    report: BenchmarkSuiteReport,
    timingRecords: dict[str, dict[str, dict[str, object]]],
    gpuHourlyUsd: float,
    targetRunNames: list[str],
) -> None:
    """Print side-by-side summary table comparing Base, LoRA, and Gemini 4 Carbon."""
    byRun: dict[str, list[PairwiseRunEvaluation]] = {}
    for entry in report.entries:
        byRun.setdefault(entry.candidateRunName, []).append(entry)

    orderedRuns: list[str] = []
    for name in [*targetRunNames, CARBON_REFERENCE_RUN]:
        if name in byRun and name not in orderedRuns:
            orderedRuns.append(name)

    header = (
        f"{'Run Name':<32} | {'N':>2} | {'Sem F1':>7} | {'PSJ':>7} | "
        f"{'F1@0.50':>7} | {'F1@0.75':>7} | {'Bnd Err':>7} | {'Cost/h':>9}"
    )
    print("\n" + "=" * len(header))
    print(f"Summary — {report.suiteName} (match_mode={report.matchMode})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for runName in orderedRuns:
        rows = byRun[runName]
        semF1 = statistics.mean(r.actionMetrics.semanticF1 for r in rows)
        psj = statistics.mean(r.actionMetrics.permissibleSubsegmentJaccard for r in rows)
        f150 = statistics.mean(r.actionMetrics.f1At50 for r in rows)
        f175 = statistics.mean(r.actionMetrics.f1At75 for r in rows)
        bndErr = statistics.mean(r.actionMetrics.meanBoundaryErrorSeconds for r in rows)

        if runName == CARBON_REFERENCE_RUN:
            apiCostHr = statistics.mean(
                r.telemetry.costPerHourUsd or (r.telemetry.costPerMinuteUsd * 60.0)
                for r in rows
            )
            costStr = f"${apiCostHr:.2f}*"
        else:
            gpuCostHr, _ = computeRunGpuHourlyUsd(
                rows, timingRecords.get(runName, {}), gpuHourlyUsd
            )
            costStr = f"${gpuCostHr:.2f}" if gpuCostHr > 0 else "N/A"

        print(
            f"{runName:<32} | {len(rows):>2} | {semF1:>6.2f}% | {psj:>6.2f}% | "
            f"{f150:>6.2f}% | {f175:>6.2f}% | {bndErr:>6.2f}s | {costStr:>9}"
        )

    print("-" * len(header))
    print(f"* API cost for {CARBON_REFERENCE_RUN}; GPU $/h computed @ ${gpuHourlyUsd:.2f}/hr Colab rate.\n")


def runCli(argv: list[str] | None = None) -> int:
    """Execute resumable Qwen validation annotations, persist suite, and export tables."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)
    targetClips = loadValClipIds(args.manifest.resolve(), args.clips)

    specs: list[ModelEvalSpec] = []
    if not args.skip_lora:
        specs.append(
            ModelEvalSpec(
                runName="qwen2.5-vl-7b-ego-lora-3pass",
                modelId=args.lora_model,
                paradigm="qwen-vl-sft",
            )
        )
    if not args.skip_base:
        specs.append(
            ModelEvalSpec(
                runName="qwen2.5-vl-7b-zeroshot-3pass",
                modelId=args.base_model,
                paradigm="agent-multi-pass",
            )
        )

    if specs:
        verifyEndpointModels(args.base_url, [s.modelId for s in specs])

    timingPath = DEFAULT_EXPORTS_DIR / "qwen_val12_timing.json"
    timingRecords = loadTimingLog(timingPath)

    session = SessionLocal()
    try:
        repository = ClipRepository(session)
        tactileRepository = TactileRepository(session)
        clipService = ClipManagementService(repository)
        tactileService = TactileSignalService(repository, tactileRepository)
        ingestionService = VideoIngestionService(artifactsRootDir=args.artifacts_dir.resolve())

        failedRuns: list[tuple[str, str, str]] = []
        for spec in specs:
            provider = OpenAiCompatibleVisionProvider(
                modelName=spec.modelId,
                baseUrl=args.base_url,
                useStreaming=True,
            )
            orchestrator = AnnotationOrchestratorService(
                clipService=clipService,
                ingestionService=ingestionService,
                provider=provider,
                artifactsRootDir=args.artifacts_dir.resolve(),
                tactileService=tactileService,
            )
            runTimings = timingRecords.setdefault(spec.runName, {})

            for idx, clipId in enumerate(targetClips, start=1):
                clip = repository.getClipById(clipId)
                if clip is None:
                    raise RuntimeError(f"Clip {clipId} not found in SQLite database.")
                alreadyExists = any(r.runName == spec.runName for r in clip.runs)
                if alreadyExists and not args.force:
                    logger.info(
                        "[%s] (%d/%d) Skipping %s — run already in SQLite (use --force to re-run).",
                        spec.runName,
                        idx,
                        len(targetClips),
                        clipId,
                    )
                    continue

                logger.info(
                    "[%s] (%d/%d) Annotating %s (%.1fs) via %s...",
                    spec.runName,
                    idx,
                    len(targetClips),
                    clipId,
                    clip.durationSeconds,
                    spec.modelId,
                )
                jobConfig = AnnotationJobConfig(
                    clipId=clipId,
                    runName=spec.runName,
                    paradigm=spec.paradigm,
                    resolutionTier="640x360",
                    useContactSheets=True,
                    contactSheetGridTag="2x6@2fps",
                    tactileMode="none",
                    enableHighFreqRefinement=True,
                    verifyHash=True,
                )
                t0 = time.perf_counter()
                try:
                    completedRun = orchestrator.executeAnnotationJob(jobConfig)
                except Exception as exc:
                    errMsg = f"{type(exc).__name__}: {exc}"
                    logger.exception(
                        "[%s] Failed %s (%s) — continuing remaining clips.",
                        spec.runName,
                        clipId,
                        errMsg,
                    )
                    failedRuns.append((spec.runName, clipId, errMsg))
                    runTimings[clipId] = {
                        "model_id": spec.modelId,
                        "paradigm": spec.paradigm,
                        "clip_duration_s": round(clip.durationSeconds, 3),
                        "error": errMsg,
                        "failed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    saveTimingLog(timingPath, timingRecords)
                    continue

                wallSeconds = round(time.perf_counter() - t0, 3)

                runTimings[clipId] = {
                    "model_id": spec.modelId,
                    "paradigm": spec.paradigm,
                    "clip_duration_s": round(clip.durationSeconds, 3),
                    "wall_seconds": wallSeconds,
                    "api_latency_s": round(completedRun.telemetry.latencySeconds, 3),
                    "prompt_tokens": completedRun.telemetry.promptTokens,
                    "completion_tokens": completedRun.telemetry.completionTokens,
                    "images_sent": completedRun.telemetry.imageInputCount,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                saveTimingLog(timingPath, timingRecords)
                logger.info(
                    "[%s] Completed %s in %.2fs (actions=%d, subtasks=%d)",
                    spec.runName,
                    clipId,
                    wallSeconds,
                    len(completedRun.actions),
                    len(completedRun.subtasks),
                )

        benchService = BenchmarkEvaluationService(
            clipRepository=repository,
            benchmarkRepository=BenchmarkRepository(session),
        )
        try:
            report = benchService.runAndPersistSuite(
                suiteName=SUITE_NAME,
                clipIds=targetClips,
                matchMode="llm_judge",
            )
        except ValueError as exc:
            logger.warning("Benchmark suite skipped: %s", exc)
            report = None

        if report is not None and report.entries:
            DEFAULT_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            csvPath = DEFAULT_EXPORTS_DIR / "qwen_lora_val12_comparison.csv"
            mdPath = DEFAULT_EXPORTS_DIR / "qwen_lora_val12_comparison.md"
            texPath = DEFAULT_EXPORTS_DIR / "qwen_lora_val12_comparison.tex"

            csvPath.write_text(benchService.formatSuiteAsCsv(report), encoding="utf-8")
            mdPath.write_text(benchService.formatSuiteAsMarkdown(report), encoding="utf-8")
            texPath.write_text(benchService.formatSuiteAsLatexBooktabs(report), encoding="utf-8")

            logger.info("Exported %s, %s, %s", csvPath.name, mdPath.name, texPath.name)
            printComparisonSummary(
                report=report,
                timingRecords=timingRecords,
                gpuHourlyUsd=args.gpu_hourly_usd,
                targetRunNames=[s.runName for s in specs]
                or ["qwen2.5-vl-7b-ego-lora-3pass", "qwen2.5-vl-7b-zeroshot-3pass"],
            )
        else:
            logger.warning("No benchmark entries available to export for clips: %s", targetClips)

        if failedRuns:
            print("=== FAILED RUNS SUMMARY ===")
            for runName, clipId, errMsg in failedRuns:
                print(f"  - {runName} | {clipId}: {errMsg}")
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
