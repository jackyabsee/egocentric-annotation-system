"""Reproducible Step 3 Selective HITL Audit CLI over the 12 held-out validation clips."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import random
import statistics
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.annotations import AnnotationRunPayload, ClipRecord
from app.schema.benchmarks import PairwiseRunEvaluation
from app.service.benchmark import BenchmarkEvaluationService
from app.service.hitl import SelectiveHitlAuditService, SpanRiskScore

logger = logging.getLogger("cli.run_step3_hitl_audit")

DEFAULT_MANIFEST_PATH = (
    BACKEND_ROOT.parent / "data" / "sft_qwen2_5_vl" / "sft_dataset_manifest.json"
)
DEFAULT_EXPORTS_DIR = BACKEND_ROOT.parent / "data" / "exports"
SECONDARY_RUN_NAMES: tuple[str, ...] = ("gemini-4-carbon-agent", "gemini-3.8-flash-agent")
BUDGET_PERCENTAGES: tuple[int, ...] = (0, 10, 20, 30, 50, 100)
PERSIST_BUDGETS: dict[int, str] = {
    20: "ours-3pass-step3-hitl-20pct",
    30: "ours-3pass-step3-hitl-30pct",
}
RANDOM_SEEDS: tuple[int, ...] = tuple(range(100, 120))  # 20 seeds

CLIP_SCENES: dict[str, str] = {
    "S1": "Home Kitchen",
    "S4": "Nursery Gardening",
    "S8": "Laundry & Tidying",
    "S12": "Lab & Electronics",
    "S16": "Home Kitchen",
    "S20": "Baking & Pastry",
    "S24": "Furniture Assembly",
    "T3": "Two-wheeler Repair Shop",
    "T7": "Snack Shop",
    "T11": "Snack Shop",
    "T15": "Two-wheeler Repair Shop",
    "T19": "Community Space",
}


def _getRunOrRaise(clip: ClipRecord, runName: str) -> AnnotationRunPayload:
    """Return named run under clip or raise KeyError."""
    match = next((r for r in clip.runs if r.runName == runName), None)
    if match is None:
        raise KeyError(f"Clip {clip.clipId} missing expected run '{runName}'")
    return match


def _primaryRunNameForClip(clipId: str) -> str:
    """Select the Step 2 baseline run name for vision-only S or real-glove T clips."""
    return (
        "ours-3pass-2x6-10fps-carbon-tac-calibrated-vocab"
        if clipId.startswith("T")
        else "ours-3pass-2x6-10fps-carbon-vocab"
    )


def _aggregateEvals(evals: list[PairwiseRunEvaluation]) -> dict[str, float]:
    """Compute arithmetic mean metrics across the 12 held-out clips."""
    n = max(1, len(evals))
    return {
        "sem_f1": round(sum(e.actionMetrics.semanticF1 for e in evals) / n, 2),
        "psj": round(sum(e.actionMetrics.permissibleSubsegmentJaccard for e in evals) / n, 2),
        "act_f50": round(sum(e.actionMetrics.f1At50 for e in evals) / n, 2),
        "act_f75": round(sum(e.actionMetrics.f1At75 for e in evals) / n, 2),
        "bnd_err": round(sum(e.actionMetrics.meanBoundaryErrorSeconds for e in evals) / n, 3),
        "hand_acc": round(sum(e.actionMetrics.handAccuracy for e in evals) / n, 2),
        "bimanual_f1": round(sum(e.actionMetrics.bimanualAttributionF1 for e in evals) / n, 2),
    }


def _evaluateSelectionBudget(
    clipData: dict[str, tuple[ClipRecord, AnnotationRunPayload, AnnotationRunPayload, dict[int, SpanRiskScore]]],
    valClipIds: list[str],
    selectedSet: set[tuple[str, int]],
    budgetPct: int,
    runLabel: str,
    benchService: BenchmarkEvaluationService,
) -> tuple[dict[str, float], list[PairwiseRunEvaluation], dict[str, int]]:
    """Run selective HITL audit for a selected span subset and score with unchanged llm_judge."""
    evals: list[PairwiseRunEvaluation] = []
    totals = {"flagged": 0, "edited": 0, "accepted": 0, "pruned": 0}
    for cid in valClipIds:
        clip, gtRun, primRun, scoreByIdx = clipData[cid]
        clipIndices = {idx for c, idx in selectedSet if c == cid}
        auditedRun, stats = SelectiveHitlAuditService.applySelectiveHitlAudit(
            clip=clip,
            primaryRun=primRun,
            referenceRun=gtRun,
            selectedActionIndices=clipIndices,
            newRunName=runLabel,
            budgetPct=budgetPct,
            scoreByIndex=scoreByIdx,
        )
        for key in totals:
            totals[key] += stats[key]
        evals.append(
            benchService.evaluatePair(
                clip=clip,
                referenceRun=gtRun,
                candidateRun=auditedRun,
                matchMode="llm_judge",
            )
        )
    return _aggregateEvals(evals), evals, totals


def main() -> None:
    """Execute GT-blind Uncertainty Gate scoring, Selective HITL sweep, persistence, and exports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    DEFAULT_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    valClipIds = [str(cid) for cid in manifest["val_clip_ids"]]

    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        benchRepo = BenchmarkRepository(session)
        tacRepo = TactileRepository(session)
        benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

        clipData: dict[
            str,
            tuple[ClipRecord, AnnotationRunPayload, AnnotationRunPayload, dict[int, SpanRiskScore]],
        ] = {}
        allScored: list[SpanRiskScore] = []
        allErrorFlags: list[int] = []
        sScored: list[SpanRiskScore] = []
        sErrorFlags: list[int] = []
        tScored: list[SpanRiskScore] = []
        tErrorFlags: list[int] = []
        totalDurationSec = 0.0
        totalGtActions = 0

        for cid in valClipIds:
            clip = clipRepo.getClipById(cid)
            if clip is None:
                raise KeyError(f"Missing clip {cid}")
            totalDurationSec += clip.durationSeconds
            gtRun = _getRunOrRaise(clip, "ground-truth-visual")
            totalGtActions += len(gtRun.actions)
            primRun = _getRunOrRaise(clip, _primaryRunNameForClip(cid))
            secRuns = [_getRunOrRaise(clip, secName) for secName in SECONDARY_RUN_NAMES]
            stream = tacRepo.getTactileStreamByClipId(cid)

            scoredSpans = SelectiveHitlAuditService.scoreRunSpans(
                clip=clip,
                primaryRun=primRun,
                secondaryRuns=secRuns,
                tactileStream=stream,
            )
            errFlags = SelectiveHitlAuditService.identifyGroundTruthErrorFlags(
                primaryRun=primRun,
                referenceRun=gtRun,
            )
            scoreByIdx = {sp.actionIndex: sp for sp in scoredSpans}
            clipData[cid] = (clip, gtRun, primRun, scoreByIdx)

            allScored.extend(scoredSpans)
            allErrorFlags.extend(errFlags)
            if cid.startswith("T"):
                tScored.extend(scoredSpans)
                tErrorFlags.extend(errFlags)
            else:
                sScored.extend(scoredSpans)
                sErrorFlags.extend(errFlags)

        capAll = SelectiveHitlAuditService.computeErrorCaptureMetrics(allScored, allErrorFlags)
        capS = SelectiveHitlAuditService.computeErrorCaptureMetrics(sScored, sErrorFlags)
        capT = SelectiveHitlAuditService.computeErrorCaptureMetrics(tScored, tErrorFlags)

        rankedGlobal = sorted(allScored, key=lambda s: s.riskScore, reverse=True)
        nTotalSpans = len(rankedGlobal)

        sweepRows: list[dict[str, object]] = []
        perClipByBudget: dict[int, dict[str, PairwiseRunEvaluation]] = {}
        persistedCounts: dict[int, dict[str, int]] = {}

        for pct in BUDGET_PERCENTAGES:
            k = 0 if pct == 0 else (nTotalSpans if pct == 100 else max(1, round(pct / 100.0 * nTotalSpans)))
            selectedUg = {(sp.clipId, sp.actionIndex) for sp in rankedGlobal[:k]}
            ugStats, ugEvals, ugCounts = _evaluateSelectionBudget(
                clipData=clipData,
                valClipIds=valClipIds,
                selectedSet=selectedUg,
                budgetPct=pct,
                runLabel=f"step3-uncgate-{pct}pct",
                benchService=benchService,
            )
            if pct in (0, 20, 30, 100):
                perClipByBudget[pct] = {ev.clipId: ev for ev in ugEvals}

            productivePct = (
                round(100.0 * (ugCounts["edited"] + ugCounts["pruned"]) / max(1, ugCounts["flagged"]), 1)
                if ugCounts["flagged"] > 0
                else 0.0
            )
            reductionFactor = round(nTotalSpans / max(1, k), 2) if k > 0 else float("inf")
            sweepRows.append(
                {
                    "budget_pct": pct,
                    "method": "Uncertainty-Gated (Ours)",
                    "k_spans": k,
                    "sem_f1": ugStats["sem_f1"],
                    "sem_f1_std": 0.0,
                    "psj": ugStats["psj"],
                    "act_f50": ugStats["act_f50"],
                    "act_f50_std": 0.0,
                    "act_f75": ugStats["act_f75"],
                    "bnd_err": ugStats["bnd_err"],
                    "hand_acc": ugStats["hand_acc"],
                    "bimanual_f1": ugStats["bimanual_f1"],
                    "edited": ugCounts["edited"],
                    "accepted": ugCounts["accepted"],
                    "pruned": ugCounts["pruned"],
                    "productive_pct": productivePct,
                    "reduction_x": reductionFactor,
                }
            )

            # Persist 20% and 30% Uncertainty-Gated runs to SQLite for Workbench inspection
            if pct in PERSIST_BUDGETS:
                targetRunName = PERSIST_BUDGETS[pct]
                for cid in valClipIds:
                    clip, gtRun, primRun, scoreByIdx = clipData[cid]
                    clipIndices = {idx for c, idx in selectedUg if c == cid}
                    auditedRun, _ = SelectiveHitlAuditService.applySelectiveHitlAudit(
                        clip=clip,
                        primaryRun=primRun,
                        referenceRun=gtRun,
                        selectedActionIndices=clipIndices,
                        newRunName=targetRunName,
                        budgetPct=pct,
                        scoreByIndex=scoreByIdx,
                    )
                    clipRepo.saveAnnotationRun(auditedRun)
                persistedCounts[pct] = ugCounts

            # Random(20) baseline at intermediate budgets
            if 0 < pct < 100:
                seedMetrics: list[dict[str, float]] = []
                allKeys = [(sp.clipId, sp.actionIndex) for sp in allScored]
                for seed in RANDOM_SEEDS:
                    rng = random.Random(seed)
                    randSel = set(rng.sample(allKeys, k))
                    rStats, _, _ = _evaluateSelectionBudget(
                        clipData=clipData,
                        valClipIds=valClipIds,
                        selectedSet=randSel,
                        budgetPct=pct,
                        runLabel=f"step3-random-{pct}pct-seed{seed}",
                        benchService=benchService,
                    )
                    seedMetrics.append(rStats)

                def _meanKey(mKey: str, digits: int = 2) -> float:
                    return round(statistics.mean(item[mKey] for item in seedMetrics), digits)

                def _stdKey(mKey: str, digits: int = 2) -> float:
                    return round(statistics.stdev(item[mKey] for item in seedMetrics), digits)

                sweepRows.append(
                    {
                        "budget_pct": pct,
                        "method": "Random Baseline (20 seeds)",
                        "k_spans": k,
                        "sem_f1": _meanKey("sem_f1"),
                        "sem_f1_std": _stdKey("sem_f1"),
                        "psj": _meanKey("psj"),
                        "act_f50": _meanKey("act_f50"),
                        "act_f50_std": _stdKey("act_f50"),
                        "act_f75": _meanKey("act_f75"),
                        "bnd_err": _meanKey("bnd_err", 3),
                        "hand_acc": _meanKey("hand_acc"),
                        "bimanual_f1": _meanKey("bimanual_f1"),
                        "edited": "-",
                        "accepted": "-",
                        "pruned": "-",
                        "productive_pct": "-",
                        "reduction_x": reductionFactor,
                    }
                )

        # Console summary
        print("\n=== STEP 3: UNCERTAINTY GATE ERROR CAPTURE (12 HELD-OUT CLIPS) ===")
        print(
            f"Corpus: {len(valClipIds)} clips | {totalDurationSec / 60.0:.2f} min | "
            f"{totalGtActions} GT actions | {nTotalSpans} Step 2 predicted spans"
        )
        print(
            f"All-12  : AUROC={capAll['auroc']:.3f} | BaseErr={capAll['baseline_error_rate_pct']:.1f}% | "
            f"P@20%={capAll['error_precision_at_20']:.1f}% ({capAll['enrichment_at_20']:.2f}x) | "
            f"P@30%={capAll['error_precision_at_30']:.1f}% ({capAll['enrichment_at_30']:.2f}x)"
        )
        print(
            f"S-7     : AUROC={capS['auroc']:.3f} | BaseErr={capS['baseline_error_rate_pct']:.1f}% | "
            f"P@20%={capS['error_precision_at_20']:.1f}% | P@30%={capS['error_precision_at_30']:.1f}%"
        )
        print(
            f"T-5     : AUROC={capT['auroc']:.3f} | BaseErr={capT['baseline_error_rate_pct']:.1f}% | "
            f"P@20%={capT['error_precision_at_20']:.1f}% | P@30%={capT['error_precision_at_30']:.1f}%"
        )
        print("\n=== BUDGET SWEEP (match_mode=llm_judge) ===")
        for row in sweepRows:
            print(
                f"{int(row['budget_pct']):3d}% | {str(row['method']):26s} | k={int(row['k_spans']):3d} | "
                f"SemF1={float(row['sem_f1']):5.2f}% | F1@50={float(row['act_f50']):5.2f}% | "
                f"F1@75={float(row['act_f75']):5.2f}% | Bnd={float(row['bnd_err']):5.3f}s | "
                f"Hand={float(row['hand_acc']):5.2f}% | Prod%={row['productive_pct']}"
            )

        # Export 1: CSV
        csvPath = DEFAULT_EXPORTS_DIR / "step3_selective_hitl_audit_val12.csv"
        with csvPath.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "row_type",
                    "clip_id",
                    "scene",
                    "budget_pct",
                    "method",
                    "k_spans",
                    "sem_f1_pct",
                    "sem_f1_std",
                    "psj_pct",
                    "act_f1_50_pct",
                    "act_f1_50_std",
                    "act_f1_75_pct",
                    "bnd_err_s",
                    "hand_acc_pct",
                    "bimanual_f1_pct",
                    "edited",
                    "accepted",
                    "pruned",
                    "productive_audit_pct",
                ]
            )
            for row in sweepRows:
                writer.writerow(
                    [
                        "sweep_summary",
                        "VAL-12",
                        "All 12 Held-Out Clips",
                        row["budget_pct"],
                        row["method"],
                        row["k_spans"],
                        row["sem_f1"],
                        row["sem_f1_std"],
                        row["psj"],
                        row["act_f50"],
                        row["act_f50_std"],
                        row["act_f75"],
                        row["bnd_err"],
                        row["hand_acc"],
                        row["bimanual_f1"],
                        row["edited"],
                        row["accepted"],
                        row["pruned"],
                        row["productive_pct"],
                    ]
                )
            for pct in (0, 20, 30, 100):
                for cid in valClipIds:
                    ev = perClipByBudget[pct][cid]
                    writer.writerow(
                        [
                            "per_clip",
                            cid,
                            CLIP_SCENES.get(cid, "Other"),
                            pct,
                            "Uncertainty-Gated (Ours)",
                            "",
                            round(ev.actionMetrics.semanticF1, 2),
                            "",
                            round(ev.actionMetrics.permissibleSubsegmentJaccard, 2),
                            round(ev.actionMetrics.f1At50, 2),
                            "",
                            round(ev.actionMetrics.f1At75, 2),
                            round(ev.actionMetrics.meanBoundaryErrorSeconds, 3),
                            round(ev.actionMetrics.handAccuracy, 2),
                            round(ev.actionMetrics.bimanualAttributionF1, 2),
                            "",
                            "",
                            "",
                            "",
                        ]
                    )

        # Export 2: Markdown report
        ugByPct = {
            int(r["budget_pct"]): r
            for r in sweepRows
            if r["method"] == "Uncertainty-Gated (Ours)"
        }
        rndByPct = {
            int(r["budget_pct"]): r
            for r in sweepRows
            if r["method"] == "Random Baseline (20 seeds)"
        }
        mdLines = [
            "# Week 4 Step 3: Selective HITL Audit on Held-Out Validation Set (`n=12` Clips)",
            "",
            (
                f"Evaluation of the GT-blind Multi-Signal Uncertainty Gate across the 12 scene-disjoint "
                f"held-out clips (`S1, S4, S8, S12, S16, S20, S24, T3, T7, T11, T15, T19`; `{totalDurationSec / 60.0:.2f} min`, "
                f"`{totalGtActions}` GT actions, `{nTotalSpans}` Step 2 predicted spans) under `match_mode=llm_judge` "
                f"with **\\$0.00 extra VLM API cost**."
            ),
            "",
            "## 1. GT-Blind Uncertainty Gate Error-Capture Performance",
            "",
            "| Cohort | Spans (`n`) | Baseline Error Rate | Gate AUROC | Error Prec@10% | Error Prec@20% | Error Prec@30% | Enrichment@20% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| All Held-Out (`n=12`) | {int(capAll['total_spans'])} | "
                f"{capAll['baseline_error_rate_pct']:.1f}% | **{capAll['auroc']:.3f}** | "
                f"{capAll['error_precision_at_10']:.1f}% | **{capAll['error_precision_at_20']:.1f}%** | "
                f"**{capAll['error_precision_at_30']:.1f}%** | **{capAll['enrichment_at_20']:.2f}x** |"
            ),
            (
                f"| Vision-Only (`S`, `n=7`) | {int(capS['total_spans'])} | "
                f"{capS['baseline_error_rate_pct']:.1f}% | {capS['auroc']:.3f} | "
                f"{capS['error_precision_at_10']:.1f}% | {capS['error_precision_at_20']:.1f}% | "
                f"{capS['error_precision_at_30']:.1f}% | {capS['enrichment_at_20']:.2f}x |"
            ),
            (
                f"| Real-Glove (`T`, `n=5`) | {int(capT['total_spans'])} | "
                f"{capT['baseline_error_rate_pct']:.1f}% | {capT['auroc']:.3f} | "
                f"{capT['error_precision_at_10']:.1f}% | {capT['error_precision_at_20']:.1f}% | "
                f"{capT['error_precision_at_30']:.1f}% | {capT['enrichment_at_20']:.2f}x |"
            ),
            "",
            "## 2. Selective HITL Audit Budget Sweep (`Uncertainty-Gated` vs. `Random(20)` Control)",
            "",
            "| Review Budget | Routing Method | Audited Spans | Sem F1 (%) | Act F1@50 (%) | Act F1@75 (%) | Bnd Err (s) | Hand Acc (%) | Productive Audit (%) | Span Effort Reduction |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in sweepRows:
            semStr = (
                f"{float(r['sem_f1']):.2f} ± {float(r['sem_f1_std']):.2f}"
                if float(r["sem_f1_std"]) > 0.0
                else f"{float(r['sem_f1']):.2f}"
            )
            f50Str = (
                f"{float(r['act_f50']):.2f} ± {float(r['act_f50_std']):.2f}"
                if float(r["act_f50_std"]) > 0.0
                else f"{float(r['act_f50']):.2f}"
            )
            redStr = (
                "No Review (Auto)"
                if int(r["budget_pct"]) == 0
                else ("1.0x (Full Manual)" if int(r["budget_pct"]) == 100 else f"{float(r['reduction_x']):.2f}x")
            )
            prodStr = "-" if r["productive_pct"] == "-" else f"{float(r['productive_pct']):.1f}%"
            mdLines.append(
                f"| {int(r['budget_pct'])}% | {r['method']} | {int(r['k_spans'])}/{nTotalSpans} | "
                f"{semStr} | {f50Str} | {float(r['act_f75']):.2f} | {float(r['bnd_err']):.3f} | "
                f"{float(r['hand_acc']):.2f} | {prodStr} | {redStr} |"
            )

        ug20, rnd20 = ugByPct[20], rndByPct[20]
        ug30, rnd30 = ugByPct[30], rndByPct[30]
        ug0, ug100 = ugByPct[0], ugByPct[100]
        mdLines.extend(
            [
                "",
                "### Key Pareto Findings",
                "",
                (
                    f"- **20% Budget (`{int(ug20['k_spans'])}/{nTotalSpans}` spans, `5.00x` span-review reduction):** "
                    f"`Act F1@0.50` jumps **`{float(ug0['act_f50']):.2f}% -> {float(ug20['act_f50']):.2f}%`** "
                    f"(`{float(ug20['act_f50']) - float(ug0['act_f50']):+.2f}%`), beating Random(20) by "
                    f"**`{float(ug20['act_f50']) - float(rnd20['act_f50']):+.2f}%`**, with "
                    f"**`{float(ug20['productive_pct']):.1f}%`** of inspected spans requiring actual correction/pruning."
                ),
                (
                    f"- **30% Budget (`{int(ug30['k_spans'])}/{nTotalSpans}` spans, `3.33x` span-review reduction):** "
                    f"`Act F1@0.50` reaches **`{float(ug30['act_f50']):.2f}%`** (`+{float(ug30['act_f50']) - float(ug0['act_f50']):.2f}%` over 0%), "
                    f"beating Random(20) by **`{float(ug30['act_f50']) - float(rnd30['act_f50']):+.2f}%`**, while reducing `Boundary Error` "
                    f"from `{float(ug0['bnd_err']):.3f} s -> {float(ug30['bnd_err']):.3f} s` and lifting `Hand Acc` from "
                    f"`{float(ug0['hand_acc']):.2f}% -> {float(ug30['hand_acc']):.2f}%`."
                ),
                (
                    f"- **Persisted Workbench Runs:** Saved `ours-3pass-step3-hitl-20pct` (`edited={persistedCounts[20]['edited']}`, "
                    f"`pruned={persistedCounts[20]['pruned']}`, `accepted={persistedCounts[20]['accepted']}`) and "
                    f"`ours-3pass-step3-hitl-30pct` (`edited={persistedCounts[30]['edited']}`, `pruned={persistedCounts[30]['pruned']}`, "
                    f"`accepted={persistedCounts[30]['accepted']}`) into `annotations.sqlite3` with full `SegmentRevisionEntry` trails."
                ),
                f"- **Upper Bound (`100%` Review):** Auditing all `{nTotalSpans}` spans yields `Act F1@0.50 = {float(ug100['act_f50']):.2f}%`, `Boundary Error = {float(ug100['bnd_err']):.3f} s`, `Hand Acc = {float(ug100['hand_acc']):.2f}%` (remaining gap reflects `{totalGtActions - nTotalSpans}` unsplit/missed GT actions outside the candidate span pool).",
                "",
                "## 3. Per-Clip Progression (`0% -> 20% -> 30% -> 100%` Uncertainty-Gated Audit)",
                "",
                "| Clip | Scene | 0% Sem F1 | 20% Sem F1 | 30% Sem F1 | 0% F1@50 | 20% F1@50 | 30% F1@50 | 100% F1@50 | 0% Bnd (s) | 30% Bnd (s) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cid in valClipIds:
            e0 = perClipByBudget[0][cid]
            e20 = perClipByBudget[20][cid]
            e30 = perClipByBudget[30][cid]
            e100 = perClipByBudget[100][cid]
            mdLines.append(
                f"| `{cid}` | {CLIP_SCENES[cid]} | "
                f"{e0.actionMetrics.semanticF1:.2f} | {e20.actionMetrics.semanticF1:.2f} | {e30.actionMetrics.semanticF1:.2f} | "
                f"{e0.actionMetrics.f1At50:.2f} | {e20.actionMetrics.f1At50:.2f} | {e30.actionMetrics.f1At50:.2f} | "
                f"{e100.actionMetrics.f1At50:.2f} | {e0.actionMetrics.meanBoundaryErrorSeconds:.3f} | "
                f"{e30.actionMetrics.meanBoundaryErrorSeconds:.3f} |"
            )

        mdPath = DEFAULT_EXPORTS_DIR / "step3_selective_hitl_audit_val12.md"
        mdPath.write_text("\n".join(mdLines) + "\n", encoding="utf-8")

        # Export 3: IEEE LaTeX three-line table
        texLines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Selective HITL Audit Budget Sweep on 12 Scene-Disjoint Held-Out Clips ($n=532$ predicted spans; \\texttt{llm\\_judge}).}",
            "\\label{tab:step3_selective_hitl_val12}",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "Budget & Routing Method & Sem F1 (\\%) & F1@50 (\\%) & F1@75 (\\%) & Bnd Err (s) & Hand (\\%) & Speedup \\\\",
            "\\midrule",
        ]
        for r in sweepRows:
            pct = int(r["budget_pct"])
            if pct in (0, 100):
                meth = "Auto Step 2 Baseline" if pct == 0 else "Full Manual Audit"
            elif r["method"].startswith("Uncertainty"):
                meth = "Uncertainty Gate (Ours)"
            else:
                meth = "Random Baseline (20 seeds)"
            spd = "No Review" if pct == 0 else ("1.00$\\times$" if pct == 100 else f"{float(r['reduction_x']):.2f}$\\times$")
            texLines.append(
                f"{pct}\\% & {meth} & {float(r['sem_f1']):.2f} & {float(r['act_f50']):.2f} & "
                f"{float(r['act_f75']):.2f} & {float(r['bnd_err']):.3f} & {float(r['hand_acc']):.2f} & {spd} \\\\"
            )
        texLines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        texPath = DEFAULT_EXPORTS_DIR / "step3_selective_hitl_audit_val12.tex"
        texPath.write_text("\n".join(texLines) + "\n", encoding="utf-8")

        logger.info("Persisted 20%%/30%% HITL runs and wrote 3 Step 3 exports to %s", DEFAULT_EXPORTS_DIR)
    finally:
        session.close()


if __name__ == "__main__":
    main()
