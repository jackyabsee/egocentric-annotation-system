"""Reproducible Step 2 paired ablation: calibrated real-glove fusion & Stage 9 vocabulary unification."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import statistics
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import BenchmarkRepository, ClipRepository, TactileRepository
from app.schema.annotations import AnnotationRunPayload, ClipRecord, SegmentSpan
from app.schema.benchmarks import PairwiseRunEvaluation
from app.service.benchmark import BenchmarkEvaluationService
from app.service.orchestrator import AnnotationOrchestratorService
from app.service.tactile import TactileSignalService

logger = logging.getLogger("cli.run_step2_calibrated_ablation")

DEFAULT_EXPORTS_DIR = BACKEND_ROOT.parent / "data" / "exports"
VISION_BASELINE_RUN = "ours-3pass-2x6-10fps-carbon"
WEEK3_UNCALIBRATED_RUN = "ours-3pass-2x6-10fps-carbon-tac-filtered"
CALIBRATED_RUN = "ours-3pass-2x6-10fps-carbon-tac-calibrated"
CALIBRATED_VOCAB_RUN = "ours-3pass-2x6-10fps-carbon-tac-calibrated-vocab"
VISION_VOCAB_RUN = "ours-3pass-2x6-10fps-carbon-vocab"

T_CLIP_SCENES: dict[str, str] = {
    "T1": "Snack Shop",
    "T2": "Snack Shop",
    "T3": "Two-wheeler Repair Shop",
    "T4": "Snack Shop",
    "T5": "Community Space",
    "T6": "Community Space",
    "T7": "Snack Shop",
    "T8": "Snack Shop",
    "T9": "Snack Shop",
    "T10": "Snack Shop",
    "T11": "Snack Shop",
    "T12": "Snack Shop",
    "T13": "Snack Shop",
    "T14": "Snack Shop",
    "T15": "Two-wheeler Repair Shop",
    "T16": "Snack Shop",
    "T17": "Snack Shop",
    "T18": "Two-wheeler Repair Shop",
    "T19": "Community Space",
    "T20": "Snack Shop",
    "T21": "Snack Shop",
    "T22": "Snack Shop",
}

FURNITURE_CLIP_IDS: frozenset[str] = frozenset({"S9", "S14", "S24"})


def _getRunOrRaise(clip: ClipRecord, runName: str) -> AnnotationRunPayload:
    """Fetch named run under a clip or raise a descriptive KeyError."""
    match = next((r for r in clip.runs if r.runName == runName), None)
    if match is None:
        raise KeyError(f"Clip {clip.clipId} missing expected run '{runName}'")
    return match


def _buildDerivedRun(
    baseRun: AnnotationRunPayload,
    newRunName: str,
    *,
    applyCalibratedTactile: bool,
    applyVocabUnification: bool,
    tactileService: TactileSignalService,
) -> tuple[AnnotationRunPayload, int]:
    """Derive a clean Stage 9 / calibrated-glove variant without modifying Vision GT or API cost."""
    objects = list(baseRun.objects)
    subtasks = list(baseRun.subtasks)
    actions = list(baseRun.actions)
    promotedHands = 0

    extraStages = list(baseRun.telemetry.workflowStages)
    tactileMode = baseRun.telemetry.tactileMode

    if applyCalibratedTactile:
        stream = tactileService.getStreamForClip(baseRun.clipId)
        if stream is not None:
            actions, promotedHands = tactileService.stabilizeBimanualActions(stream, actions)
        tactileMode = "calibrated"
        if "calibrated_tactile_fusion" not in extraStages:
            extraStages.append("calibrated_tactile_fusion")

    if applyVocabUnification:
        objects, subtasks, actions = AnnotationOrchestratorService.unifyVocabulary(
            objects,
            subtasks,
            actions,
        )
        if "stage9_vocab_unification" not in extraStages:
            extraStages.append("stage9_vocab_unification")

    newTelemetry = baseRun.telemetry.model_copy(
        update={
            "tactileMode": tactileMode,
            "workflowStages": extraStages,
        }
    )
    derived = baseRun.model_copy(
        update={
            "runId": f"{baseRun.clipId}--{newRunName}",
            "runName": newRunName,
            "isGroundTruth": False,
            "objects": objects,
            "subtasks": subtasks,
            "actions": actions,
            "telemetry": newTelemetry,
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }
    )
    return derived, promotedHands


def _computeAggregateStats(evals: list[PairwiseRunEvaluation]) -> dict[str, float]:
    """Compute arithmetic means across all clip-level pairwise evaluations."""
    n = max(1, len(evals))
    return {
        "sem_f1": round(sum(e.actionMetrics.semanticF1 for e in evals) / n, 2),
        "psj": round(sum(e.actionMetrics.permissibleSubsegmentJaccard for e in evals) / n, 2),
        "sub_f50": round(sum(e.subtaskMetrics.f1At50 for e in evals) / n, 2),
        "act_f50": round(sum(e.actionMetrics.f1At50 for e in evals) / n, 2),
        "act_f75": round(sum(e.actionMetrics.f1At75 for e in evals) / n, 2),
        "bnd_err": round(sum(e.actionMetrics.meanBoundaryErrorSeconds for e in evals) / n, 3),
        "hand_acc": round(sum(e.actionMetrics.handAccuracy for e in evals) / n, 2),
        "bimanual_f1": round(sum(e.actionMetrics.bimanualAttributionF1 for e in evals) / n, 2),
        "cost_hr": round(sum(e.telemetry.costPerHourUsd for e in evals) / n, 4),
    }


def _computeBoutAndLagDiagnostics(
    tClips: list[ClipRecord],
    tactileService: TactileSignalService,
) -> dict[str, object]:
    """Measure raw/filtered/calibrated bout counts and physical onset/offset visuo-tactile lag."""
    totalSamples = 0
    rawBouts = 0
    filteredBouts = 0
    calibratedBouts = 0
    onsetLags: list[float] = []
    offsetLags: list[float] = []

    for clip in tClips:
        stream = tactileService.getStreamForClip(clip.clipId)
        gtRun = _getRunOrRaise(clip, "ground-truth-visual")
        if stream is None:
            continue

        totalSamples += len(stream.samples)
        rawBouts += len(stream.rawContactBouts)
        filteredBouts += len(stream.filteredContactBouts)
        calBouts = tactileService.extractCalibratedContactBouts(stream)
        calibratedBouts += len(calBouts)

        times, leftOn, rightOn, _, _ = tactileService.computeCalibratedActivityMasks(stream)
        combinedOn = [bool(leftOn[i] or rightOn[i]) for i in range(len(times))]
        onsets = [
            float(times[i])
            for i in range(1, len(times))
            if combinedOn[i] and not combinedOn[i - 1]
        ]
        offsets = [
            float(times[i])
            for i in range(1, len(times))
            if (not combinedOn[i]) and combinedOn[i - 1]
        ]

        for act in gtRun.actions:
            if onsets and act.startSeconds > 0.2:
                nearOn = min(onsets, key=lambda t: abs(t - act.startSeconds))
                if abs(nearOn - act.startSeconds) <= 1.5:
                    onsetLags.append(nearOn - act.startSeconds)
            if offsets and act.endSeconds < clip.durationSeconds - 0.2:
                nearOff = min(offsets, key=lambda t: abs(t - act.endSeconds))
                if abs(nearOff - act.endSeconds) <= 1.5:
                    offsetLags.append(nearOff - act.endSeconds)

    def _lagStats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"n": 0, "mean": 0.0, "median": 0.0, "q25": 0.0, "q75": 0.0}
        ordered = sorted(vals)
        q25 = ordered[max(0, int(0.25 * (len(ordered) - 1)))]
        q75 = ordered[min(len(ordered) - 1, int(0.75 * (len(ordered) - 1)))]
        return {
            "n": len(vals),
            "mean": round(statistics.mean(vals), 3),
            "median": round(statistics.median(vals), 3),
            "q25": round(q25, 3),
            "q75": round(q75, 3),
        }

    reductionPct = (
        round(100.0 * (filteredBouts - calibratedBouts) / filteredBouts, 1)
        if filteredBouts > 0
        else 0.0
    )
    return {
        "total_samples": totalSamples,
        "raw_bouts": rawBouts,
        "filtered_bouts": filteredBouts,
        "calibrated_bouts": calibratedBouts,
        "bout_reduction_pct": reductionPct,
        "onset_lag": _lagStats(onsetLags),
        "offset_lag": _lagStats(offsetLags),
    }


def main() -> None:
    """Persist calibrated/vocab Step 2 runs, evaluate paired ablations, and write exports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    DEFAULT_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    session = SessionLocal()
    try:
        clipRepo = ClipRepository(session)
        benchRepo = BenchmarkRepository(session)
        tacRepo = TactileRepository(session)
        tacService = TactileSignalService(clipRepo, tacRepo)
        benchService = BenchmarkEvaluationService(clipRepo, benchRepo)

        tClipIds = [f"T{i}" for i in range(1, 23)]
        sClipIds = [f"S{i}" for i in range(1, 26)]

        totalPromotedHands = 0
        for cid in tClipIds:
            clip = clipRepo.getClipById(cid)
            if clip is None:
                raise KeyError(f"Missing clip {cid}")
            visRun = _getRunOrRaise(clip, VISION_BASELINE_RUN)

            calRun, promoted = _buildDerivedRun(
                visRun,
                CALIBRATED_RUN,
                applyCalibratedTactile=True,
                applyVocabUnification=False,
                tactileService=tacService,
            )
            totalPromotedHands += promoted
            clipRepo.saveAnnotationRun(calRun)

            calVocabRun, _ = _buildDerivedRun(
                visRun,
                CALIBRATED_VOCAB_RUN,
                applyCalibratedTactile=True,
                applyVocabUnification=True,
                tactileService=tacService,
            )
            clipRepo.saveAnnotationRun(calVocabRun)

        for cid in sClipIds:
            clip = clipRepo.getClipById(cid)
            if clip is None:
                raise KeyError(f"Missing clip {cid}")
            visRun = _getRunOrRaise(clip, VISION_BASELINE_RUN)
            vocabRun, _ = _buildDerivedRun(
                visRun,
                VISION_VOCAB_RUN,
                applyCalibratedTactile=False,
                applyVocabUnification=True,
                tactileService=tacService,
            )
            clipRepo.saveAnnotationRun(vocabRun)

        logger.info(
            "Saved Step 2 runs across T1-T22 (promoted %d single-hand spans to 'both') and S1-S25.",
            totalPromotedHands,
        )

        # Reload refreshed clips after saving runs
        tClips = [clipRepo.getClipById(cid) for cid in tClipIds]
        sClips = [clipRepo.getClipById(cid) for cid in sClipIds]
        tClipsValid = [c for c in tClips if c is not None]
        sClipsValid = [c for c in sClips if c is not None]

        tConditions = [
            ("Vision-Only (Week 3 Baseline)", "Vision-Only", VISION_BASELINE_RUN),
            ("Week 3 Uncalibrated Glove", "+ Raw/Filtered Glove", WEEK3_UNCALIBRATED_RUN),
            ("Week 4 Calibrated Glove (Ours)", "+ Calibrated Glove", CALIBRATED_RUN),
            ("Week 4 Calibrated Glove + Stage 9 Vocab", "+ Calibrated Glove + Vocab", CALIBRATED_VOCAB_RUN),
        ]
        evalByCondition: dict[str, list[PairwiseRunEvaluation]] = {}
        statsByCondition: dict[str, dict[str, float]] = {}
        for label, _, runName in tConditions:
            evals = [
                benchService.evaluatePair(
                    clip=clip,
                    referenceRun=_getRunOrRaise(clip, "ground-truth-visual"),
                    candidateRun=_getRunOrRaise(clip, runName),
                    matchMode="llm_judge",
                )
                for clip in tClipsValid
            ]
            evalByCondition[runName] = evals
            statsByCondition[runName] = _computeAggregateStats(evals)

        diag = _computeBoutAndLagDiagnostics(tClipsValid, tacService)

        # S1-S25 zero-regression evaluation
        sBaseEvals = [
            benchService.evaluatePair(
                clip=clip,
                referenceRun=_getRunOrRaise(clip, "ground-truth-visual"),
                candidateRun=_getRunOrRaise(clip, VISION_BASELINE_RUN),
                matchMode="llm_judge",
            )
            for clip in sClipsValid
        ]
        sVocabEvals = [
            benchService.evaluatePair(
                clip=clip,
                referenceRun=_getRunOrRaise(clip, "ground-truth-visual"),
                candidateRun=_getRunOrRaise(clip, VISION_VOCAB_RUN),
                matchMode="llm_judge",
            )
            for clip in sClipsValid
        ]
        sBaseStats = _computeAggregateStats(sBaseEvals)
        sVocabStats = _computeAggregateStats(sVocabEvals)

        furnBaseEvals = [e for e in sBaseEvals if e.clipId in FURNITURE_CLIP_IDS]
        furnVocabEvals = [e for e in sVocabEvals if e.clipId in FURNITURE_CLIP_IDS]
        furnBaseStats = _computeAggregateStats(furnBaseEvals)
        furnVocabStats = _computeAggregateStats(furnVocabEvals)

        # Print verification summary
        print("\n=== T1-T22 DIAGNOSTICS ===")
        print(
            f"Samples: {diag['total_samples']} | Raw Bouts: {diag['raw_bouts']} | "
            f"Week3 Filtered Bouts: {diag['filtered_bouts']} | "
            f"Week4 Calibrated Bouts: {diag['calibrated_bouts']} (-{diag['bout_reduction_pct']}%)"
        )
        print(f"Promoted bimanual spans: {totalPromotedHands}")
        print("Onset lag (tac - gt_start):", diag["onset_lag"])
        print("Offset lag (tac - gt_end):", diag["offset_lag"])
        print("\n=== T1-T22 PAIRED ABLATION SUMMARY (match_mode=llm_judge) ===")
        for label, _, runName in tConditions:
            st = statsByCondition[runName]
            print(
                f"{label:42s} | SemF1={st['sem_f1']:5.2f}% | PSJ={st['psj']:5.2f}% | "
                f"F1@50={st['act_f50']:5.2f}% | F1@75={st['act_f75']:5.2f}% | "
                f"Bnd={st['bnd_err']:.3f}s | Hand={st['hand_acc']:5.2f}% | $/hr={st['cost_hr']:.4f}"
            )

        print("\n=== S1-S25 ZERO-REGRESSION CHECK (match_mode=llm_judge) ===")
        print(
            f"S1-25 Baseline   : SemF1={sBaseStats['sem_f1']:5.2f}% | PSJ={sBaseStats['psj']:5.2f}% | "
            f"F1@50={sBaseStats['act_f50']:5.2f}% | Bnd={sBaseStats['bnd_err']:.3f}s | Hand={sBaseStats['hand_acc']:5.2f}%"
        )
        print(
            f"S1-25 VocabUnify : SemF1={sVocabStats['sem_f1']:5.2f}% | PSJ={sVocabStats['psj']:5.2f}% | "
            f"F1@50={sVocabStats['act_f50']:5.2f}% | Bnd={sVocabStats['bnd_err']:.3f}s | Hand={sVocabStats['hand_acc']:5.2f}%"
        )
        print(
            f"S9/14/24 Furn Base : SemF1={furnBaseStats['sem_f1']:5.2f}% | F1@50={furnBaseStats['act_f50']:5.2f}%"
        )
        print(
            f"S9/14/24 Furn Vocab: SemF1={furnVocabStats['sem_f1']:5.2f}% | F1@50={furnVocabStats['act_f50']:5.2f}%"
        )

        # Export 1: CSV
        csvPath = DEFAULT_EXPORTS_DIR / "step2_calibrated_tactile_vocab_ablation_t22.csv"
        with csvPath.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "row_type",
                    "clip_id",
                    "scene",
                    "condition",
                    "run_name",
                    "sem_f1_pct",
                    "psj_pct",
                    "sub_f1_50_pct",
                    "act_f1_50_pct",
                    "act_f1_75_pct",
                    "bnd_err_s",
                    "hand_acc_pct",
                    "bimanual_f1_pct",
                    "cost_per_hr_usd",
                ]
            )
            for label, _, runName in tConditions:
                st = statsByCondition[runName]
                writer.writerow(
                    [
                        "summary",
                        "T1-T22",
                        "All 3 Real-Glove Scenes",
                        label,
                        runName,
                        st["sem_f1"],
                        st["psj"],
                        st["sub_f50"],
                        st["act_f50"],
                        st["act_f75"],
                        st["bnd_err"],
                        st["hand_acc"],
                        st["bimanual_f1"],
                        st["cost_hr"],
                    ]
                )
            for label, _, runName in tConditions:
                for ev in evalByCondition[runName]:
                    writer.writerow(
                        [
                            "per_clip",
                            ev.clipId,
                            T_CLIP_SCENES.get(ev.clipId, "Other"),
                            label,
                            runName,
                            round(ev.actionMetrics.semanticF1, 2),
                            round(ev.actionMetrics.permissibleSubsegmentJaccard, 2),
                            round(ev.subtaskMetrics.f1At50, 2),
                            round(ev.actionMetrics.f1At50, 2),
                            round(ev.actionMetrics.f1At75, 2),
                            round(ev.actionMetrics.meanBoundaryErrorSeconds, 3),
                            round(ev.actionMetrics.handAccuracy, 2),
                            round(ev.actionMetrics.bimanualAttributionF1, 2),
                            round(ev.telemetry.costPerHourUsd, 4),
                        ]
                    )

        # Export 2: Markdown T1-T22 ablation report
        visSt = statsByCondition[VISION_BASELINE_RUN]
        w3St = statsByCondition[WEEK3_UNCALIBRATED_RUN]
        calSt = statsByCondition[CALIBRATED_RUN]
        cvSt = statsByCondition[CALIBRATED_VOCAB_RUN]

        mdLines = [
            "# Week 4 Step 2: Calibrated Real-Glove Visuo-Tactile Fusion & Stage 9 Vocabulary Unification (`T1`–`T22`)",
            "",
            (
                f"Paired within-video ablation across all 22 hardware-glove recordings (`T1`–`T22`, "
                f"`{diag['total_samples']:,}` `10.0 Hz` ticks across 3 real-glove scenes) evaluated with "
                "`match_mode=llm_judge` at **\\$0.00 extra VLM API cost**."
            ),
            "",
            "## 1. Signal Debouncing & Physical Phase-Lag Diagnostics",
            "",
            (
                f"- **Bout Fragmentation Reduction:** Raw ADC bouts = `{diag['raw_bouts']:,}`, "
                f"Week 3 uncalibrated filtered bouts = `{diag['filtered_bouts']:,}`, "
                f"Week 4 calibrated (palm-downweighted hysteresis + `0.50 s` gap bridge) bouts = "
                f"**`{diag['calibrated_bouts']:,}` (`-{diag['bout_reduction_pct']}%`)**."
            ),
            (
                f"- **Bimanual Hold Stabilization:** Promoted **`{totalPromotedHands}`** false single-hand "
                "visual spans to `'both'` based on sustained bilateral glove coverage while never demoting `'both'` spans."
            ),
            (
                f"- **Measured Visuo-Tactile Phase Lag:** Tactile onset vs. visual GT start median = "
                f"`{diag['onset_lag']['median']:+.3f} s` (`IQR [{diag['onset_lag']['q25']:+.3f} s, "
                f"{diag['onset_lag']['q75']:+.3f} s]`, `n={diag['onset_lag']['n']}`); tactile offset vs. "
                f"visual GT end median = `{diag['offset_lag']['median']:+.3f} s` (`IQR "
                f"[{diag['offset_lag']['q25']:+.3f} s, {diag['offset_lag']['q75']:+.3f} s]`, "
                f"`n={diag['offset_lag']['n']}`), explaining why blind tactile snapping increases visual boundary error."
            ),
            "",
            "## 2. Paired Within-Video Ablation Summary (`T1`–`T22`)",
            "",
            "| Configuration | Modality | Sem F1 | PSJ | Act F1@50 | Act F1@75 | Bnd Err (s) | Hand Acc (%) | Bimanual F1 | $/hr |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, mod, runName in tConditions:
            st = statsByCondition[runName]
            mdLines.append(
                f"| {label} | {mod} | {st['sem_f1']:.2f} | {st['psj']:.2f} | "
                f"{st['act_f50']:.2f} | {st['act_f75']:.2f} | {st['bnd_err']:.3f} | "
                f"{st['hand_acc']:.2f} | {st['bimanual_f1']:.2f} | \\${st['cost_hr']:.4f} |"
            )

        mdLines.extend(
            [
                (
                    f"| **Gain (`Calibrated` vs. `Week 3 Uncalibrated`)** | Glove Calibration | "
                    f"{calSt['sem_f1'] - w3St['sem_f1']:+.2f} | {calSt['psj'] - w3St['psj']:+.2f} | "
                    f"{calSt['act_f50'] - w3St['act_f50']:+.2f} | {calSt['act_f75'] - w3St['act_f75']:+.2f} | "
                    f"{calSt['bnd_err'] - w3St['bnd_err']:+.3f} | {calSt['hand_acc'] - w3St['hand_acc']:+.2f} | "
                    f"{calSt['bimanual_f1'] - w3St['bimanual_f1']:+.2f} | \\$0.0000 |"
                ),
                (
                    f"| **Gain (`Calibrated + Vocab` vs. `Vision-Only`)** | End-to-End Step 2 | "
                    f"**{cvSt['sem_f1'] - visSt['sem_f1']:+.2f}** | **{cvSt['psj'] - visSt['psj']:+.2f}** | "
                    f"**{cvSt['act_f50'] - visSt['act_f50']:+.2f}** | **{cvSt['act_f75'] - visSt['act_f75']:+.2f}** | "
                    f"{cvSt['bnd_err'] - visSt['bnd_err']:+.3f} | **{cvSt['hand_acc'] - visSt['hand_acc']:+.2f}** | "
                    f"**{cvSt['bimanual_f1'] - visSt['bimanual_f1']:+.2f}** | \\$0.0000 |"
                ),
                "",
                "## 3. Scene Breakdown (`Vision-Only` -> `Week 3 Glove` -> `Step 2 Calibrated + Vocab`)",
                "",
                "| Scene (`n` clips) | Vis Sem F1 | W3 Glove Sem F1 | Step 2 Sem F1 | Vis F1@50 | Step 2 F1@50 | Vis Hand (%) | W3 Hand (%) | Step 2 Hand (%) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        for sceneName in ("Snack Shop", "Two-wheeler Repair Shop", "Community Space"):
            sceneIds = {cid for cid, sc in T_CLIP_SCENES.items() if sc == sceneName}
            vSub = _computeAggregateStats([e for e in evalByCondition[VISION_BASELINE_RUN] if e.clipId in sceneIds])
            w3Sub = _computeAggregateStats([e for e in evalByCondition[WEEK3_UNCALIBRATED_RUN] if e.clipId in sceneIds])
            cvSub = _computeAggregateStats([e for e in evalByCondition[CALIBRATED_VOCAB_RUN] if e.clipId in sceneIds])
            mdLines.append(
                f"| {sceneName} (`{len(sceneIds)}`) | {vSub['sem_f1']:.2f} | {w3Sub['sem_f1']:.2f} | "
                f"**{cvSub['sem_f1']:.2f}** | {vSub['act_f50']:.2f} | **{cvSub['act_f50']:.2f}** | "
                f"{vSub['hand_acc']:.2f} | {w3Sub['hand_acc']:.2f} | **{cvSub['hand_acc']:.2f}** |"
            )

        mdLines.extend(
            [
                "",
                "## 4. Per-Clip Paired Comparison (`T1`–`T22`)",
                "",
                "| Clip | Scene | Vis Sem F1 | W3 Glove Sem F1 | Step 2 Sem F1 | Vis F1@50 | Step 2 F1@50 | Vis Hand (%) | W3 Hand (%) | Step 2 Hand (%) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        visMap = {e.clipId: e for e in evalByCondition[VISION_BASELINE_RUN]}
        w3Map = {e.clipId: e for e in evalByCondition[WEEK3_UNCALIBRATED_RUN]}
        cvMap = {e.clipId: e for e in evalByCondition[CALIBRATED_VOCAB_RUN]}
        for cid in tClipIds:
            ve, we, ce = visMap[cid], w3Map[cid], cvMap[cid]
            mdLines.append(
                f"| `{cid}` | {T_CLIP_SCENES[cid]} | "
                f"{ve.actionMetrics.semanticF1:.2f} | {we.actionMetrics.semanticF1:.2f} | "
                f"{ce.actionMetrics.semanticF1:.2f} | {ve.actionMetrics.f1At50:.2f} | "
                f"{ce.actionMetrics.f1At50:.2f} | {ve.actionMetrics.handAccuracy:.2f} | "
                f"{we.actionMetrics.handAccuracy:.2f} | {ce.actionMetrics.handAccuracy:.2f} |"
            )

        mdPath = DEFAULT_EXPORTS_DIR / "step2_calibrated_tactile_vocab_ablation_t22.md"
        mdPath.write_text("\n".join(mdLines) + "\n", encoding="utf-8")

        # Export 3: IEEE LaTeX table
        texLines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Paired Within-Video Real-Glove Calibration and Stage 9 Vocabulary Unification on $T_1$--$T_{22}$ ($n=22$, \\texttt{llm\\_judge}).}",
            "\\label{tab:step2_calibrated_tactile_ablation}",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "Configuration & Sem F1 (\\%) & PSJ (\\%) & F1@50 (\\%) & F1@75 (\\%) & Bnd Err (s) & Hand Acc (\\%) & Cost (\\$/h) \\\\",
            "\\midrule",
            f"Vision-Only Baseline (2 fps + 10 fps) & {visSt['sem_f1']:.2f} & {visSt['psj']:.2f} & {visSt['act_f50']:.2f} & {visSt['act_f75']:.2f} & {visSt['bnd_err']:.3f} & {visSt['hand_acc']:.2f} & {visSt['cost_hr']:.2f} \\\\",
            f"+ Week 3 Uncalibrated $2\\times 11$ Glove & {w3St['sem_f1']:.2f} & {w3St['psj']:.2f} & {w3St['act_f50']:.2f} & {w3St['act_f75']:.2f} & {w3St['bnd_err']:.3f} & {w3St['hand_acc']:.2f} & {w3St['cost_hr']:.2f} \\\\",
            f"+ Week 4 Calibrated $2\\times 11$ Glove (Ours) & {calSt['sem_f1']:.2f} & {calSt['psj']:.2f} & {calSt['act_f50']:.2f} & {calSt['act_f75']:.2f} & {calSt['bnd_err']:.3f} & \\textbf{{{calSt['hand_acc']:.2f}}} & {calSt['cost_hr']:.2f} \\\\",
            f"+ Calibrated Glove + Stage 9 Vocab (Ours) & \\textbf{{{cvSt['sem_f1']:.2f}}} & \\textbf{{{cvSt['psj']:.2f}}} & \\textbf{{{cvSt['act_f50']:.2f}}} & \\textbf{{{cvSt['act_f75']:.2f}}} & \\textbf{{{cvSt['bnd_err']:.3f}}} & \\textbf{{{cvSt['hand_acc']:.2f}}} & {cvSt['cost_hr']:.2f} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
        texPath = DEFAULT_EXPORTS_DIR / "step2_calibrated_tactile_vocab_ablation_t22.tex"
        texPath.write_text("\n".join(texLines) + "\n", encoding="utf-8")

        # Export 4: S1-S25 Zero-Regression Report
        sLines = [
            "# Week 4 Step 2: Generalization & Zero-Regression Check on Vision-Only Clips (`S1`–`S25`)",
            "",
            "Evaluation of Stage 9 canonical object-slug unification (`canonicalizeObjectSlug`) applied unchanged to all 25 vision-only recordings (`S1`–`S25`, `match_mode=llm_judge`).",
            "",
            "## 1. Aggregate Comparison",
            "",
            "| Cohort | Condition | Sem F1 | PSJ | Act F1@50 | Act F1@75 | Bnd Err (s) | Hand Acc (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| All `S1`–`S25` (`n=25`) | Vision-Only Baseline | {sBaseStats['sem_f1']:.2f} | {sBaseStats['psj']:.2f} | {sBaseStats['act_f50']:.2f} | {sBaseStats['act_f75']:.2f} | {sBaseStats['bnd_err']:.3f} | {sBaseStats['hand_acc']:.2f} |",
            f"| All `S1`–`S25` (`n=25`) | **+ Stage 9 Vocab Unification** | **{sVocabStats['sem_f1']:.2f}** | **{sVocabStats['psj']:.2f}** | **{sVocabStats['act_f50']:.2f}** | **{sVocabStats['act_f75']:.2f}** | {sVocabStats['bnd_err']:.3f} | {sVocabStats['hand_acc']:.2f} |",
            f"| Furniture Assembly (`S9, S14, S24`) | Vision-Only Baseline | {furnBaseStats['sem_f1']:.2f} | {furnBaseStats['psj']:.2f} | {furnBaseStats['act_f50']:.2f} | {furnBaseStats['act_f75']:.2f} | {furnBaseStats['bnd_err']:.3f} | {furnBaseStats['hand_acc']:.2f} |",
            f"| Furniture Assembly (`S9, S14, S24`) | **+ Stage 9 Vocab Unification** | **{furnVocabStats['sem_f1']:.2f}** | **{furnVocabStats['psj']:.2f}** | **{furnVocabStats['act_f50']:.2f}** | **{furnVocabStats['act_f75']:.2f}** | {furnVocabStats['bnd_err']:.3f} | {furnVocabStats['hand_acc']:.2f} |",
            "",
            "## 2. Per-Clip Deltas (`S1`–`S25`)",
            "",
            "| Clip | Vis Sem F1 | Vocab Sem F1 | ΔSem F1 | Vis F1@50 | Vocab F1@50 | ΔF1@50 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        regressions = 0
        for sb, sv in zip(sBaseEvals, sVocabEvals):
            dSem = sv.actionMetrics.semanticF1 - sb.actionMetrics.semanticF1
            dF50 = sv.actionMetrics.f1At50 - sb.actionMetrics.f1At50
            if dSem < -1e-6 or dF50 < -1e-6:
                regressions += 1
            sLines.append(
                f"| `{sb.clipId}` | {sb.actionMetrics.semanticF1:.2f} | {sv.actionMetrics.semanticF1:.2f} | "
                f"{dSem:+.2f} | {sb.actionMetrics.f1At50:.2f} | {sv.actionMetrics.f1At50:.2f} | {dF50:+.2f} |"
            )
        sLines.append(f"\n- **Total `S1`–`S25` Regressions:** `{regressions}/25` clips.")

        sPath = DEFAULT_EXPORTS_DIR / "step2_vocab_generalization_s25.md"
        sPath.write_text("\n".join(sLines) + "\n", encoding="utf-8")

        logger.info("Exported 4 Step 2 files to %s", DEFAULT_EXPORTS_DIR)
    finally:
        session.close()


if __name__ == "__main__":
    main()
