"""Pydantic v2 schemas for quantitative temporal segmentation and cost benchmarking."""

from __future__ import annotations

from typing import Literal
from pydantic import Field

from app.schema.annotations import CamelAliasModel, RunCostTelemetry

LabelMatchMode = Literal[
    "verb_or_token",
    "strict_verb_hand",
    "temporal_structure_only",
    "llm_judge",
]


class SegmentLevelMetrics(CamelAliasModel):
    """Segmentation accuracy, semantic judge, duration-stratified, boundary, and bimanual metrics."""

    gtCount: int = Field(..., alias="gt_count", ge=0)
    predCount: int = Field(..., alias="pred_count", ge=0)
    oversegmentationRatio: float = Field(..., alias="oversegmentation_ratio", ge=0.0)
    f1At10: float = Field(..., alias="f1_at_10", ge=0.0, le=100.0)
    f1At25: float = Field(..., alias="f1_at_25", ge=0.0, le=100.0)
    f1At50: float = Field(..., alias="f1_at_50", ge=0.0, le=100.0)
    f1At75: float = Field(..., alias="f1_at_75", ge=0.0, le=100.0)
    semanticF1: float = Field(default=0.0, alias="semantic_f1", ge=0.0, le=100.0)
    permissibleSubsegmentJaccard: float = Field(
        default=0.0,
        alias="permissible_subsegment_jaccard",
        ge=0.0,
        le=100.0,
    )
    briefActionF1: float | None = Field(default=None, alias="brief_action_f1")
    mediumActionF1: float | None = Field(default=None, alias="medium_action_f1")
    sustainedActionF1: float | None = Field(default=None, alias="sustained_action_f1")
    mofAccuracy: float = Field(..., alias="mof_accuracy", ge=0.0, le=100.0)
    editScore: float = Field(..., alias="edit_score", ge=0.0, le=100.0)
    meanBoundaryErrorSeconds: float = Field(
        ...,
        alias="mean_boundary_error_s",
        ge=0.0,
    )
    normalizedBoundaryAccuracy: float = Field(
        ...,
        alias="normalized_boundary_accuracy",
        ge=0.0,
        le=100.0,
    )
    boundaryF1At500ms: float = Field(
        default=0.0,
        alias="boundary_f1_at_500ms",
        ge=0.0,
        le=100.0,
    )
    handAccuracy: float = Field(
        default=100.0,
        alias="hand_accuracy",
        ge=0.0,
        le=100.0,
    )
    bimanualAttributionF1: float = Field(
        default=100.0,
        alias="bimanual_attribution_f1",
        ge=0.0,
        le=100.0,
    )
    gtSegmentsPerMin: float = Field(default=0.0, alias="gt_segments_per_min", ge=0.0)
    predSegmentsPerMin: float = Field(default=0.0, alias="pred_segments_per_min", ge=0.0)


class PairwiseRunEvaluation(CamelAliasModel):
    """Quantitative comparison of one candidate AnnotationRun against a reference run."""

    clipId: str = Field(..., alias="clip_id")
    clipTitle: str = Field(..., alias="clip_title")
    clipDurationSeconds: float = Field(..., alias="clip_duration_s", gt=0.0)
    referenceRunId: str = Field(..., alias="reference_run_id")
    referenceRunName: str = Field(..., alias="reference_run_name")
    candidateRunId: str = Field(..., alias="candidate_run_id")
    candidateRunName: str = Field(..., alias="candidate_run_name")
    matchMode: LabelMatchMode = Field(..., alias="match_mode")
    subtaskMetrics: SegmentLevelMetrics = Field(..., alias="subtask_metrics")
    actionMetrics: SegmentLevelMetrics = Field(..., alias="action_metrics")
    macroF1At50: float = Field(..., alias="macro_f1_at_50", ge=0.0, le=100.0)
    compositeScore: float = Field(..., alias="composite_score", ge=0.0, le=100.0)
    tactileGainF1: float = Field(default=0.0, alias="tactile_gain_f1")
    tactileBoundaryGainSeconds: float = Field(default=0.0, alias="tactile_boundary_gain_s")
    telemetry: RunCostTelemetry
    isParetoOptimal: bool = Field(default=False, alias="is_pareto_optimal")


class BenchmarkSuiteReport(CamelAliasModel):
    """Persisted benchmark report aggregating multi-run evaluations and Pareto frontier."""

    suiteId: str = Field(..., alias="suite_id")
    suiteName: str = Field(..., alias="suite_name")
    matchMode: LabelMatchMode = Field(..., alias="match_mode")
    clipIds: list[str] = Field(default_factory=list, alias="clip_ids")
    entries: list[PairwiseRunEvaluation] = Field(default_factory=list)
    paretoRunIds: list[str] = Field(default_factory=list, alias="pareto_run_ids")
    summaryNotes: list[str] = Field(default_factory=list, alias="summary_notes")
    createdAt: str = Field(..., alias="created_at")


class SceneSliceEvaluation(CamelAliasModel):
    """Per-scene evaluation slice validating robustness across unstructured household environments."""

    sceneId: str = Field(..., alias="scene_id")
    sceneName: str = Field(..., alias="scene_name")
    environmentCategory: str = Field(..., alias="environment_category")
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    gtActionCount: int = Field(..., alias="gt_action_count", ge=0)
    predActionCount: int = Field(..., alias="pred_action_count", ge=0)
    semanticF1: float = Field(..., alias="semantic_f1", ge=0.0, le=100.0)
    f1At50: float = Field(..., alias="f1_at_50", ge=0.0, le=100.0)
    f1At75: float = Field(..., alias="f1_at_75", ge=0.0, le=100.0)
    meanBoundaryErrorSeconds: float = Field(..., alias="mean_boundary_error_s", ge=0.0)
    handAccuracy: float = Field(..., alias="hand_accuracy", ge=0.0, le=100.0)
    tactileGainF1: float = Field(default=0.0, alias="tactile_gain_f1")


class RunSceneGeneralizationSummary(CamelAliasModel):
    """Cross-scene generalization metrics aggregated for one candidate annotation run."""

    candidateRunId: str = Field(..., alias="candidate_run_id")
    candidateRunName: str = Field(..., alias="candidate_run_name")
    paradigm: str
    modelName: str = Field(..., alias="model_name")
    tactileMode: str = Field(..., alias="tactile_mode")
    costPerHourUsd: float = Field(..., alias="cost_per_hour_usd", ge=0.0)
    sceneCount: int = Field(..., alias="scene_count", ge=0)
    meanSceneF1At50: float = Field(..., alias="mean_scene_f1_at_50", ge=0.0, le=100.0)
    meanSceneSemanticF1: float = Field(..., alias="mean_scene_semantic_f1", ge=0.0, le=100.0)
    crossSceneStdF1: float = Field(..., alias="cross_scene_std_f1", ge=0.0)
    generalizationConsistencyScore: float = Field(
        ...,
        alias="generalization_consistency_score",
        ge=0.0,
        le=100.0,
    )
    sceneSlices: list[SceneSliceEvaluation] = Field(default_factory=list, alias="scene_slices")


class SceneGeneralizationReport(CamelAliasModel):
    """In-the-wild cross-scene robustness validation report across unstructured settings."""

    clipId: str = Field(..., alias="clip_id")
    clipTitle: str = Field(..., alias="clip_title")
    referenceRunId: str = Field(..., alias="reference_run_id")
    referenceRunName: str = Field(..., alias="reference_run_name")
    matchMode: LabelMatchMode = Field(..., alias="match_mode")
    scenesEvaluated: int = Field(..., alias="scenes_evaluated", ge=0)
    runSummaries: list[RunSceneGeneralizationSummary] = Field(
        default_factory=list,
        alias="run_summaries",
    )
    summaryNotes: list[str] = Field(default_factory=list, alias="summary_notes")
    createdAt: str = Field(..., alias="created_at")
