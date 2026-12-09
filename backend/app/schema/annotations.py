"""Pydantic v2 schemas compatible with ego-atlas v0.3.0 and multi-run extensions."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

GranularityMode = str
ResolutionTier = Literal["1920x1080", "640x360", "320x200", "native"]
SegmentLevel = Literal["subtask", "action"]
HandSide = Literal["left", "right", "both", "unknown"]
ReviewStatus = Literal["pending", "accepted", "needs_changes"]
TactileMode = Literal["none", "raw", "filtered", "calibrated"]
BoundaryBasis = Literal[
    "clip_edge",
    "sampled_visual_estimate",
    "dense_visual_transition_bracket",
    "high_freq_visuo_tactile_refinement",
    "user_edit_preserving_or_widening_original_range",
]


class CamelAliasModel(BaseModel):
    """Base schema enabling camelCase Python attributes and snake_case JSON aliases."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class EvidenceFrameRef(CamelAliasModel):
    """Reference to a timestamped evidence image backing an annotation span."""

    frameIndex: int = Field(..., alias="frame_index", ge=0)
    timeSeconds: float = Field(..., alias="time_s", ge=0.0)
    sourcePtsSeconds: float = Field(..., alias="source_pts_s")
    imagePath: str = Field(..., alias="image", min_length=1)


class SampledFrameMeta(EvidenceFrameRef):
    """Extended frame metadata stored in the clip-level evidence pool."""

    selectionReason: str = Field(default="uniform_one_second", alias="selection_reason")
    meanLuma: float = Field(default=0.0, alias="mean_luma", ge=0.0, le=255.0)
    visuallyReviewed: bool = Field(default=False, alias="visually_reviewed")


class ContactSheetItem(CamelAliasModel):
    """Metadata for a composite R x C contact-sheet image built from sampled frames."""

    sheetIndex: int = Field(..., alias="sheet_index", ge=0)
    imagePath: str = Field(..., alias="image", min_length=1)
    resolutionTier: ResolutionTier = Field(..., alias="resolution_tier")
    gridColumns: int = Field(..., alias="grid_columns", ge=1)
    gridRows: int = Field(..., alias="grid_rows", ge=1)
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", ge=0.0)
    tileFrames: list[EvidenceFrameRef] = Field(default_factory=list, alias="tile_frames")


class BoundaryEstimate(CamelAliasModel):
    """Point timestamp estimate paired with an explicit uncertainty bracket."""

    estimateSeconds: float = Field(..., alias="estimate_s", ge=0.0)
    rangeSeconds: tuple[float, float] = Field(..., alias="range_s")
    basis: str = Field(default="sampled_visual_estimate")
    clipEdge: bool = Field(default=False, alias="clip_edge")
    evidenceFrames: list[EvidenceFrameRef] = Field(
        default_factory=list,
        alias="evidence_frames",
    )
    uncertainty: str | None = Field(default=None)


class SegmentRevisionSnapshot(CamelAliasModel):
    """Previous field values recorded prior to a human-in-the-loop edit."""

    label: str
    startSeconds: float = Field(..., alias="start_s")
    endSeconds: float = Field(..., alias="end_s")
    reviewStatus: ReviewStatus = Field(..., alias="review_status")
    reviewNote: str = Field(default="", alias="review_note")


class SegmentRevisionEntry(CamelAliasModel):
    """Audit trail entry appended whenever a reviewer modifies a span."""

    editedAt: str = Field(..., alias="at")
    author: str = Field(default="user_review")
    previous: SegmentRevisionSnapshot


class ClipObjectItem(CamelAliasModel):
    """Clip-scoped object registry entry enforced via foreign-key validation."""

    objectId: str = Field(..., alias="id", min_length=1)
    description: str = Field(..., min_length=1)
    identityScope: str = Field(default="within_clip", alias="identity_scope")
    identityUncertainty: str = Field(
        default="Groups remain grouped; no unsupported count.",
        alias="identity_uncertainty",
    )


class SegmentSpan(CamelAliasModel):
    """Unified hierarchical span schema used for both subtasks and atomic actions."""

    segmentId: str = Field(..., alias="id", min_length=1)
    level: SegmentLevel
    parentId: str | None = Field(default=None, alias="parent_id")
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", ge=0.0)
    label: str = Field(..., min_length=1)
    verb: str | None = Field(default=None)
    hands: HandSide = Field(default="unknown")
    handRoles: dict[str, str] = Field(default_factory=dict, alias="hand_roles")
    objectIds: list[str] = Field(default_factory=list, alias="object_ids")
    stateBefore: str | None = Field(default=None, alias="state_before")
    stateAfter: str | None = Field(default=None, alias="state_after")
    observability: str | None = Field(default=None)
    evidenceDescription: str = Field(default="", alias="evidence_description")
    evidenceFrames: list[EvidenceFrameRef] = Field(
        default_factory=list,
        alias="evidence_frames",
    )
    startBoundary: BoundaryEstimate = Field(..., alias="start_boundary")
    endBoundary: BoundaryEstimate = Field(..., alias="end_boundary")
    uncertainty: list[str] = Field(default_factory=list)
    provenance: str = Field(default="assistant_visual_review")
    reviewStatus: ReviewStatus = Field(default="pending", alias="review_status")
    reviewNote: str = Field(default="", alias="review_note")
    revisions: list[SegmentRevisionEntry] = Field(default_factory=list)


class ClipCreditMeta(CamelAliasModel):
    """Source attribution and licensing metadata for a recording."""

    attribution: str = Field(default="Local Capstone Recording")
    sourceUrl: str = Field(default="", alias="source_url")
    metadataUrl: str = Field(default="", alias="metadata_url")
    licenseName: str = Field(default="Internal Research Use", alias="license")
    licenseUrl: str = Field(default="", alias="license_url")
    changes: str = Field(default="Original container retained.")


class SamplingSummary(CamelAliasModel):
    """Frame-extraction counts recorded during clip ingestion or authoring."""

    baseFramesExtracted: int = Field(default=0, alias="base_frames_extracted", ge=0)
    baseFramesVisuallyReviewed: int = Field(
        default=0,
        alias="base_frames_visually_reviewed",
        ge=0,
    )
    denseFramesExtracted: int = Field(default=0, alias="dense_frames_extracted", ge=0)
    denseFramesVisuallyReviewed: int = Field(
        default=0,
        alias="dense_frames_visually_reviewed",
        ge=0,
    )
    uniqueFramesVisuallyReviewed: int = Field(
        default=0,
        alias="unique_frames_visually_reviewed",
        ge=0,
    )
    sourceFrameCount: int = Field(default=0, alias="source_frame_count", ge=0)


class RunCostTelemetry(CamelAliasModel):
    """Execution cost, token, workflow-stage, and configuration telemetry for an annotation run."""

    paradigm: Literal[
        "manual",
        "qwen-vl-sft",
        "vlm-zero-shot",
        "vlm-single-pass",
        "agent-multi-pass",
        "trs-import",
    ]
    modelName: str = Field(..., alias="model_name")
    granularityMode: str = Field(default="content-driven", alias="granularity_mode")
    resolutionTier: ResolutionTier = Field(default="native", alias="resolution_tier")
    usedContactSheet: bool = Field(default=False, alias="used_contact_sheet")
    contactSheetGrid: str | None = Field(default=None, alias="contact_sheet_grid")
    tactileMode: TactileMode = Field(default="none", alias="tactile_mode")
    imageInputCount: int = Field(default=0, alias="image_input_count", ge=0)
    promptTokens: int = Field(default=0, alias="prompt_tokens", ge=0)
    completionTokens: int = Field(default=0, alias="completion_tokens", ge=0)
    latencySeconds: float = Field(default=0.0, alias="latency_s", ge=0.0)
    estimatedCostUsd: float = Field(default=0.0, alias="estimated_cost_usd", ge=0.0)
    costPerMinuteUsd: float = Field(default=0.0, alias="cost_per_minute_usd", ge=0.0)
    costPerHourUsd: float = Field(default=0.0, alias="cost_per_hour_usd", ge=0.0)
    hashVerified: bool = Field(default=True, alias="hash_verified")
    localReviewWindowsCount: int = Field(default=0, alias="local_review_windows_count", ge=0)
    highFreqFramesSampled: int = Field(default=0, alias="high_freq_frames_sampled", ge=0)
    refinedBoundariesCount: int = Field(default=0, alias="refined_boundaries_count", ge=0)
    workflowStages: list[str] = Field(default_factory=list, alias="workflow_stages")

    @model_validator(mode="after")
    def _deriveHourlyCost(self) -> RunCostTelemetry:
        """Backfill cost_per_hour_usd from cost_per_minute_usd when absent in legacy payloads."""
        if self.costPerHourUsd == 0.0 and self.costPerMinuteUsd > 0.0:
            self.costPerHourUsd = round(self.costPerMinuteUsd * 60.0, 4)
        return self


class AnnotationRunPayload(CamelAliasModel):
    """Complete annotation version stored side-by-side under a parent video clip."""

    runId: str = Field(..., alias="run_id", min_length=1)
    clipId: str = Field(..., alias="clip_id", min_length=1)
    runName: str = Field(..., alias="run_name", min_length=1)
    isGroundTruth: bool = Field(default=False, alias="is_ground_truth")
    title: str = Field(..., min_length=1)
    observedActivity: str = Field(default="", alias="observed_activity")
    inferredGoal: str = Field(default="", alias="inferred_goal")
    assignedInstruction: str | None = Field(default=None, alias="assigned_instruction")
    visibleOutcome: str = Field(default="", alias="visible_outcome")
    taskSuccess: str = Field(default="unknown", alias="task_success")
    unknowns: list[str] = Field(default_factory=list)
    objects: list[ClipObjectItem] = Field(default_factory=list)
    subtasks: list[SegmentSpan] = Field(default_factory=list)
    actions: list[SegmentSpan] = Field(default_factory=list)
    telemetry: RunCostTelemetry
    createdAt: str = Field(..., alias="created_at")


class ClipRecord(CamelAliasModel):
    """Canonical video container diagnostics paired with its side-by-side runs."""

    clipId: str = Field(..., alias="id", min_length=1)
    title: str = Field(..., min_length=1)
    sourceUri: str = Field(..., alias="source", min_length=1)
    sha256: str = Field(..., min_length=64, max_length=64)
    durationSeconds: float = Field(..., alias="duration_s", gt=0.0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fpsFraction: str = Field(default="30/1", alias="fps_fraction")
    decodedFrameCount: int = Field(..., alias="decoded_frame_count", gt=0)
    audioStreamCount: int = Field(default=0, alias="audio_stream_count", ge=0)
    sourceStartPtsSeconds: float = Field(default=0.0, alias="source_start_pts_s")
    playbackTimeOffsetSeconds: float = Field(default=0.0, alias="playback_time_offset_s")
    frameIntervalMinSeconds: float = Field(default=0.0, alias="frame_interval_min_s", ge=0.0)
    frameIntervalMaxSeconds: float = Field(default=0.0, alias="frame_interval_max_s", ge=0.0)
    nonincreasingPtsCount: int = Field(default=0, alias="nonincreasing_pts_count", ge=0)
    credit: ClipCreditMeta = Field(default_factory=ClipCreditMeta)
    sampling: SamplingSummary = Field(default_factory=SamplingSummary)
    sampledFrames: list[SampledFrameMeta] = Field(default_factory=list, alias="sampled_frames")
    contactSheets: list[ContactSheetItem] = Field(default_factory=list, alias="contact_sheets")
    runs: list[AnnotationRunPayload] = Field(default_factory=list)


class EgoAtlasClipSchema(CamelAliasModel):
    """Exact ego-atlas v0.3.0 clip object for lossless import and export."""

    clipId: str = Field(..., alias="id")
    sourceUri: str = Field(..., alias="source")
    sha256: str
    durationSeconds: float = Field(..., alias="duration_s")
    width: int
    height: int
    fpsFraction: str = Field(default="30/1", alias="fps_fraction")
    decodedFrameCount: int = Field(default=1, alias="decoded_frame_count")
    audioStreamCount: int = Field(default=0, alias="audio_stream_count")
    sourceStartPtsSeconds: float = Field(default=0.0, alias="source_start_pts_s")
    playbackTimeOffsetSeconds: float = Field(default=0.0, alias="playback_time_offset_s")
    frameIntervalMinSeconds: float = Field(default=0.0, alias="frame_interval_min_s")
    frameIntervalMaxSeconds: float = Field(default=0.0, alias="frame_interval_max_s")
    nonincreasingPtsCount: int = Field(default=0, alias="nonincreasing_pts_count")
    title: str
    observedActivity: str = Field(default="", alias="observed_activity")
    inferredGoal: str = Field(default="", alias="inferred_goal")
    assignedInstruction: str | None = Field(default=None, alias="assigned_instruction")
    visibleOutcome: str = Field(default="", alias="visible_outcome")
    taskSuccess: str = Field(default="unknown", alias="task_success")
    unknowns: list[str] = Field(default_factory=list)
    credit: ClipCreditMeta = Field(default_factory=ClipCreditMeta)
    sampling: SamplingSummary = Field(default_factory=SamplingSummary)
    objects: list[ClipObjectItem] = Field(default_factory=list)
    subtasks: list[SegmentSpan] = Field(default_factory=list)
    actions: list[SegmentSpan] = Field(default_factory=list)


class EgoAtlasDatasetSchema(CamelAliasModel):
    """Top-level ego-atlas v0.3.0 dataset bundle."""

    schemaVersion: str = Field(default="0.3.0", alias="schema_version")
    annotationRevision: str = Field(default="", alias="annotation_revision")
    datasetId: str = Field(default="ego-atlas-compatible", alias="dataset_id")
    status: str = Field(default="assistant_draft_not_ground_truth")
    clips: list[EgoAtlasClipSchema] = Field(default_factory=list)


class SegmentEditRequest(CamelAliasModel):
    """Validated HITL segment edit payload submitted by the review workbench."""

    label: str = Field(..., min_length=1, max_length=500)
    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    reviewStatus: ReviewStatus = Field(..., alias="review_status")
    reviewNote: str = Field(default="", alias="review_note", max_length=2000)
