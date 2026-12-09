/**
 * TypeScript domain schemas matching ego-atlas v0.3.0 and multi-run extensions.
 */

export type GranularityMode = string;

export type ResolutionTier = '1920x1080' | '640x360' | '320x200' | 'native';
export type SegmentLevel = 'subtask' | 'action';
export type HandSide = 'left' | 'right' | 'both' | 'unknown';
export type ReviewStatus = 'pending' | 'accepted' | 'needs_changes';
export type TactileMode = 'none' | 'raw' | 'filtered';
export type WorkbenchTab = 'review' | 'compare' | 'sheets' | 'tactile' | 'benchmarks';
export type ArtifactKind =
  | 'flexion_crosstalk_suppressed'
  | 'lateral_blindspot_recovered';
export type LabelMatchMode =
  | 'verb_or_token'
  | 'strict_verb_hand'
  | 'temporal_structure_only'
  | 'llm_judge';

export interface EvidenceFrameRef {
  frame_index: number;
  time_s: number;
  source_pts_s: number;
  image: string;
}

export interface SampledFrameMeta extends EvidenceFrameRef {
  selection_reason: string;
  mean_luma: number;
  visually_reviewed: boolean;
}

export interface ContactSheetItem {
  sheet_index: number;
  image: string;
  resolution_tier: ResolutionTier;
  grid_columns: number;
  grid_rows: number;
  start_s: number;
  end_s: number;
  tile_frames: EvidenceFrameRef[];
}

export interface BoundaryEstimate {
  estimate_s: number;
  range_s: [number, number];
  basis: string;
  clip_edge: boolean;
  evidence_frames: EvidenceFrameRef[];
  uncertainty?: string | null;
}

export interface SegmentRevisionEntry {
  at: string;
  author: string;
  previous: {
    label: string;
    start_s: number;
    end_s: number;
    review_status: ReviewStatus;
    review_note: string;
  };
}

export interface ClipObjectItem {
  id: string;
  description: string;
  identity_scope: string;
  identity_uncertainty: string;
}

export interface SegmentSpan {
  id: string;
  level: SegmentLevel;
  parent_id: string | null;
  start_s: number;
  end_s: number;
  label: string;
  verb: string | null;
  hands: HandSide;
  hand_roles: Record<string, string>;
  object_ids: string[];
  state_before: string | null;
  state_after: string | null;
  observability?: string | null;
  evidence_description: string;
  evidence_frames: EvidenceFrameRef[];
  start_boundary: BoundaryEstimate;
  end_boundary: BoundaryEstimate;
  uncertainty: string[];
  provenance: string;
  review_status: ReviewStatus;
  review_note: string;
  revisions?: SegmentRevisionEntry[];
}

export interface ClipCreditMeta {
  attribution: string;
  source_url: string;
  metadata_url: string;
  license: string;
  license_url: string;
  changes: string;
}

export interface SamplingSummary {
  base_frames_extracted: number;
  base_frames_visually_reviewed: number;
  dense_frames_extracted: number;
  dense_frames_visually_reviewed: number;
  unique_frames_visually_reviewed: number;
  source_frame_count: number;
}

export type AnnotationParadigm =
  | 'manual'
  | 'qwen-vl-sft'
  | 'vlm-zero-shot'
  | 'vlm-single-pass'
  | 'agent-multi-pass'
  | 'trs-import';

export interface RunCostTelemetry {
  paradigm: AnnotationParadigm;
  model_name: string;
  granularity_mode?: GranularityMode;
  resolution_tier: ResolutionTier;
  used_contact_sheet: boolean;
  contact_sheet_grid?: string | null;
  tactile_mode: TactileMode;
  image_input_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  latency_s: number;
  estimated_cost_usd: number;
  cost_per_minute_usd: number;
  cost_per_hour_usd?: number;
  hash_verified?: boolean;
  local_review_windows_count?: number;
  high_freq_frames_sampled?: number;
  refined_boundaries_count?: number;
  workflow_stages?: string[];
}

export interface AnnotationRunPayload {
  run_id: string;
  clip_id: string;
  run_name: string;
  is_ground_truth: boolean;
  title: string;
  observed_activity: string;
  inferred_goal: string;
  assigned_instruction: string | null;
  visible_outcome: string;
  task_success: string;
  unknowns: string[];
  objects: ClipObjectItem[];
  subtasks: SegmentSpan[];
  actions: SegmentSpan[];
  telemetry: RunCostTelemetry;
  created_at: string;
}

export interface ClipRecord {
  id: string;
  title: string;
  source: string;
  sha256: string;
  duration_s: number;
  width: number;
  height: number;
  fps_fraction: string;
  decoded_frame_count: number;
  audio_stream_count: number;
  source_start_pts_s: number;
  playback_time_offset_s: number;
  frame_interval_min_s?: number;
  frame_interval_max_s?: number;
  nonincreasing_pts_count?: number;
  credit?: ClipCreditMeta;
  sampling?: SamplingSummary;
  sampled_frames: SampledFrameMeta[];
  contact_sheets: ContactSheetItem[];
  runs: AnnotationRunPayload[];
}

export interface SegmentEditPayload {
  label: string;
  start_s: number;
  end_s: number;
  review_status: ReviewStatus;
  review_note: string;
}

export interface SegmentLevelMetrics {
  gt_count: number;
  pred_count: number;
  oversegmentation_ratio: number;
  f1_at_10: number;
  f1_at_25: number;
  f1_at_50: number;
  f1_at_75: number;
  semantic_f1?: number;
  permissible_subsegment_jaccard?: number;
  brief_action_f1?: number | null;
  medium_action_f1?: number | null;
  sustained_action_f1?: number | null;
  mof_accuracy: number;
  edit_score: number;
  mean_boundary_error_s: number;
  normalized_boundary_accuracy: number;
  boundary_f1_at_500ms?: number;
  hand_accuracy: number;
  bimanual_attribution_f1?: number;
  gt_segments_per_min?: number;
  pred_segments_per_min?: number;
}

export interface PairwiseRunEvaluation {
  clip_id: string;
  clip_title: string;
  clip_duration_s: number;
  reference_run_id: string;
  reference_run_name: string;
  candidate_run_id: string;
  candidate_run_name: string;
  match_mode: LabelMatchMode;
  subtask_metrics: SegmentLevelMetrics;
  action_metrics: SegmentLevelMetrics;
  macro_f1_at_50: number;
  composite_score: number;
  tactile_gain_f1?: number;
  tactile_boundary_gain_s?: number;
  telemetry: RunCostTelemetry;
  is_pareto_optimal: boolean;
}

export interface BenchmarkSuiteReport {
  suite_id: string;
  suite_name: string;
  match_mode: LabelMatchMode;
  clip_ids: string[];
  entries: PairwiseRunEvaluation[];
  pareto_run_ids: string[];
  summary_notes: string[];
  created_at: string;
}

export interface SceneSliceEvaluation {
  scene_id: string;
  scene_name: string;
  environment_category: string;
  start_s: number;
  end_s: number;
  gt_action_count: number;
  pred_action_count: number;
  semantic_f1: number;
  f1_at_50: number;
  f1_at_75: number;
  mean_boundary_error_s: number;
  hand_accuracy: number;
  tactile_gain_f1: number;
}

export interface RunSceneGeneralizationSummary {
  candidate_run_id: string;
  candidate_run_name: string;
  paradigm: string;
  model_name: string;
  tactile_mode: string;
  cost_per_hour_usd: number;
  scene_count: number;
  mean_scene_f1_at_50: number;
  mean_scene_semantic_f1: number;
  cross_scene_std_f1: number;
  generalization_consistency_score: number;
  scene_slices: SceneSliceEvaluation[];
}

export interface SceneGeneralizationReport {
  clip_id: string;
  clip_title: string;
  reference_run_id: string;
  reference_run_name: string;
  match_mode: LabelMatchMode;
  scenes_evaluated: number;
  run_summaries: RunSceneGeneralizationSummary[];
  summary_notes: string[];
  created_at: string;
}

export interface TaxelLayoutItem {
  taxel_index: number;
  taxel_name: string;
  finger_group: string;
  palmar_x: number;
  palmar_y: number;
}

export interface TactileFrameSample {
  time_s: number;
  left_raw_adc: number[];
  right_raw_adc: number[];
  left_filtered_adc: number[];
  right_filtered_adc: number[];
  left_visual_overlap: number;
  right_visual_overlap: number;
  left_wrist_speed: number;
  right_wrist_speed: number;
  left_contact_prob: number;
  right_contact_prob: number;
  left_raw_active: boolean;
  right_raw_active: boolean;
  left_filtered_active: boolean;
  right_filtered_active: boolean;
  artifact_flags: string[];
}

export interface TactileArtifactEvent {
  event_id: string;
  hand: HandSide;
  kind: ArtifactKind;
  start_s: number;
  end_s: number;
  peak_raw_adc: number;
  mean_contact_prob: number;
  note: string;
}

export interface TactileContactBout {
  hand: HandSide;
  start_s: number;
  end_s: number;
  peak_adc: number;
  mean_confidence: number;
  dominant_taxel: string;
}

export interface TactileDiagnosticsSummary {
  total_samples: number;
  flexion_crosstalk_frames_suppressed: number;
  lateral_blindspot_frames_recovered: number;
  raw_contact_coverage_pct: number;
  filtered_contact_coverage_pct: number;
}

export interface TactileStreamRecord {
  clip_id: string;
  source_label: string;
  sample_rate_hz: number;
  publish_time_offset_s: number;
  adc_max: number;
  taxel_layout: TaxelLayoutItem[];
  samples: TactileFrameSample[];
  raw_contact_bouts: TactileContactBout[];
  filtered_contact_bouts: TactileContactBout[];
  artifact_events: TactileArtifactEvent[];
  diagnostics: TactileDiagnosticsSummary;
  created_at: string;
}
