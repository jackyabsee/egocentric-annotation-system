import type {
  AnnotationRunPayload,
  BenchmarkSuiteReport,
  ClipRecord,
  LabelMatchMode,
  SceneGeneralizationReport,
  SegmentEditPayload,
  TactileStreamRecord,
} from '../types/annotation-schema';

export const IS_STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true';

const API_BASE_PREFIX =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') ?? '';

const TRS_PUBLIC_DEMO_ORIGIN = 'https://data-demo.theroboticsstack.com';

let demoClipsCache: ClipRecord[] | null = null;

function withBaseUrl(relPath: string): string {
  const base = (import.meta.env.BASE_URL || '/').replace(/\/+$/, '');
  const cleanRel = relPath.replace(/^\/+/, '');
  return base ? `${base}/${cleanRel}` : `/${cleanRel}`;
}

function triggerClientDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function escapeCsvCell(value: unknown): string {
  const str = value === null || value === undefined ? '' : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Download an ego-atlas v0.3.0 compatible JSON file on the client in static demo mode.
 */
export function downloadRunJsonClient(clip: ClipRecord, run: AnnotationRunPayload): void {
  const payload = {
    clip_id: clip.id,
    source: clip.source,
    sha256: clip.sha256,
    duration_s: clip.duration_s,
    width: clip.width,
    height: clip.height,
    fps_fraction: clip.fps_fraction,
    decoded_frame_count: clip.decoded_frame_count,
    audio_stream_count: clip.audio_stream_count,
    source_start_pts_s: clip.source_start_pts_s,
    playback_time_offset_s: clip.playback_time_offset_s,
    title: run.title,
    observed_activity: run.observed_activity,
    inferred_goal: run.inferred_goal,
    assigned_instruction: run.assigned_instruction,
    visible_outcome: run.visible_outcome,
    task_success: run.task_success,
    unknowns: run.unknowns,
    credit: clip.credit,
    sampling: clip.sampling,
    objects: run.objects,
    subtasks: run.subtasks,
    actions: run.actions,
  };
  const safeName = `${clip.id}_${run.run_name}.json`.replace(/[^a-zA-Z0-9._-]+/g, '_');
  triggerClientDownload(safeName, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');
}

/**
 * Download a 10-column TRS CSV file on the client in static demo mode.
 */
export function downloadRunCsvClient(clip: ClipRecord, run: AnnotationRunPayload): void {
  const header = [
    'clip_id',
    'segment_id',
    'level',
    'parent_id',
    'start_s',
    'end_s',
    'label',
    'hands',
    'object_ids',
    'review_status',
  ];
  const ordered = [...run.subtasks, ...run.actions].sort(
    (a, b) => a.start_s - b.start_s || (a.level === 'subtask' ? -1 : 1)
  );
  const rows = ordered.map((seg) =>
    [
      clip.id,
      seg.id,
      seg.level,
      seg.parent_id ?? '',
      seg.start_s,
      seg.end_s,
      seg.label,
      seg.hands,
      seg.object_ids.join(';'),
      seg.review_status,
    ]
      .map(escapeCsvCell)
      .join(',')
  );
  const csv = [header.join(','), ...rows].join('\n');
  const safeName = `${clip.id}_${run.run_name}_annotations.csv`.replace(/[^a-zA-Z0-9._-]+/g, '_');
  triggerClientDownload(safeName, csv, 'text/csv;charset=utf-8');
}

/**
 * Download a quantitative BenchmarkSuiteReport CSV table on the client in static demo mode.
 */
export function downloadBenchmarkSuiteCsvClient(report: BenchmarkSuiteReport): void {
  const header = [
    'clip_id',
    'reference_run',
    'candidate_run',
    'paradigm',
    'model_name',
    'resolution',
    'contact_sheet',
    'tactile_mode',
    'semantic_f1',
    'permissible_subsegment_jaccard',
    'subtask_f1_50',
    'action_f1_25',
    'action_f1_50',
    'action_f1_75',
    'action_mof',
    'boundary_error_s',
    'hand_accuracy',
    'tactile_gain_f1',
    'composite_score',
    'cost_per_hour_usd',
  ];
  const rows = report.entries.map((entry) =>
    [
      entry.clip_id,
      entry.reference_run_name,
      entry.candidate_run_name,
      entry.telemetry.paradigm,
      entry.telemetry.model_name,
      entry.telemetry.resolution_tier,
      entry.telemetry.contact_sheet_grid ?? (entry.telemetry.used_contact_sheet ? 'sheet' : 'frames'),
      entry.telemetry.tactile_mode,
      entry.action_metrics.semantic_f1 ?? '',
      entry.action_metrics.permissible_subsegment_jaccard ?? '',
      entry.subtask_metrics.f1_at_50,
      entry.action_metrics.f1_at_25,
      entry.action_metrics.f1_at_50,
      entry.action_metrics.f1_at_75,
      entry.action_metrics.mof_accuracy,
      entry.action_metrics.mean_boundary_error_s,
      entry.action_metrics.hand_accuracy,
      entry.tactile_gain_f1 ?? '',
      entry.composite_score,
      entry.telemetry.cost_per_hour_usd ?? entry.telemetry.cost_per_minute_usd * 60,
    ]
      .map(escapeCsvCell)
      .join(',')
  );
  const csv = [header.join(','), ...rows].join('\n');
  const safeName = `${report.suite_id}_benchmark.csv`.replace(/[^a-zA-Z0-9._-]+/g, '_');
  triggerClientDownload(safeName, csv, 'text/csv;charset=utf-8');
}

/**
 * Extract structured detail string from FastAPI HTTP error responses.
 * @param response Failed fetch Response object
 * @returns Human-readable English error message
 */
async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: unknown };
    if (typeof payload.detail === 'string') {
      return payload.detail;
    }
  } catch {
    // NOTE: Fallback to HTTP status text when server emits non-JSON error body.
  }
  return `Request failed with status ${response.status} (${response.statusText || 'Error'})`;
}

/**
 * Fetch all ingested video clips and their side-by-side annotation runs.
 * @returns Array of ClipRecord objects
 */
export async function fetchAllClips(): Promise<ClipRecord[]> {
  if (IS_STATIC_DEMO) {
    if (demoClipsCache) {
      return structuredClone(demoClipsCache);
    }
    const response = await fetch(withBaseUrl('demo-data/clips.json'));
    if (!response.ok) {
      throw new Error(`Failed to load static demo dataset (HTTP ${response.status}).`);
    }
    const data = (await response.json()) as ClipRecord[];
    demoClipsCache = data;
    return structuredClone(data);
  }
  const response = await fetch(`${API_BASE_PREFIX}/api/clips`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as ClipRecord[];
}

/**
 * Apply a validated HITL segment edit (with coupled subtask boundaries) on the server,
 * or validate & mutate in-memory in static demo mode.
 * @param clipId Parent video clip identifier
 * @param runId Target annotation run identifier
 * @param segmentId Subtask or action segment identifier
 * @param patch Updated label, timing, review status, and reviewer note
 * @returns Updated AnnotationRunPayload after 6-rule validation
 */
export async function patchRunSegment(
  clipId: string,
  runId: string,
  segmentId: string,
  patch: SegmentEditPayload
): Promise<AnnotationRunPayload> {
  if (IS_STATIC_DEMO) {
    if (!demoClipsCache) {
      throw new Error('Static demo clip cache is not initialized.');
    }
    const clip = demoClipsCache.find((c) => c.id === clipId);
    const run = clip?.runs.find((r) => r.run_id === runId);
    if (!clip || !run) {
      throw new Error(`Run '${runId}' under clip '${clipId}' not found.`);
    }
    const startS = Number(patch.start_s.toFixed(3));
    const endS = Number(patch.end_s.toFixed(3));
    if (!Number.isFinite(startS) || !Number.isFinite(endS) || startS >= endS) {
      throw new Error('Validation failed: start_s must be strictly less than end_s.');
    }
    if (startS < 0 || endS > clip.duration_s + 0.05) {
      throw new Error(`Validation failed: interval must lie within [0, ${clip.duration_s}s].`);
    }

    const subIdx = run.subtasks.findIndex((s) => s.id === segmentId);
    if (subIdx !== -1) {
      const ordered = [...run.subtasks].sort((a, b) => a.start_s - b.start_s);
      const pos = ordered.findIndex((s) => s.id === segmentId);
      const target = ordered[pos];
      if (pos === 0 && Math.abs(startS - target.start_s) > 1e-3) {
        throw new Error('First subtask start boundary is locked to clip start.');
      }
      if (pos === ordered.length - 1 && Math.abs(endS - target.end_s) > 1e-3) {
        throw new Error('Final subtask end boundary is locked to clip end.');
      }
      if (pos > 0 && startS <= ordered[pos - 1].start_s) {
        throw new Error('Start time overlaps previous subtask start.');
      }
      if (pos < ordered.length - 1 && endS >= ordered[pos + 1].end_s) {
        throw new Error('End time overlaps next subtask end.');
      }
      if (pos > 0) {
        ordered[pos - 1].end_s = startS;
      }
      if (pos < ordered.length - 1) {
        ordered[pos + 1].start_s = endS;
      }
      target.revisions = [
        ...(target.revisions ?? []),
        {
          at: new Date().toISOString(),
          author: 'online-demo-reviewer',
          previous: {
            label: target.label,
            start_s: target.start_s,
            end_s: target.end_s,
            review_status: target.review_status,
            review_note: target.review_note,
          },
        },
      ];
      target.label = patch.label;
      target.start_s = startS;
      target.end_s = endS;
      target.review_status = patch.review_status;
      target.review_note = patch.review_note;
      return structuredClone(run);
    }

    const act = run.actions.find((a) => a.id === segmentId);
    if (!act) {
      throw new Error(`Segment '${segmentId}' not found.`);
    }
    act.revisions = [
      ...(act.revisions ?? []),
      {
        at: new Date().toISOString(),
        author: 'online-demo-reviewer',
        previous: {
          label: act.label,
          start_s: act.start_s,
          end_s: act.end_s,
          review_status: act.review_status,
          review_note: act.review_note,
        },
      },
    ];
    act.label = patch.label;
    act.start_s = startS;
    act.end_s = endS;
    act.review_status = patch.review_status;
    act.review_note = patch.review_note;
    return structuredClone(run);
  }

  const response = await fetch(
    `${API_BASE_PREFIX}/api/clips/${encodeURIComponent(clipId)}/runs/${encodeURIComponent(
      runId
    )}/segments/${encodeURIComponent(segmentId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as AnnotationRunPayload;
}

/**
 * Promote a specific annotation run to serve as the clip's sole Ground Truth reference.
 * @param clipId Parent video clip identifier
 * @param runId Annotation run identifier to mark as Ground Truth
 * @returns Updated AnnotationRunPayload with is_ground_truth=true
 */
export async function promoteRunToGroundTruth(
  clipId: string,
  runId: string
): Promise<AnnotationRunPayload> {
  if (IS_STATIC_DEMO) {
    if (!demoClipsCache) {
      throw new Error('Static demo clip cache is not initialized.');
    }
    const clip = demoClipsCache.find((c) => c.id === clipId);
    if (!clip) {
      throw new Error(`Clip '${clipId}' not found.`);
    }
    let promoted: AnnotationRunPayload | null = null;
    for (const r of clip.runs) {
      r.is_ground_truth = r.run_id === runId;
      if (r.is_ground_truth) {
        promoted = r;
      }
    }
    if (!promoted) {
      throw new Error(`Run '${runId}' not found.`);
    }
    return structuredClone(promoted);
  }

  const response = await fetch(
    `${API_BASE_PREFIX}/api/clips/${encodeURIComponent(clipId)}/runs/${encodeURIComponent(
      runId
    )}/ground-truth`,
    { method: 'POST' }
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as AnnotationRunPayload;
}

/**
 * Resolve HTML5 video playback URL for either remote CDN streams, static demo MP4s, or local MP4 files.
 * @param clip Target ClipRecord
 * @returns Streamable video URL supporting HTTP byte-range seeking
 */
export function resolveClipVideoUrl(clip: ClipRecord): string {
  if (clip.source.startsWith('http://') || clip.source.startsWith('https://')) {
    return clip.source;
  }
  if (IS_STATIC_DEMO || clip.source.startsWith('demo-data/')) {
    return withBaseUrl(clip.source);
  }
  return `${API_BASE_PREFIX}/api/clips/${encodeURIComponent(clip.id)}/video`;
}

/**
 * Resolve evidence frame or Contact-Sheet relative image path to a browser URL.
 * @param imagePath Relative asset path stored in evidence_frames or contact_sheets
 * @returns Resolvable image URL
 */
export function resolveEvidenceAssetUrl(imagePath: string): string {
  if (imagePath.startsWith('http://') || imagePath.startsWith('https://')) {
    return imagePath;
  }
  if (imagePath.startsWith('demo-data/')) {
    return withBaseUrl(imagePath);
  }
  if (imagePath.startsWith('evidence/')) {
    return `${TRS_PUBLIC_DEMO_ORIGIN}/${imagePath}`;
  }
  return `${API_BASE_PREFIX}/static/${imagePath.replace(/^\/+/, '')}`;
}

/**
 * Build direct download URL for lossless ego-atlas v0.3.0 JSON export.
 * @param clipId Parent clip ID
 * @param runId Target annotation run ID
 * @returns Download endpoint URL
 */
export function buildExportJsonUrl(clipId: string, runId: string): string {
  return `${API_BASE_PREFIX}/api/clips/${encodeURIComponent(clipId)}/runs/${encodeURIComponent(
    runId
  )}/export/json`;
}

/**
 * Build direct download URL for 10-column TRS CSV export.
 * @param clipId Parent clip ID
 * @param runId Target annotation run ID
 * @returns Download endpoint URL
 */
export function buildExportCsvUrl(clipId: string, runId: string): string {
  return `${API_BASE_PREFIX}/api/clips/${encodeURIComponent(clipId)}/runs/${encodeURIComponent(
    runId
  )}/export/csv`;
}

/**
 * Fetch all persisted BenchmarkSuiteReport records generated by cli/benchmark.py.
 * @returns Ordered list of saved BenchmarkSuiteReport objects
 */
export async function fetchSavedBenchmarkSuites(): Promise<BenchmarkSuiteReport[]> {
  if (IS_STATIC_DEMO) {
    const response = await fetch(withBaseUrl('demo-data/benchmarks/suites.json'));
    if (!response.ok) {
      throw new Error(`Failed to load saved benchmark suites (HTTP ${response.status}).`);
    }
    return (await response.json()) as BenchmarkSuiteReport[];
  }
  const response = await fetch(`${API_BASE_PREFIX}/api/benchmarks`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as BenchmarkSuiteReport[];
}

/**
 * Compute live pairwise segmentation metrics for all runs under a specific clip.
 * @param clipId Target video clip ID
 * @param matchMode Semantic matching criterion
 * @param referenceRunId Optional reference run ID override
 * @returns Computed BenchmarkSuiteReport
 */
export async function fetchLiveClipBenchmark(
  clipId: string,
  matchMode: LabelMatchMode,
  referenceRunId?: string
): Promise<BenchmarkSuiteReport> {
  if (IS_STATIC_DEMO) {
    const response = await fetch(
      withBaseUrl(
        `demo-data/benchmarks/live/${encodeURIComponent(clipId)}_${encodeURIComponent(
          matchMode
        )}.json`
      )
    );
    if (!response.ok) {
      throw new Error(`Failed to load clip benchmark (HTTP ${response.status}).`);
    }
    return (await response.json()) as BenchmarkSuiteReport;
  }
  const params = new URLSearchParams({ match_mode: matchMode });
  if (referenceRunId) {
    params.set('reference_run_id', referenceRunId);
  }
  const response = await fetch(
    `${API_BASE_PREFIX}/api/benchmarks/live/${encodeURIComponent(clipId)}?${params.toString()}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as BenchmarkSuiteReport;
}

/**
 * Fetch cross-scene robustness metrics across unstructured household/tabletop scenes.
 * @param clipId Target video clip ID
 * @param matchMode Semantic matching criterion
 * @param referenceRunId Optional reference run ID override
 * @returns SceneGeneralizationReport
 */
export async function fetchSceneGeneralizationReport(
  clipId: string,
  matchMode: LabelMatchMode,
  referenceRunId?: string
): Promise<SceneGeneralizationReport> {
  if (IS_STATIC_DEMO) {
    const response = await fetch(
      withBaseUrl(
        `demo-data/benchmarks/scene/${encodeURIComponent(clipId)}_${encodeURIComponent(
          matchMode
        )}.json`
      )
    );
    if (!response.ok) {
      throw new Error(`Failed to load scene generalization report (HTTP ${response.status}).`);
    }
    return (await response.json()) as SceneGeneralizationReport;
  }
  const params = new URLSearchParams({ match_mode: matchMode });
  if (referenceRunId) {
    params.set('reference_run_id', referenceRunId);
  }
  const response = await fetch(
    `${API_BASE_PREFIX}/api/benchmarks/scene-generalization/${encodeURIComponent(
      clipId
    )}?${params.toString()}`
  );
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as SceneGeneralizationReport;
}

/**
 * Build CSV download URL for a persisted benchmark suite report.
 * @param suiteId Persisted BenchmarkSuiteReport ID
 * @returns Download endpoint URL
 */
export function buildBenchmarkSuiteCsvUrl(suiteId: string): string {
  return `${API_BASE_PREFIX}/api/benchmarks/${encodeURIComponent(suiteId)}/export/csv`;
}

/**
 * Fetch the synchronized 2x11 tactile glove stream for a clip, or null if none is attached.
 * @param clipId Target video clip ID
 * @param maxSamples Maximum downsampled waveform frames for interactive rendering
 * @returns TactileStreamRecord or null when HTTP 404 is returned
 */
export async function fetchClipTactileStream(
  clipId: string,
  maxSamples = 600
): Promise<TactileStreamRecord | null> {
  if (IS_STATIC_DEMO) {
    const response = await fetch(
      withBaseUrl(`demo-data/tactile/${encodeURIComponent(clipId)}.json`)
    );
    if (response.status === 404) {
      return null;
    }
    if (!response.ok) {
      throw new Error(`Failed to load static tactile stream (HTTP ${response.status}).`);
    }
    return (await response.json()) as TactileStreamRecord;
  }
  const response = await fetch(
    `${API_BASE_PREFIX}/api/tactile/${encodeURIComponent(clipId)}?max_samples=${maxSamples}`
  );
  if (response.status === 404) {
    return null;
  }
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return (await response.json()) as TactileStreamRecord;
}
