import type {
  EvidenceFrameRef,
  HandSide,
  SegmentLevel,
  SegmentSpan,
} from '../types/annotation-schema';

const INTERVAL_TOLERANCE_SECONDS = 1e-6;
const SIMULTANEOUS_ONSET_TOLERANCE_SECONDS = 1e-7;

export interface StepContextResult {
  current: SegmentSpan | null;
  active: SegmentSpan[];
  index: number;
  count: number;
  previous: SegmentSpan | null;
  next: SegmentSpan | null;
  replay: SegmentSpan | null;
  progress: number;
  isRecordingEnded: boolean;
}

/**
 * Format seconds into tabular M:SS.cc clock notation matching TRS UI conventions.
 * @param seconds Video presentation timestamp in seconds
 * @returns Formatted clock string (e.g., "0:54.87" or "1:05.37")
 */
export function formatClockTime(seconds: number): string {
  const clamped = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const centiseconds = Math.round(clamped * 100);
  const wholeMinutes = Math.floor(centiseconds / 6000);
  const remainderSeconds = ((centiseconds % 6000) / 100).toFixed(2).padStart(5, '0');
  return `${wholeMinutes}:${remainderSeconds}`;
}

/**
 * Format hand laterality into human-readable TRS badge labels ("Both hands", "Left hand", etc.).
 * @param hands HandSide enum value
 * @returns Title-cased TRS hand badge string
 */
export function formatHandBadge(hands: HandSide): string {
  if (hands === 'both') {
    return 'Both hands';
  }
  if (hands === 'left') {
    return 'Left hand';
  }
  if (hands === 'right') {
    return 'Right hand';
  }
  return 'Hand unknown';
}

/**
 * Compute TRS step navigation context, treating concurrent bimanual actions starting together as one stop.
 * @param subtasks Clip subtask spans
 * @param actions Clip action spans
 * @param clipDuration Total clip duration in seconds
 * @param currentTime Current playback timestamp in seconds
 * @param level Active navigation level ('subtask' or 'action')
 * @returns Step navigation context matching TRS AnnotationCore.stepContext
 */
export function computeStepContext(
  subtasks: SegmentSpan[],
  actions: SegmentSpan[],
  clipDuration: number,
  currentTime: number,
  level: SegmentLevel = 'subtask'
): StepContextResult {
  const sourceItems = level === 'action' ? actions : subtasks;
  // Concurrent labels starting together (e.g., right cut + left hold) form one navigation stop,
  // prioritizing the active manipulation verb over 'hold'.
  const steps = [...sourceItems]
    .sort(
      (a, b) =>
        a.start_s - b.start_s || (a.verb === 'hold' ? 1 : 0) - (b.verb === 'hold' ? 1 : 0)
    )
    .filter(
      (seg, idx, arr) =>
        idx === 0 ||
        Math.abs(seg.start_s - arr[idx - 1].start_s) > SIMULTANEOUS_ONSET_TOLERANCE_SECONDS
    );

  const active = sourceItems.filter(
    (seg) => seg.start_s <= currentTime && currentTime < seg.end_s
  );
  const current = active.find((seg) => seg.verb !== 'hold') ?? active[0] ?? null;

  let index = current
    ? steps.findIndex(
        (seg) => Math.abs(seg.start_s - current.start_s) < SIMULTANEOUS_ONSET_TOLERANCE_SECONDS
      )
    : -1;
  if (!current) {
    for (let i = 0; i < steps.length; i += 1) {
      if (steps[i].start_s <= currentTime) {
        index = i;
      }
    }
  }

  const isRecordingEnded = clipDuration > 0 && currentTime >= clipDuration;
  const progress = current
    ? Math.min(
        1,
        Math.max(0, (currentTime - current.start_s) / Math.max(1e-6, current.end_s - current.start_s))
      )
    : 0;

  return {
    current,
    active,
    index,
    count: steps.length,
    previous: current ? (index > 0 ? steps[index - 1] : null) : steps[index] ?? null,
    next: steps[index + 1] ?? null,
    replay: current ?? steps[index] ?? null,
    progress,
    isRecordingEnded,
  };
}

/**
 * Pack potentially overlapping temporal spans into minimal non-overlapping horizontal lanes.
 * @param segments Candidate spans (e.g., actions or single-hand actions)
 * @returns Ordered array of non-overlapping lane rows
 */
export function packIntervalLanes(segments: SegmentSpan[]): SegmentSpan[][] {
  if (segments.length === 0) {
    return [];
  }
  const sorted = [...segments].sort(
    (left, right) => left.start_s - right.start_s || right.end_s - left.end_s
  );
  const lanes: SegmentSpan[][] = [];

  for (const span of sorted) {
    let placed = false;
    for (const lane of lanes) {
      const tailSpan = lane[lane.length - 1];
      if (tailSpan.end_s <= span.start_s + INTERVAL_TOLERANCE_SECONDS) {
        lane.push(span);
        placed = true;
        break;
      }
    }
    if (!placed) {
      lanes.push([span]);
    }
  }
  return lanes;
}

/**
 * Locate the closest timestamped evidence frame in O(log N) via binary search.
 * @param frames Chronologically sorted evidence frame pool
 * @param targetSeconds Desired playback timestamp in seconds
 * @returns Closest EvidenceFrameRef or null if pool is empty
 */
export function findNearestEvidenceFrame(
  frames: EvidenceFrameRef[],
  targetSeconds: number
): EvidenceFrameRef | null {
  if (frames.length === 0) {
    return null;
  }
  let lowIdx = 0;
  let highIdx = frames.length - 1;

  while (lowIdx < highIdx) {
    const midIdx = Math.floor((lowIdx + highIdx) / 2);
    if (frames[midIdx].time_s < targetSeconds) {
      lowIdx = midIdx + 1;
    } else {
      highIdx = midIdx;
    }
  }

  const prevCandidate = frames[Math.max(0, lowIdx - 1)];
  const nextCandidate = frames[lowIdx];
  return Math.abs(prevCandidate.time_s - targetSeconds) <=
    Math.abs(nextCandidate.time_s - targetSeconds)
    ? prevCandidate
    : nextCandidate;
}

/**
 * Extract compact numeric badge text from a canonical segment ID (e.g., "M7.a04" -> "4").
 * @param segmentId Canonical segment identifier
 * @returns Short display label for timeline bars
 */
export function extractShortSegmentTag(segmentId: string): string {
  const suffix = segmentId.split('.').pop() ?? segmentId;
  return suffix.replace(/^[as]0?/, '');
}

/**
 * Validate external attribution URLs to prevent javascript: or data: URI injection.
 * @param candidateUrl External URL string from clip metadata
 * @returns True if URL strictly uses http: or https: protocol
 */
export function isSafeHttpUrl(candidateUrl: string): boolean {
  if (!candidateUrl) {
    return false;
  }
  try {
    const parsed = new URL(candidateUrl);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}
