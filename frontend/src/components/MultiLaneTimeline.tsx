import {
  type MouseEvent,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type {
  AnnotationRunPayload,
  ClipRecord,
  SegmentSpan,
} from '../types/annotation-schema';
import {
  type ObjectsLaneItem,
  buildObjectsLaneItems,
  computeTimelineTickStep,
  extractPrefixedSegmentCode,
  extractShortSegmentTag,
  formatClockTime,
  formatRulerTick,
  isSafeHttpUrl,
  packIntervalLanes,
} from '../utils/time-lanes';

export interface MultiLaneTimelineProps {
  clip: ClipRecord;
  activeRun: AnnotationRunPayload | null;
  selectedSegmentId: string;
  currentTime: number;
  isPlaying?: boolean;
  onSelectSegment: (segment: SegmentSpan) => void;
  onSeekToTime: (seconds: number) => void;
}

type LaneKind = 'subtask' | 'action' | 'overlap' | 'left-hand' | 'right-hand';

interface TimelineLaneRow {
  rowKey: string;
  label: string;
  kind: LaneKind;
  isHandLane: boolean;
  items: SegmentSpan[];
}

const LABEL_COLUMN_WIDTH_PX = 96;
const DEFAULT_LONG_CLIP_PX_PER_SEC = 24;
const LONG_CLIP_THRESHOLD_SEC = 90;
const MIN_ZOOM_PX_PER_SEC = 4;
const MAX_ZOOM_PX_PER_SEC = 120;
const FULL_LABEL_MIN_WIDTH_PX = 64;
const PLAYHEAD_ANCHOR_RATIO = 0.38;

/**
 * Format inside-bar segment text according to zoomed pixel width and lane type.
 */
function formatSegmentBarText(
  seg: SegmentSpan,
  kind: LaneKind,
  widthPx: number
): string {
  if (widthPx < FULL_LABEL_MIN_WIDTH_PX) {
    return extractShortSegmentTag(seg.id);
  }
  if (kind === 'left-hand' || kind === 'right-hand') {
    const handKey = kind === 'left-hand' ? 'left' : 'right';
    const prefix = kind === 'left-hand' ? 'L' : 'R';
    const roleDesc = seg.hand_roles?.[handKey]?.trim();
    return `${prefix}: ${roleDesc || seg.label}`;
  }
  const code = extractPrefixedSegmentCode(seg.id);
  return `${code} ${seg.label}`;
}

/**
 * Horizontally scrollable, zoomable, auto-scrolling multi-lane timeline (CyberAtlas timeflow style)
 * rendering Subtask, Action/Overlap, Left hand, Right hand, Objects, and dynamic PTS ruler ticks.
 */
function MultiLaneTimelineComponent({
  clip,
  activeRun,
  selectedSegmentId,
  currentTime,
  isPlaying = false,
  onSelectSegment,
  onSeekToTime,
}: MultiLaneTimelineProps) {
  const scrollViewportRef = useRef<HTMLDivElement>(null);
  const [viewportWidth, setViewportWidth] = useState<number>(960);
  const [pxPerSec, setPxPerSec] = useState<number | null>(() =>
    clip.duration_s > LONG_CLIP_THRESHOLD_SEC ? DEFAULT_LONG_CLIP_PX_PER_SEC : null
  );
  const [autoScroll, setAutoScroll] = useState<boolean>(true);

  const prevClipIdRef = useRef<string>(clip.id);
  const prevSelectedSegmentIdRef = useRef<string>(selectedSegmentId);
  const prevCurrentTimeRef = useRef<number>(currentTime);
  const suppressNextSeekScrollRef = useRef<boolean>(false);

  // Reset default zoom (24 px/s for clips > 90s, Fit otherwise) and scroll position when switching clips.
  useEffect(() => {
    if (prevClipIdRef.current !== clip.id) {
      prevClipIdRef.current = clip.id;
      const nextZoom =
        clip.duration_s > LONG_CLIP_THRESHOLD_SEC ? DEFAULT_LONG_CLIP_PX_PER_SEC : null;
      setPxPerSec(nextZoom);
      prevSelectedSegmentIdRef.current = selectedSegmentId;
      if (scrollViewportRef.current) {
        scrollViewportRef.current.scrollLeft = 0;
      }
    }
  }, [clip.id, clip.duration_s, selectedSegmentId]);

  // Observe scroll viewport width so Fit mode and auto-scroll 38% anchor stay responsive.
  useEffect(() => {
    const el = scrollViewportRef.current;
    if (!el) {
      return undefined;
    }
    const updateWidth = () => {
      if (el.clientWidth > 0) {
        setViewportWidth(el.clientWidth);
      }
    };
    updateWidth();

    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', updateWidth);
      return () => window.removeEventListener('resize', updateWidth);
    }

    const observer = new ResizeObserver(() => updateWidth());
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const availableTrackWidth = Math.max(280, viewportWidth - LABEL_COLUMN_WIDTH_PX);
  const safeDuration = Math.max(0.01, clip.duration_s);
  const isFitMode = pxPerSec === null;

  const trackWidthPx = useMemo(() => {
    if (pxPerSec === null) {
      return availableTrackWidth;
    }
    return Math.max(availableTrackWidth, Math.ceil(safeDuration * pxPerSec));
  }, [availableTrackWidth, pxPerSec, safeDuration]);

  const effectivePxPerSec = trackWidthPx / safeDuration;
  const playheadPx = Math.max(
    0,
    Math.min(trackWidthPx, currentTime * effectivePxPerSec)
  );

  // Latest geometry ref used by Ctrl+Wheel zoom and explicit segment-selection centering.
  const metricsRef = useRef({
    effectivePxPerSec,
    viewportWidth,
    availableTrackWidth,
    safeDuration,
    activeRun,
  });
  metricsRef.current = {
    effectivePxPerSec,
    viewportWidth,
    availableTrackWidth,
    safeDuration,
    activeRun,
  };

  // Non-passive Ctrl+Wheel / Meta+Wheel zoom anchored at hovered timestamp.
  useEffect(() => {
    const viewportEl = scrollViewportRef.current;
    if (!viewportEl) {
      return undefined;
    }

    const handleWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) {
        return;
      }
      event.preventDefault();

      const {
        effectivePxPerSec: curScale,
        availableTrackWidth: availW,
        safeDuration: dur,
      } = metricsRef.current;

      const rect = viewportEl.getBoundingClientRect();
      const cursorViewportX = Math.max(
        0,
        event.clientX - rect.left - LABEL_COLUMN_WIDTH_PX
      );
      const anchorTimeSec = Math.max(
        0,
        Math.min(dur, (viewportEl.scrollLeft + cursorViewportX) / Math.max(0.01, curScale))
      );

      const zoomFactor = event.deltaY < 0 ? 1.22 : 1 / 1.22;
      const rawNext = curScale * zoomFactor;
      const clampedNext = Math.max(
        MIN_ZOOM_PX_PER_SEC,
        Math.min(MAX_ZOOM_PX_PER_SEC, Math.round(rawNext * 10) / 10)
      );

      if (clampedNext * dur <= availW * 1.02 && event.deltaY > 0) {
        setPxPerSec(null);
        viewportEl.scrollLeft = 0;
        return;
      }

      setPxPerSec(clampedNext);
      window.requestAnimationFrame(() => {
        if (scrollViewportRef.current) {
          scrollViewportRef.current.scrollLeft = Math.max(
            0,
            anchorTimeSec * clampedNext - cursorViewportX
          );
        }
      });
    };

    viewportEl.addEventListener('wheel', handleWheel, { passive: false });
    return () => viewportEl.removeEventListener('wheel', handleWheel);
  }, []);

  // Auto-scroll playhead smoothly around 38% of viewport width during playback or transport/slider seeks,
  // while never snapping back when the user pauses and manually scrolls horizontally.
  useEffect(() => {
    const timeChanged = Math.abs(currentTime - prevCurrentTimeRef.current) > 1e-4;
    prevCurrentTimeRef.current = currentTime;

    if (suppressNextSeekScrollRef.current) {
      suppressNextSeekScrollRef.current = false;
      return;
    }
    if (!autoScroll) {
      return;
    }
    if (!isPlaying && !timeChanged) {
      return;
    }
    const viewportEl = scrollViewportRef.current;
    if (!viewportEl) {
      return;
    }
    const maxScroll = Math.max(0, viewportEl.scrollWidth - viewportEl.clientWidth);
    const desiredScroll = Math.max(
      0,
      Math.min(maxScroll, playheadPx - viewportWidth * PLAYHEAD_ANCHOR_RATIO)
    );
    if (Math.abs(viewportEl.scrollLeft - desiredScroll) >= 0.5) {
      viewportEl.scrollLeft = desiredScroll;
    }
  }, [autoScroll, currentTime, isPlaying, playheadPx, viewportWidth]);

  // Center viewport when user explicitly selects a different segment (without snapping while paused & scrolling).
  useEffect(() => {
    if (prevSelectedSegmentIdRef.current === selectedSegmentId) {
      return;
    }
    prevSelectedSegmentIdRef.current = selectedSegmentId;
    if (!selectedSegmentId) {
      return;
    }
    const viewportEl = scrollViewportRef.current;
    const {
      activeRun: runNow,
      effectivePxPerSec: scaleNow,
      viewportWidth: vpW,
      availableTrackWidth: trackVpW,
    } = metricsRef.current;
    if (!viewportEl || !runNow) {
      return;
    }

    const targetSeg =
      runNow.actions.find((s) => s.id === selectedSegmentId) ??
      runNow.subtasks.find((s) => s.id === selectedSegmentId);
    if (!targetSeg) {
      return;
    }

    const segStartPx = targetSeg.start_s * scaleNow;
    const segWidthPx = (targetSeg.end_s - targetSeg.start_s) * scaleNow;
    const anchorPx =
      segWidthPx <= trackVpW * 0.65
        ? segStartPx + segWidthPx * 0.5 - vpW * PLAYHEAD_ANCHOR_RATIO
        : segStartPx - vpW * 0.24;

    const maxScroll = Math.max(0, viewportEl.scrollWidth - viewportEl.clientWidth);
    viewportEl.scrollTo({
      left: Math.max(0, Math.min(maxScroll, anchorPx)),
      behavior: 'smooth',
    });
  }, [selectedSegmentId]);

  const handleCenterPlayhead = useCallback(() => {
    const viewportEl = scrollViewportRef.current;
    if (!viewportEl) {
      return;
    }
    const maxScroll = Math.max(0, viewportEl.scrollWidth - viewportEl.clientWidth);
    const desired = Math.max(
      0,
      Math.min(maxScroll, playheadPx - viewportWidth * PLAYHEAD_ANCHOR_RATIO)
    );
    viewportEl.scrollTo({ left: desired, behavior: 'smooth' });
  }, [playheadPx, viewportWidth]);

  const handleStepZoom = useCallback(
    (direction: -1 | 1) => {
      const base = pxPerSec ?? effectivePxPerSec;
      const factor = direction > 0 ? 1.35 : 1 / 1.35;
      const next = Math.max(
        MIN_ZOOM_PX_PER_SEC,
        Math.min(MAX_ZOOM_PX_PER_SEC, Math.round(base * factor))
      );
      if (direction < 0 && next * safeDuration <= availableTrackWidth * 1.02) {
        setPxPerSec(null);
        return;
      }
      setPxPerSec(next);
    },
    [availableTrackWidth, effectivePxPerSec, pxPerSec, safeDuration]
  );

  const laneRows = useMemo<TimelineLaneRow[]>(() => {
    if (!activeRun) {
      return [];
    }
    const rows: TimelineLaneRow[] = [
      {
        rowKey: 'subtask-main',
        label: 'Subtask',
        kind: 'subtask',
        isHandLane: false,
        items: activeRun.subtasks,
      },
    ];

    const actionLanes = packIntervalLanes(activeRun.actions);
    if (actionLanes.length === 0) {
      rows.push({
        rowKey: 'action-lane-0',
        label: 'Action',
        kind: 'action',
        isHandLane: false,
        items: [],
      });
    } else {
      actionLanes.forEach((items, idx) => {
        rows.push({
          rowKey: `action-lane-${idx}`,
          label: idx === 0 ? 'Action' : idx === 1 ? 'Overlap' : `Overlap ${idx}`,
          kind: idx === 0 ? 'action' : 'overlap',
          isHandLane: false,
          items,
        });
      });
    }

    const leftHandActions = activeRun.actions.filter(
      (a) => a.hands === 'left' || a.hands === 'both'
    );
    const leftPacked = packIntervalLanes(leftHandActions);
    (leftPacked.length > 0 ? leftPacked : [[]]).forEach((items, idx) => {
      rows.push({
        rowKey: `left-hand-${idx}`,
        label: idx === 0 ? 'Left hand' : `Left hand ${idx + 1}`,
        kind: 'left-hand',
        isHandLane: true,
        items,
      });
    });

    const rightHandActions = activeRun.actions.filter(
      (a) => a.hands === 'right' || a.hands === 'both'
    );
    const rightPacked = packIntervalLanes(rightHandActions);
    (rightPacked.length > 0 ? rightPacked : [[]]).forEach((items, idx) => {
      rows.push({
        rowKey: `right-hand-${idx}`,
        label: idx === 0 ? 'Right hand' : `Right hand ${idx + 1}`,
        kind: 'right-hand',
        isHandLane: true,
        items,
      });
    });

    return rows;
  }, [activeRun]);

  const objectsLaneItems = useMemo<ObjectsLaneItem[]>(() => {
    if (!activeRun) {
      return [];
    }
    return buildObjectsLaneItems(activeRun.actions);
  }, [activeRun]);

  const handleTrackSeekClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget) {
        return;
      }
      const rect = event.currentTarget.getBoundingClientRect();
      if (rect.width <= 0 || effectivePxPerSec <= 0) {
        return;
      }
      const offsetPx = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
      const targetSeconds = Math.max(
        0,
        Math.min(clip.duration_s, offsetPx / effectivePxPerSec)
      );
      suppressNextSeekScrollRef.current = true;
      onSeekToTime(targetSeconds);
    },
    [clip.duration_s, effectivePxPerSec, onSeekToTime]
  );

  const { majorTicks, minorTicks } = useMemo(() => {
    const { majorStepSec, minorStepSec } = computeTimelineTickStep(
      isFitMode,
      effectivePxPerSec,
      safeDuration
    );
    const majors: number[] = [];
    const minors: number[] = [];

    for (let t = 0; t <= safeDuration + 1e-4; t += majorStepSec) {
      majors.push(Math.round(t * 100) / 100);
    }
    if (minorStepSec > 0 && minorStepSec * effectivePxPerSec >= 10) {
      for (let t = 0; t <= safeDuration + 1e-4; t += minorStepSec) {
        const rounded = Math.round(t * 100) / 100;
        if (Math.abs(rounded % majorStepSec) > 1e-3) {
          minors.push(rounded);
        }
      }
    }
    return { majorTicks: majors, minorTicks: minors };
  }, [effectivePxPerSec, isFitMode, safeDuration]);

  const visibleWindowSec = Math.min(
    safeDuration,
    availableTrackWidth / Math.max(0.01, effectivePxPerSec)
  );

  return (
    <div className="timeline-section">
      <div className="timeline-heading">
        <div className="timeline-heading-left">
          <strong>Timeline</strong>
          <span className="timeline-scale-badge">
            {isFitMode
              ? `Fit (${effectivePxPerSec.toFixed(1)} px/s)`
              : `${Math.round(effectivePxPerSec)} px/s · ~${Math.round(visibleWindowSec)}s view`}
          </span>
          <span className="timeline-legend-hint">
            Highlighted = playing · outline = selected · Ctrl+Wheel zoom
          </span>
        </div>

        <div className="timeline-controls" role="toolbar" aria-label="Timeline zoom and scroll controls">
          <div className="timeline-zoom-group">
            <button
              type="button"
              className={`timeline-ctrl-btn${isFitMode ? ' active' : ''}`}
              onClick={() => {
                setPxPerSec(null);
                if (scrollViewportRef.current) {
                  scrollViewportRef.current.scrollLeft = 0;
                }
              }}
              title="Fit entire recording duration into viewport width"
            >
              Fit
            </button>
            <button
              type="button"
              className="timeline-ctrl-btn icon-btn"
              onClick={() => handleStepZoom(-1)}
              aria-label="Zoom out timeline"
              title="Zoom out timeline (-)"
            >
              −
            </button>
            <button
              type="button"
              className={`timeline-ctrl-btn${pxPerSec === 10 ? ' active' : ''}`}
              onClick={() => setPxPerSec(10)}
              title="10 pixels per second (~90s visible window)"
            >
              10 px/s
            </button>
            <button
              type="button"
              className={`timeline-ctrl-btn${pxPerSec === 24 ? ' active' : ''}`}
              onClick={() => setPxPerSec(24)}
              title="24 pixels per second (~40s visible window, CyberAtlas default)"
            >
              24 px/s
            </button>
            <button
              type="button"
              className={`timeline-ctrl-btn${pxPerSec === 45 ? ' active' : ''}`}
              onClick={() => setPxPerSec(45)}
              title="45 pixels per second (fine boundary inspection)"
            >
              45 px/s
            </button>
            <button
              type="button"
              className="timeline-ctrl-btn icon-btn"
              onClick={() => handleStepZoom(1)}
              aria-label="Zoom in timeline"
              title="Zoom in timeline (+)"
            >
              +
            </button>
          </div>

          <div className="timeline-follow-group">
            <button
              type="button"
              aria-pressed={autoScroll}
              className={`timeline-ctrl-btn${autoScroll ? ' active' : ''}`}
              onClick={() => setAutoScroll((prev) => !prev)}
              title="Automatically scroll timeline to follow playhead while video plays"
            >
              Auto-scroll {autoScroll ? 'ON' : 'OFF'}
            </button>
            <button
              type="button"
              className="timeline-ctrl-btn"
              onClick={handleCenterPlayhead}
              title="Center viewport on current playhead timestamp"
            >
              Center
            </button>
          </div>
        </div>
      </div>

      <div
        ref={scrollViewportRef}
        className="timeline-scroll-viewport"
        aria-label="Synchronized multi-lane timeline"
      >
        <div
          className="timeline-canvas"
          style={{ width: `${LABEL_COLUMN_WIDTH_PX + trackWidthPx}px` }}
        >
          <span
            className="timeline-playhead-line"
            style={{ left: `${LABEL_COLUMN_WIDTH_PX + playheadPx}px` }}
            aria-hidden="true"
          />

          {laneRows.map((row) => (
            <div
              key={row.rowKey}
              className={`timeline-row timeflow-row lane-kind-${row.kind}${
                row.isHandLane ? ' hand-lane-row' : ''
              }`}
              style={{
                gridTemplateColumns: `${LABEL_COLUMN_WIDTH_PX}px ${trackWidthPx}px`,
              }}
            >
              <span className={`lane-label accent-${row.kind}`}>{row.label}</span>
              <div
                className="lane"
                style={{ width: `${trackWidthPx}px` }}
                onClick={handleTrackSeekClick}
                role="presentation"
              >
                {row.items.map((seg) => {
                  const leftPx = seg.start_s * effectivePxPerSec;
                  const rawWidthPx = (seg.end_s - seg.start_s) * effectivePxPerSec;
                  const widthPx = Math.max(4, rawWidthPx - 1);
                  const isSelected = seg.id === selectedSegmentId;
                  const isPlayingNow =
                    currentTime >= seg.start_s && currentTime < seg.end_s;
                  const isUnobserved =
                    Boolean(seg.observability) && seg.observability !== 'observed';

                  const classNames = [
                    'span-bar',
                    seg.level,
                    row.isHandLane ? 'hand-bar' : '',
                    row.kind === 'left-hand' ? 'left-hand-bar' : '',
                    row.kind === 'right-hand' ? 'right-hand-bar' : '',
                    row.isHandLane && seg.hands === 'both' ? 'both-hands' : '',
                    widthPx >= FULL_LABEL_MIN_WIDTH_PX ? 'wide-label' : 'compact-tag',
                    isUnobserved ? 'unobserved' : '',
                    isSelected ? 'selected' : '',
                    isPlayingNow ? 'playing' : '',
                  ]
                    .filter(Boolean)
                    .join(' ');

                  const barText = formatSegmentBarText(seg, row.kind, widthPx);
                  const tooltip = `${formatClockTime(seg.start_s)}–${formatClockTime(
                    seg.end_s
                  )} · ${seg.label}${seg.hands !== 'unknown' ? ` (${seg.hands})` : ''}`;

                  return (
                    <button
                      key={`${row.rowKey}-${seg.id}`}
                      type="button"
                      className={classNames}
                      style={{ left: `${leftPx}px`, width: `${widthPx}px` }}
                      title={tooltip}
                      aria-label={tooltip}
                      onClick={() => onSelectSegment(seg)}
                    >
                      <span className="span-bar-text">{barText}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}

          {activeRun && (
            <div
              className="timeline-row timeflow-row objects-lane-row lane-kind-objects"
              style={{
                gridTemplateColumns: `${LABEL_COLUMN_WIDTH_PX}px ${trackWidthPx}px`,
              }}
            >
              <span className="lane-label accent-objects">Objects</span>
              <div
                className="lane objects-lane"
                style={{ width: `${trackWidthPx}px` }}
                onClick={handleTrackSeekClick}
                role="presentation"
              >
                {objectsLaneItems.map((objSpan) => {
                  const leftPx = objSpan.start_s * effectivePxPerSec;
                  const rawWidthPx =
                    (objSpan.end_s - objSpan.start_s) * effectivePxPerSec;
                  const widthPx = Math.max(4, rawWidthPx - 1);
                  const isPlayingNow =
                    currentTime >= objSpan.start_s && currentTime < objSpan.end_s;
                  const isSelected = objSpan.targetSegment.id === selectedSegmentId;

                  const classNames = [
                    'span-bar',
                    'objects-bar',
                    widthPx >= 36 ? 'wide-label' : 'compact-tag',
                    isSelected ? 'selected' : '',
                    isPlayingNow ? 'playing' : '',
                  ]
                    .filter(Boolean)
                    .join(' ');

                  const displayText =
                    widthPx >= 36
                      ? objSpan.label
                      : objSpan.label.split(' / ')[0] ?? objSpan.label;
                  const tooltip = `${formatClockTime(objSpan.start_s)}–${formatClockTime(
                    objSpan.end_s
                  )} · Objects: ${objSpan.label}`;

                  return (
                    <button
                      key={objSpan.id}
                      type="button"
                      className={classNames}
                      style={{ left: `${leftPx}px`, width: `${widthPx}px` }}
                      title={tooltip}
                      aria-label={tooltip}
                      onClick={() => onSelectSegment(objSpan.targetSegment)}
                    >
                      <span className="span-bar-text">{displayText}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div
            className="timeline-ruler-row"
            style={{
              gridTemplateColumns: `${LABEL_COLUMN_WIDTH_PX}px ${trackWidthPx}px`,
            }}
          >
            <span className="lane-label ruler-corner">Time</span>
            <div
              className="timeline-ruler-track"
              style={{ width: `${trackWidthPx}px` }}
              onClick={handleTrackSeekClick}
              role="presentation"
            >
              {minorTicks.map((tickSec) => (
                <span
                  key={`minor-${tickSec}`}
                  className="ruler-minor-tick"
                  style={{ left: `${tickSec * effectivePxPerSec}px` }}
                />
              ))}
              {majorTicks.map((tickSec) => {
                const leftPx = tickSec * effectivePxPerSec;
                const isNearRightEdge = trackWidthPx - leftPx < 28;
                return (
                  <span
                    key={`major-${tickSec}`}
                    className={`ruler-major-tick${
                      tickSec === 0
                        ? ' align-start'
                        : isNearRightEdge
                          ? ' align-end'
                          : ''
                    }`}
                    style={{ left: `${leftPx}px` }}
                  >
                    <i className="ruler-tick-mark" />
                    <b>{formatRulerTick(tickSec)}</b>
                  </span>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {activeRun && (
        <details className="outcome-drawer">
          <summary>Observed outcome &amp; limits</summary>
          <p>
            <strong>Assigned instruction:</strong>{' '}
            {activeRun.assigned_instruction ?? 'Not provided in public metadata'} ·{' '}
            <strong>Task success:</strong> <code>{activeRun.task_success}</code>
          </p>
          {activeRun.inferred_goal && (
            <p>
              <strong>Inferred goal:</strong> {activeRun.inferred_goal}
            </p>
          )}
          <p>
            <strong>Visible outcome:</strong>{' '}
            {activeRun.visible_outcome || 'Not specified.'}
          </p>
          {activeRun.unknowns.length > 0 && (
            <ul className="unknowns-list">
              {activeRun.unknowns.map((item, index) => (
                <li key={`${activeRun.run_id}-unk-${index}`}>{item}</li>
              ))}
            </ul>
          )}
          <p className="muted">
            Evidence uses source presentation timestamps. Semantic boundaries are
            content-driven estimates rather than fixed frame or second buckets.
          </p>
        </details>
      )}

      {clip.credit && (
        <div className="source-credit-bar">
          <span>{clip.credit.attribution}</span>
          <div className="credit-links">
            {isSafeHttpUrl(clip.credit.source_url) && (
              <a
                href={clip.credit.source_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                Source recording ↗
              </a>
            )}
            {isSafeHttpUrl(clip.credit.license_url) ? (
              <a
                href={clip.credit.license_url}
                target="_blank"
                rel="noopener noreferrer"
              >
                {clip.credit.license} ↗
              </a>
            ) : (
              <span>{clip.credit.license}</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export const MultiLaneTimeline = memo(MultiLaneTimelineComponent);
export default MultiLaneTimeline;
