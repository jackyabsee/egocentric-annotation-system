import { type MouseEvent, memo, useCallback, useMemo } from 'react';
import type {
  AnnotationRunPayload,
  ClipRecord,
  SegmentSpan,
} from '../types/annotation-schema';
import {
  extractShortSegmentTag,
  formatClockTime,
  isSafeHttpUrl,
  packIntervalLanes,
} from '../utils/time-lanes';

export interface MultiLaneTimelineProps {
  clip: ClipRecord;
  activeRun: AnnotationRunPayload | null;
  selectedSegmentId: string;
  currentTime: number;
  onSelectSegment: (segment: SegmentSpan) => void;
  onSeekToTime: (seconds: number) => void;
}

interface TimelineLaneRow {
  rowKey: string;
  label: string;
  isHandLane: boolean;
  items: SegmentSpan[];
}

/**
 * Hierarchical and bimanual timeline rendering Subtask, Action/Overlap, Left-Hand, and Right-Hand lanes.
 */
function MultiLaneTimelineComponent({
  clip,
  activeRun,
  selectedSegmentId,
  currentTime,
  onSelectSegment,
  onSeekToTime,
}: MultiLaneTimelineProps) {
  const laneRows = useMemo<TimelineLaneRow[]>(() => {
    if (!activeRun) {
      return [];
    }
    const rows: TimelineLaneRow[] = [
      {
        rowKey: 'subtask-main',
        label: 'Subtask',
        isHandLane: false,
        items: activeRun.subtasks,
      },
    ];

    const actionLanes = packIntervalLanes(activeRun.actions);
    actionLanes.forEach((items, idx) => {
      rows.push({
        rowKey: `action-lane-${idx}`,
        label: idx === 0 ? 'Action' : idx === 1 ? 'Overlap' : `Overlap ${idx}`,
        isHandLane: false,
        items,
      });
    });

    const leftHandActions = activeRun.actions.filter(
      (a) => a.hands === 'left' || a.hands === 'both'
    );
    packIntervalLanes(leftHandActions).forEach((items, idx) => {
      rows.push({
        rowKey: `left-hand-${idx}`,
        label: idx === 0 ? 'Left hand' : `Left hand ${idx + 1}`,
        isHandLane: true,
        items,
      });
    });

    const rightHandActions = activeRun.actions.filter(
      (a) => a.hands === 'right' || a.hands === 'both'
    );
    packIntervalLanes(rightHandActions).forEach((items, idx) => {
      rows.push({
        rowKey: `right-hand-${idx}`,
        label: idx === 0 ? 'Right hand' : `Right hand ${idx + 1}`,
        isHandLane: true,
        items,
      });
    });

    return rows;
  }, [activeRun]);

  const handleLaneBackgroundClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget) {
        return;
      }
      const rect = event.currentTarget.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      onSeekToTime(ratio * clip.duration_s);
    },
    [clip.duration_s, onSeekToTime]
  );

  const playheadPercent =
    clip.duration_s > 0
      ? Math.max(0, Math.min(100, (currentTime / clip.duration_s) * 100))
      : 0;

  const tickFractions = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="timeline-section">
      <div className="timeline-heading">
        <strong>Timeline</strong>
        <span>Highlighted = playing now · outline = selected</span>
      </div>

      <div className="timeline-lanes">
        {laneRows.map((row) => (
          <div
            key={row.rowKey}
            className={`timeline-row${row.isHandLane ? ' hand-lane-row' : ''}`}
          >
            <span className="lane-label">{row.label}</span>
            <div
              className="lane"
              onClick={handleLaneBackgroundClick}
              role="presentation"
            >
              {row.items.map((seg) => {
                const leftPct = (seg.start_s / clip.duration_s) * 100;
                const widthPct = Math.max(
                  0.35,
                  ((seg.end_s - seg.start_s) / clip.duration_s) * 100
                );
                const isSelected = seg.id === selectedSegmentId;
                const isPlayingNow =
                  currentTime >= seg.start_s && currentTime < seg.end_s;
                const isUnobserved =
                  Boolean(seg.observability) && seg.observability !== 'observed';

                const classNames = [
                  'span-bar',
                  seg.level,
                  row.isHandLane ? 'hand-bar' : '',
                  row.isHandLane && seg.hands === 'both' ? 'both-hands' : '',
                  isUnobserved ? 'unobserved' : '',
                  isSelected ? 'selected' : '',
                  isPlayingNow ? 'playing' : '',
                ]
                  .filter(Boolean)
                  .join(' ');

                const tooltip = `${formatClockTime(seg.start_s)}–${formatClockTime(
                  seg.end_s
                )} · ${seg.label}${seg.hands !== 'unknown' ? ` (${seg.hands})` : ''}`;

                return (
                  <button
                    key={`${row.rowKey}-${seg.id}`}
                    type="button"
                    className={classNames}
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                    title={tooltip}
                    aria-label={tooltip}
                    onClick={() => onSelectSegment(seg)}
                  >
                    {extractShortSegmentTag(seg.id)}
                  </button>
                );
              })}

              <span className="playhead" style={{ left: `${playheadPercent}%` }} />
            </div>
          </div>
        ))}

        <div className="timeline-ticks">
          {tickFractions.map((fraction) => (
            <span key={fraction}>{formatClockTime(clip.duration_s * fraction)}</span>
          ))}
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
