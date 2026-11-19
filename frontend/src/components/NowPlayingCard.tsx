import { memo, useMemo } from 'react';
import type {
  AnnotationRunPayload,
  SegmentLevel,
  SegmentSpan,
} from '../types/annotation-schema';
import {
  computeStepContext,
  formatClockTime,
  formatHandBadge,
} from '../utils/time-lanes';

export interface NowPlayingCardProps {
  clipDurationSeconds: number;
  navigationLevel: SegmentLevel;
  activeRun: AnnotationRunPayload | null;
  currentTime: number;
  onInspectSegment: (segment: SegmentSpan) => void;
}

/**
 * Live TRS playback context card displaying the active content-driven step, bimanual actions, and estimated boundary range.
 */
function NowPlayingCardComponent({
  clipDurationSeconds,
  navigationLevel,
  activeRun,
  currentTime,
  onInspectSegment,
}: NowPlayingCardProps) {
  const stepCtx = useMemo(
    () =>
      computeStepContext(
        activeRun?.subtasks ?? [],
        activeRun?.actions ?? [],
        clipDurationSeconds,
        currentTime,
        navigationLevel
      ),
    [activeRun, clipDurationSeconds, currentTime, navigationLevel]
  );

  const activeActions = useMemo(() => {
    if (!activeRun) {
      return [];
    }
    return activeRun.actions
      .filter((act) => currentTime >= act.start_s && currentTime < act.end_s)
      .sort((a, b) => a.start_s - b.start_s || a.id.localeCompare(b.id));
  }, [activeRun, currentTime]);

  if (!activeRun) {
    return null;
  }

  const currentStep = stepCtx.current;
  const progressPct = Math.max(0, Math.min(100, stepCtx.progress * 100));
  const primaryActiveAction =
    activeActions.find((act) => act.verb !== 'hold') ?? activeActions[0] ?? null;
  const inspectTarget = primaryActiveAction ?? currentStep ?? stepCtx.replay;

  const counterLabel = currentStep
    ? `${navigationLevel.toUpperCase()} ${stepCtx.index + 1} / ${stepCtx.count}`
    : stepCtx.isRecordingEnded
      ? `${stepCtx.count} ${navigationLevel}s · recording ended`
      : `Between labeled ${navigationLevel}s · ${stepCtx.count} total`;

  const stepTitle = currentStep
    ? currentStep.label
    : stepCtx.isRecordingEnded
      ? 'End of clip'
      : `No ${navigationLevel} active at ${formatClockTime(currentTime)}`;

  const footerBoundaryText = currentStep
    ? `${formatClockTime(currentStep.start_s)}–${formatClockTime(currentStep.end_s)} · ${
        currentStep.start_boundary.clip_edge && currentStep.end_boundary.clip_edge
          ? 'clip boundaries'
          : 'estimated boundaries'
      }`
    : stepCtx.isRecordingEnded
      ? `Clip ended at ${formatClockTime(clipDurationSeconds)}`
      : `${formatClockTime(currentTime)} · natural non-manipulation gap`;

  return (
    <section className="now-playing" aria-label="Current step">
      <div className="now-heading">
        <span className="now-kicker">
          <span className="live-dot" /> CURRENT STEP
        </span>
        <span>{counterLabel}</span>
      </div>

      <h2 className="current-step-title">{stepTitle}</h2>

      <div className="current-actions">
        {activeActions.length === 0 ? (
          <p className="no-current-action">
            {stepCtx.isRecordingEnded
              ? 'Playback reached the end of the clip.'
              : 'No hand manipulation label spans this moment.'}
          </p>
        ) : (
          activeActions.map((act) => (
            <button
              key={act.id}
              type="button"
              className="current-action-btn"
              onClick={() => onInspectSegment(act)}
            >
              <span className="hand-badge">{formatHandBadge(act.hands)}</span>
              <span>{act.label}</span>
            </button>
          ))
        )}
      </div>

      <div className="step-progress">
        <span
          className="step-progress-fill"
          style={{ width: `${progressPct.toFixed(1)}%` }}
        />
      </div>

      <div className="now-footer">
        <span>{footerBoundaryText}</span>
        {inspectTarget && (
          <button
            type="button"
            className="text-button"
            onClick={() => onInspectSegment(inspectTarget)}
          >
            Inspect {primaryActiveAction ? 'current action' : 'current subtask'} ↗
          </button>
        )}
      </div>
    </section>
  );
}

export const NowPlayingCard = memo(NowPlayingCardComponent);
export default NowPlayingCard;
