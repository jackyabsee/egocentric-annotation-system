import { memo, useMemo, useState } from 'react';
import type {
  AnnotationRunPayload,
  ClipRecord,
  SegmentSpan,
} from '../types/annotation-schema';
import {
  extractContactSheetSpec,
  formatModelShortName,
  formatRunDisplayName,
  getParadigmBadgeSpec,
  resolveModelInfo,
  resolveRunCostSummary,
} from '../utils/model-telemetry';
import {
  extractShortSegmentTag,
  formatClockTime,
  packIntervalLanes,
} from '../utils/time-lanes';

export interface RunComparisonPanelProps {
  clip: ClipRecord;
  currentTime: number;
  onSeekToTime: (seconds: number) => void;
  onActivateRunAndSegment: (runId: string, segment: SegmentSpan) => void;
}

/**
 * Side-by-side multi-run temporal alignment and cost-telemetry comparison view (lazy-loaded).
 */
function RunComparisonPanelComponent({
  clip,
  currentTime,
  onSeekToTime,
  onActivateRunAndSegment,
}: RunComparisonPanelProps) {
  const defaultRefId = useMemo(
    () =>
      clip.runs.find((r) => r.is_ground_truth)?.run_id ??
      clip.runs[0]?.run_id ??
      '',
    [clip.runs]
  );
  const defaultCandId = useMemo(
    () =>
      clip.runs.find((r) => r.run_id !== defaultRefId)?.run_id ??
      defaultRefId,
    [clip.runs, defaultRefId]
  );

  const [referenceRunId, setReferenceRunId] = useState<string>(defaultRefId);
  const [candidateRunId, setCandidateRunId] = useState<string>(defaultCandId);

  const referenceRun = useMemo(
    () => clip.runs.find((r) => r.run_id === referenceRunId) ?? clip.runs[0] ?? null,
    [clip.runs, referenceRunId]
  );
  const candidateRun = useMemo(
    () =>
      clip.runs.find((r) => r.run_id === candidateRunId) ??
      clip.runs[Math.min(1, clip.runs.length - 1)] ??
      null,
    [clip.runs, candidateRunId]
  );

  const playheadPct =
    clip.duration_s > 0
      ? Math.max(0, Math.min(100, (currentTime / clip.duration_s) * 100))
      : 0;

  const renderRunMiniTracks = (run: AnnotationRunPayload | null, tagPrefix: string) => {
    if (!run) {
      return null;
    }
    const actionLanes = packIntervalLanes(run.actions);
    const paradigmSpec = getParadigmBadgeSpec(run.telemetry.paradigm);
    const modelInfo = resolveModelInfo(run.telemetry.model_name);
    const sheetSpec = extractContactSheetSpec(run.telemetry, run.run_name);
    const costSummary = resolveRunCostSummary(run.telemetry, clip.duration_s);

    return (
      <div className="compare-run-card">
        <div className="compare-card-header">
          <div>
            <span className="eyebrow">{tagPrefix}</span>
            <h3 title={run.run_name}>
              {run.is_ground_truth ? '★ ' : ''}
              {formatRunDisplayName(run.run_name, run.telemetry.model_name)}
            </h3>
          </div>
          <div className="compare-badges">
            <span className={`tag ${paradigmSpec.toneClass}`}>
              {paradigmSpec.shortLabel}
            </span>
            <span
              className="tag"
              title={`${run.telemetry.model_name}${
                modelInfo ? ` (${modelInfo.tierLabel})` : ''
              }${costSummary.rateNote ? ` · ${costSummary.rateNote}` : ''}`}
            >
              {formatModelShortName(run.telemetry.model_name)}
            </span>
            <span className="tag obj-tag">{sheetSpec.compactBadge}</span>
            <span className="tag">tactile:{run.telemetry.tactile_mode}</span>
            <span className="tag">${costSummary.costPerHourUsd.toFixed(3)}/hr</span>
          </div>
        </div>

        <div className="timeline-lanes compact">
          <div className="timeline-row">
            <span className="lane-label">Subtasks ({run.subtasks.length})</span>
            <div className="lane">
              {run.subtasks.map((sub) => {
                const left = (sub.start_s / clip.duration_s) * 100;
                const width = Math.max(
                  0.35,
                  ((sub.end_s - sub.start_s) / clip.duration_s) * 100
                );
                const active = currentTime >= sub.start_s && currentTime < sub.end_s;
                return (
                  <button
                    key={`${run.run_id}-${sub.id}`}
                    type="button"
                    className={`span-bar subtask${active ? ' playing' : ''}`}
                    style={{ left: `${left}%`, width: `${width}%` }}
                    title={`${formatClockTime(sub.start_s)}–${formatClockTime(
                      sub.end_s
                    )} · ${sub.label}`}
                    onClick={() => {
                      onSeekToTime(sub.start_s);
                      onActivateRunAndSegment(run.run_id, sub);
                    }}
                  >
                    {extractShortSegmentTag(sub.id)}
                  </button>
                );
              })}
              <span className="playhead" style={{ left: `${playheadPct}%` }} />
            </div>
          </div>

          {actionLanes.slice(0, 2).map((laneItems, laneIdx) => (
            <div key={`${run.run_id}-act-${laneIdx}`} className="timeline-row">
              <span className="lane-label">
                {laneIdx === 0 ? `Actions (${run.actions.length})` : 'Overlap'}
              </span>
              <div className="lane">
                {laneItems.map((act) => {
                  const left = (act.start_s / clip.duration_s) * 100;
                  const width = Math.max(
                    0.35,
                    ((act.end_s - act.start_s) / clip.duration_s) * 100
                  );
                  const active = currentTime >= act.start_s && currentTime < act.end_s;
                  return (
                    <button
                      key={`${run.run_id}-${act.id}`}
                      type="button"
                      className={`span-bar action${active ? ' playing' : ''}`}
                      style={{ left: `${left}%`, width: `${width}%` }}
                      title={`${formatClockTime(act.start_s)}–${formatClockTime(
                        act.end_s
                      )} · ${act.label} (${act.hands})`}
                      onClick={() => {
                        onSeekToTime(act.start_s);
                        onActivateRunAndSegment(run.run_id, act);
                      }}
                    >
                      {extractShortSegmentTag(act.id)}
                    </button>
                  );
                })}
                <span className="playhead" style={{ left: `${playheadPct}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  };

  return (
    <section className="comparison-panel" aria-label="Multi-run side-by-side comparison">
      <div className="compare-controls">
        <label>
          Reference Run (Run A)
          <select
            value={referenceRun?.run_id ?? ''}
            onChange={(e) => setReferenceRunId(e.target.value)}
          >
            {clip.runs.map((r) => {
              const sh = extractContactSheetSpec(r.telemetry, r.run_name);
              const displayName = formatRunDisplayName(r.run_name, r.telemetry.model_name);
              return (
                <option
                  key={r.run_id}
                  value={r.run_id}
                  title={`${r.run_name} (${r.telemetry.model_name})`}
                >
                  {r.is_ground_truth ? '★ ' : ''}
                  {displayName}
                  {sh.usedContactSheet ? ` · ${sh.compactBadge}` : ''}
                </option>
              );
            })}
          </select>
        </label>

        <label>
          Candidate Run (Run B)
          <select
            value={candidateRun?.run_id ?? ''}
            onChange={(e) => setCandidateRunId(e.target.value)}
          >
            {clip.runs.map((r) => {
              const sh = extractContactSheetSpec(r.telemetry, r.run_name);
              const displayName = formatRunDisplayName(r.run_name, r.telemetry.model_name);
              return (
                <option
                  key={r.run_id}
                  value={r.run_id}
                  title={`${r.run_name} (${r.telemetry.model_name})`}
                >
                  {r.is_ground_truth ? '★ ' : ''}
                  {displayName}
                  {sh.usedContactSheet ? ` · ${sh.compactBadge}` : ''}
                </option>
              );
            })}
          </select>
        </label>

        <div className="compare-clock">
          Synchronized Playhead: <strong>{formatClockTime(currentTime)}</strong>
          <input
            type="range"
            min={0}
            max={clip.duration_s}
            step={0.05}
            value={Math.min(clip.duration_s, currentTime)}
            onChange={(e) => onSeekToTime(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="compare-tracks-stack">
        {renderRunMiniTracks(referenceRun, 'RUN A · REFERENCE')}
        {renderRunMiniTracks(candidateRun, 'RUN B · CANDIDATE')}
      </div>

      <div className="annotation-list">
        <div className="list-heading">
          <div>
            <h2>All Stored Runs on {clip.id} — Multi-Model Labeling, Grid/FPS &amp; Cost Matrix</h2>
            <p>
              Side-by-side execution metrics across single-pass VLM agents, Contact-Sheet grid &amp;
              FPS ablations (2x3, 2x4, 2x6 · 1fps, 2fps, 3fps), LoRA SFT, and 9-stage visuo-tactile
              multi-pass runs.
            </p>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run Name</th>
                <th>Paradigm / Model</th>
                <th>Contact Sheet &amp; Tactile</th>
                <th>Subtasks / Actions</th>
                <th>Images</th>
                <th>Prompt + Out Tokens</th>
                <th>Cost ($ / $/hr)</th>
              </tr>
            </thead>
            <tbody>
              {clip.runs.map((run) => {
                const paradigmSpec = getParadigmBadgeSpec(run.telemetry.paradigm);
                const modelInfo = resolveModelInfo(run.telemetry.model_name);
                const sheetSpec = extractContactSheetSpec(run.telemetry, run.run_name);
                const costSummary = resolveRunCostSummary(run.telemetry, clip.duration_s);
                return (
                  <tr key={run.run_id}>
                    <td>
                      <strong title={run.run_name}>
                        {run.is_ground_truth ? '★ ' : ''}
                        {formatRunDisplayName(run.run_name, run.telemetry.model_name)}
                      </strong>
                    </td>
                    <td>
                      <span
                        className={`level-pill ${paradigmSpec.toneClass}`}
                        title={run.telemetry.paradigm}
                      >
                        {paradigmSpec.shortLabel}
                      </span>{' '}
                      <span
                        className="level-pill model-pill"
                        title={`${run.telemetry.model_name}${
                          modelInfo ? ` · ${modelInfo.tierLabel}` : ''
                        }`}
                      >
                        {formatModelShortName(run.telemetry.model_name)}
                      </span>
                    </td>
                    <td>
                      {run.telemetry.resolution_tier} ·{' '}
                      {sheetSpec.usedContactSheet ? (
                        <>
                          Sheet (<code>{sheetSpec.gridTag}</code>
                          {sheetSpec.fpsTag ? ` @ ${sheetSpec.fpsTag}` : ''})
                        </>
                      ) : (
                        sheetSpec.detailLabel
                      )}{' '}
                      · tactile:{run.telemetry.tactile_mode}
                      {(run.telemetry.high_freq_frames_sampled ?? 0) > 0
                        ? ` · ${run.telemetry.high_freq_frames_sampled} HF`
                        : ''}
                    </td>
                    <td>
                      {run.subtasks.length} / {run.actions.length}
                    </td>
                    <td>{run.telemetry.image_input_count}</td>
                    <td>
                      {run.telemetry.prompt_tokens.toLocaleString()} +{' '}
                      {run.telemetry.completion_tokens.toLocaleString()}
                    </td>
                    <td title={costSummary.rateNote ?? undefined}>
                      ${costSummary.estimatedCostUsd.toFixed(4)} ($
                      {costSummary.costPerHourUsd.toFixed(3)}/hr)
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

export const RunComparisonPanel = memo(RunComparisonPanelComponent);
export default RunComparisonPanel;
