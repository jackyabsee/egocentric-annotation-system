import { memo, useState } from 'react';
import {
  IS_STATIC_DEMO,
  buildExportCsvUrl,
  buildExportJsonUrl,
  downloadRunCsvClient,
  downloadRunJsonClient,
} from '../services/api-client';
import type {
  AnnotationRunPayload,
  ClipRecord,
  WorkbenchTab,
} from '../types/annotation-schema';
import {
  extractContactSheetSpec,
  formatModelShortName,
  formatRunDisplayName,
  getParadigmBadgeSpec,
  resolveModelInfo,
  resolveRunCostSummary,
} from '../utils/model-telemetry';
import { formatClockTime } from '../utils/time-lanes';

export interface TopToolbarProps {
  clip: ClipRecord;
  activeRun: AnnotationRunPayload | null;
  activeTab: WorkbenchTab;
  onSelectRun: (runId: string) => void;
  onSelectTab: (tab: WorkbenchTab) => void;
  onPromoteGroundTruth: () => Promise<void>;
}

/**
 * Top workbench header controlling active run selection, Ground-Truth promotion, view tabs, and TRS exports.
 */
function TopToolbarComponent({
  clip,
  activeRun,
  activeTab,
  onSelectRun,
  onSelectTab,
  onPromoteGroundTruth,
}: TopToolbarProps) {
  const [isPromoting, setIsPromoting] = useState<boolean>(false);

  const handlePromoteClick = async () => {
    setIsPromoting(true);
    try {
      await onPromoteGroundTruth();
    } finally {
      setIsPromoting(false);
    }
  };

  const acceptedCount = activeRun
    ? [...activeRun.subtasks, ...activeRun.actions].filter(
        (seg) => seg.review_status === 'accepted'
      ).length
    : 0;
  const totalSpans = activeRun
    ? activeRun.subtasks.length + activeRun.actions.length
    : 0;

  const activeParadigm = activeRun
    ? getParadigmBadgeSpec(activeRun.telemetry.paradigm)
    : null;
  const activeModelInfo = activeRun
    ? resolveModelInfo(activeRun.telemetry.model_name)
    : null;
  const activeSheetSpec = activeRun
    ? extractContactSheetSpec(activeRun.telemetry, activeRun.run_name)
    : null;
  const activeCostSummary = activeRun
    ? resolveRunCostSummary(activeRun.telemetry, clip.duration_s)
    : null;

  return (
    <div className="top-section">
      <header className="topbar">
        <div className="topbar-left">
          <span className="topbar-kicker">
            DSC4116 CAPSTONE · SEMANTIC &amp; VISUO-TACTILE ACTION ANNOTATION
            {IS_STATIC_DEMO ? (
              <>
                {' '}
                · <strong>ONLINE SHOWCASE (6 CLIPS · 7 BENCHMARK SUITES)</strong>
              </>
            ) : null}
          </span>
          <div className="tab-group" role="tablist" aria-label="Workbench views">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'review'}
              className={`tab-btn${activeTab === 'review' ? ' active' : ''}`}
              onClick={() => onSelectTab('review')}
            >
              Review Workbench
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'compare'}
              className={`tab-btn${activeTab === 'compare' ? ' active' : ''}`}
              onClick={() => onSelectTab('compare')}
            >
              Multi-Run Comparison ({clip.runs.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'sheets'}
              className={`tab-btn${activeTab === 'sheets' ? ' active' : ''}`}
              onClick={() => onSelectTab('sheets')}
            >
              Contact Sheets &amp; Objects ({clip.contact_sheets.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'tactile'}
              className={`tab-btn${activeTab === 'tactile' ? ' active' : ''}`}
              onClick={() => onSelectTab('tactile')}
            >
              Visuo-Tactile Glove (2×11)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'benchmarks'}
              className={`tab-btn${activeTab === 'benchmarks' ? ' active' : ''}`}
              onClick={() => onSelectTab('benchmarks')}
            >
              Benchmark Results
            </button>
          </div>
        </div>

        {activeRun && (
          <div className="topbar-actions">
            <label className="run-picker-label">
              <span>Run Version</span>
              <select
                value={activeRun.run_id}
                onChange={(e) => onSelectRun(e.target.value)}
                aria-label="Select annotation run version"
              >
                {clip.runs.map((runItem) => {
                  const sh = extractContactSheetSpec(
                    runItem.telemetry,
                    runItem.run_name
                  );
                  const displayName = formatRunDisplayName(
                    runItem.run_name,
                    runItem.telemetry.model_name
                  );
                  const shortModel = formatModelShortName(runItem.telemetry.model_name);
                  const needsModelNote =
                    runItem.run_name.startsWith('ours-') ||
                    runItem.run_name.startsWith('baseline-');
                  const detailParts = [
                    needsModelNote ? shortModel : null,
                    sh.usedContactSheet ? sh.compactBadge : sh.fpsTag ? `Raw ${sh.fpsTag}` : null,
                  ].filter(Boolean);
                  return (
                    <option
                      key={runItem.run_id}
                      value={runItem.run_id}
                      title={`${runItem.run_name} (${runItem.telemetry.model_name})`}
                    >
                      {runItem.is_ground_truth ? '★ ' : ''}
                      {displayName}
                      {detailParts.length > 0 ? ` · ${detailParts.join(' · ')}` : ''}
                    </option>
                  );
                })}
              </select>
            </label>

            <button
              type="button"
              className={`secondary${activeRun.is_ground_truth ? ' gt-active' : ''}`}
              disabled={activeRun.is_ground_truth || isPromoting}
              onClick={() => void handlePromoteClick()}
              title="Designate this run as the human-verified Ground Truth reference for benchmarking"
            >
              {activeRun.is_ground_truth ? '★ Ground Truth' : 'Set Ground Truth ★'}
            </button>

            {IS_STATIC_DEMO ? (
              <>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => downloadRunJsonClient(clip, activeRun)}
                >
                  Export JSON ↓
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => downloadRunCsvClient(clip, activeRun)}
                >
                  Export CSV ↓
                </button>
              </>
            ) : (
              <>
                <a
                  className="button-link secondary"
                  href={buildExportJsonUrl(clip.id, activeRun.run_id)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Export JSON ↓
                </a>
                <a
                  className="button-link secondary"
                  href={buildExportCsvUrl(clip.id, activeRun.run_id)}
                >
                  Export CSV ↓
                </a>
              </>
            )}
          </div>
        )}
      </header>

      <section className="intro">
        <div>
          <div className="eyebrow">
            {clip.id} · {formatClockTime(clip.duration_s)} · {clip.width} × {clip.height} ·{' '}
            {clip.fps_fraction} fps · {clip.decoded_frame_count.toLocaleString()} frames ·{' '}
            {clip.audio_stream_count > 0 ? 'audio present' : 'silent stream'}
          </div>
          <h1>{activeRun?.title || clip.title}</h1>
          <p>{activeRun?.observed_activity || 'No observed activity summary recorded.'}</p>
        </div>

        <div className="counts">
          <strong>{totalSpans}</strong>
          <span>annotated spans</span>
          <small>
            {acceptedCount} accepted · {activeRun?.subtasks.length ?? 0} subtasks ·{' '}
            {activeRun?.actions.length ?? 0} actions
          </small>
        </div>
      </section>

      {activeRun && activeParadigm && activeSheetSpec && activeCostSummary && (
        <div className="telemetry-strip" aria-label="Active run telemetry">
          <span className={`telemetry-chip ${activeParadigm.toneClass}`}>
            <strong>Paradigm:</strong> {activeParadigm.shortLabel} (
            <code>{activeRun.telemetry.paradigm}</code>)
          </span>
          <span
            className="telemetry-chip"
            title={
              activeModelInfo
                ? `${activeRun.telemetry.model_name} · ${activeModelInfo.tierLabel} · ${
                    activeCostSummary.rateNote ?? ''
                  }`
                : activeRun.telemetry.model_name
            }
          >
            <strong>Model:</strong>{' '}
            {formatModelShortName(activeRun.telemetry.model_name)}
          </span>
          <span className="telemetry-chip">
            <strong>Resolution:</strong> {activeRun.telemetry.resolution_tier}
          </span>
          <span className="telemetry-chip">
            <strong>Contact Sheet:</strong>{' '}
            {activeSheetSpec.usedContactSheet ? (
              <>
                <code>{activeSheetSpec.gridTag}</code>
                {activeSheetSpec.fpsTag ? (
                  <>
                    {' '}
                    · <code>{activeSheetSpec.fpsTag}</code>
                  </>
                ) : null}
              </>
            ) : (
              activeSheetSpec.detailLabel
            )}
          </span>
          <span className="telemetry-chip">
            <strong>Tactile:</strong> {activeRun.telemetry.tactile_mode}
          </span>
          {(activeRun.telemetry.workflow_stages?.length ?? 0) > 0 && (
            <span className="telemetry-chip">
              <strong>Workflow:</strong> {activeRun.telemetry.workflow_stages?.length}-Stage
              {activeRun.telemetry.hash_verified ? ' (SHA-256 ✓)' : ''}
            </span>
          )}
          {(activeRun.telemetry.high_freq_frames_sampled ?? 0) > 0 && (
            <span className="telemetry-chip">
              <strong>Local Review:</strong> {activeRun.telemetry.local_review_windows_count ?? 0}{' '}
              win · {activeRun.telemetry.high_freq_frames_sampled} HF frames (
              {activeRun.telemetry.refined_boundaries_count ?? 0} refined)
            </span>
          )}
          <span className="telemetry-chip">
            <strong>Images Sent:</strong> {activeRun.telemetry.image_input_count}
          </span>
          <span className="telemetry-chip">
            <strong>Tokens:</strong>{' '}
            {(
              activeRun.telemetry.prompt_tokens + activeRun.telemetry.completion_tokens
            ).toLocaleString()}
          </span>
          <span
            className="telemetry-chip accent"
            title={activeCostSummary.rateNote ?? undefined}
          >
            <strong>Cost:</strong> ${activeCostSummary.costPerHourUsd.toFixed(3)}/hr ($
            {activeCostSummary.estimatedCostUsd.toFixed(4)} clip)
          </span>
        </div>
      )}
    </div>
  );
}

export const TopToolbar = memo(TopToolbarComponent);
export default TopToolbar;
