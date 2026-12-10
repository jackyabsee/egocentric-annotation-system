import { memo, useMemo, useState } from 'react';
import { type BenchmarkSourceMode, useBenchmarkData } from '../hooks/useBenchmarkData';
import {
  IS_STATIC_DEMO,
  buildBenchmarkSuiteCsvUrl,
  downloadBenchmarkSuiteCsvClient,
} from '../services/api-client';
import type {
  ClipRecord,
  LabelMatchMode,
  PairwiseRunEvaluation,
  TactileMode,
} from '../types/annotation-schema';
import {
  extractContactSheetSpec,
  formatModelShortName,
  formatRunDisplayName,
  getParadigmBadgeSpec,
  resolveModelInfo,
  resolveRunCostSummary,
} from '../utils/model-telemetry';
import ParetoScatterChart from './ParetoScatterChart';

export interface BenchmarkDashboardProps {
  clip: ClipRecord;
  onInspectClipAndRun: (clipId: string, runId: string) => void;
}

type ParadigmFilter =
  | 'all'
  | 'vlm-single-pass'
  | 'vlm-zero-shot'
  | 'agent-multi-pass'
  | 'qwen-vl-sft'
  | 'manual';
type TactileFilter = 'all' | TactileMode;
type SheetAblationFilter =
  | 'all'
  | '2x3'
  | '2x4'
  | '2x6'
  | '5x3'
  | '1fps'
  | '2fps'
  | '3fps';

interface ParadigmAggregateCard {
  paradigm: string;
  label: string;
  toneClass: string;
  runCount: number;
  meanPsj: number;
  meanSemanticF1: number;
  meanActionF1At50: number;
  meanActionF1At75: number;
  meanBoundaryError: number;
  meanTactileGain: number;
  meanCostPerHour: number;
  paretoCount: number;
}

function formatOptionalF1(val: number | null | undefined): string {
  return val === null || val === undefined ? '—' : `${val.toFixed(1)}%`;
}

/**
 * Quantitative Benchmark Dashboard displaying Paradigm Scorecards, Contact-Sheet Grid/FPS Ablations,
 * Pareto Frontier, and Multi-Dimensional Leaderboard across VLM Agent models.
 */
function BenchmarkDashboardComponent({
  clip,
  onInspectClipAndRun,
}: BenchmarkDashboardProps) {
  const defaultRefId = useMemo(
    () =>
      clip.runs.find((r) => r.is_ground_truth)?.run_id ??
      clip.runs.find((r) => r.telemetry.paradigm === 'trs-import')?.run_id ??
      clip.runs[0]?.run_id ??
      '',
    [clip.runs]
  );

  const bench = useBenchmarkData(clip.id, defaultRefId);
  const [paradigmFilter, setParadigmFilter] = useState<ParadigmFilter>('all');
  const [tactileFilter, setTactileFilter] = useState<TactileFilter>('all');
  const [sheetFilter, setSheetFilter] = useState<SheetAblationFilter>('all');
  const [selectedSceneRunId, setSelectedSceneRunId] = useState<string>('');

  const report = bench.activeReport;
  const sceneReport = bench.sceneReport;

  const activeSceneRun = useMemo(() => {
    if (!sceneReport || sceneReport.run_summaries.length === 0) {
      return null;
    }
    return (
      sceneReport.run_summaries.find((r) => r.candidate_run_id === selectedSceneRunId) ??
      sceneReport.run_summaries[0]
    );
  }, [sceneReport, selectedSceneRunId]);

  const filteredEntries = useMemo<PairwiseRunEvaluation[]>(() => {
    if (!report) {
      return [];
    }
    return report.entries.filter((row) => {
      if (paradigmFilter !== 'all' && row.telemetry.paradigm !== paradigmFilter) {
        return false;
      }
      if (tactileFilter !== 'all' && row.telemetry.tactile_mode !== tactileFilter) {
        return false;
      }
      if (sheetFilter !== 'all') {
        const spec = extractContactSheetSpec(row.telemetry, row.candidate_run_name);
        const matchesGrid = spec.gridTag?.toLowerCase() === sheetFilter;
        const matchesFps = spec.fpsTag?.toLowerCase() === sheetFilter;
        if (!matchesGrid && !matchesFps) {
          return false;
        }
      }
      return true;
    });
  }, [report, paradigmFilter, tactileFilter, sheetFilter]);

  const paradigmScorecards = useMemo<ParadigmAggregateCard[]>(() => {
    if (!report || report.entries.length === 0) {
      return [];
    }
    const grouped = new Map<string, PairwiseRunEvaluation[]>();
    for (const entry of report.entries) {
      const key = entry.telemetry.paradigm;
      const bucket = grouped.get(key) ?? [];
      bucket.push(entry);
      grouped.set(key, bucket);
    }

    const cards: ParadigmAggregateCard[] = [];
    for (const [paradigmKey, items] of grouped.entries()) {
      const count = items.length;
      const tacItems = items.filter((r) => r.telemetry.tactile_mode !== 'none');
      const badgeSpec = getParadigmBadgeSpec(paradigmKey);
      cards.push({
        paradigm: paradigmKey,
        label: badgeSpec.cardTitle,
        toneClass: badgeSpec.toneClass,
        runCount: count,
        meanPsj:
          items.reduce(
            (acc, r) =>
              acc +
              (r.action_metrics.permissible_subsegment_jaccard ??
                r.action_metrics.semantic_f1 ??
                r.action_metrics.f1_at_50),
            0
          ) / count,
        meanSemanticF1:
          items.reduce(
            (acc, r) => acc + (r.action_metrics.semantic_f1 ?? r.action_metrics.f1_at_50),
            0
          ) / count,
        meanActionF1At50:
          items.reduce((acc, r) => acc + r.action_metrics.f1_at_50, 0) / count,
        meanActionF1At75:
          items.reduce((acc, r) => acc + r.action_metrics.f1_at_75, 0) / count,
        meanBoundaryError:
          items.reduce((acc, r) => acc + r.action_metrics.mean_boundary_error_s, 0) /
          count,
        meanTactileGain:
          tacItems.length > 0
            ? tacItems.reduce((acc, r) => acc + (r.tactile_gain_f1 ?? 0), 0) / tacItems.length
            : 0,
        meanCostPerHour:
          items.reduce(
            (acc, r) =>
              acc +
              resolveRunCostSummary(r.telemetry, r.clip_duration_s).costPerHourUsd,
            0
          ) / count,
        paretoCount: items.filter((r) => r.is_pareto_optimal).length,
      });
    }
    return cards.sort((a, b) => b.meanActionF1At50 - a.meanActionF1At50);
  }, [report]);

  return (
    <section className="benchmark-dashboard" aria-label="Quantitative benchmark dashboard">
      <div className="compare-controls">
        <label>
          Evaluation Scope
          <select
            value={bench.sourceMode}
            onChange={(e) => bench.setSourceMode(e.target.value as BenchmarkSourceMode)}
          >
            <option value="live">Live Active Clip ({clip.id})</option>
            <option value="saved" disabled={bench.savedSuites.length === 0}>
              Saved CLI Benchmark Suites ({bench.savedSuites.length})
            </option>
          </select>
        </label>

        {bench.sourceMode === 'live' ? (
          <>
            <label title={IS_STATIC_DEMO ? 'Static demo uses precomputed metrics against Ground Truth' : undefined}>
              Reference / Ground-Truth Run
              <select
                value={bench.referenceRunId}
                disabled={IS_STATIC_DEMO}
                onChange={(e) => bench.setReferenceRunId(e.target.value)}
              >
                {clip.runs.map((r) => (
                  <option
                    key={r.run_id}
                    value={r.run_id}
                    title={`${r.run_name} (${r.telemetry.model_name})`}
                  >
                    {r.is_ground_truth ? '★ ' : ''}
                    {formatRunDisplayName(r.run_name, r.telemetry.model_name)} (
                    {formatModelShortName(r.telemetry.model_name)})
                  </option>
                ))}
              </select>
            </label>

            <label>
              Semantic Match Criterion
              <select
                value={bench.matchMode}
                onChange={(e) => bench.setMatchMode(e.target.value as LabelMatchMode)}
              >
                <option value="llm_judge">
                  LLM-as-a-Judge Semantic F1 (Verb + Object + State)
                </option>
                <option value="verb_or_token">Verb Cluster + Object/Token Jaccard</option>
                <option value="strict_verb_hand">Strict Verb + Bimanual Hand Match</option>
                <option value="temporal_structure_only">
                  Class-Agnostic Temporal Structure
                </option>
              </select>
            </label>
          </>
        ) : (
          <label>
            Persisted CLI Suite
            <select
              value={bench.selectedSuiteId}
              onChange={(e) => bench.setSelectedSuiteId(e.target.value)}
            >
              {bench.savedSuites.map((suite) => (
                <option key={suite.suite_id} value={suite.suite_id}>
                  {suite.suite_name} ({suite.entries.length} runs · {suite.match_mode})
                </option>
              ))}
            </select>
          </label>
        )}

        <label>
          Paradigm Slice
          <select
            value={paradigmFilter}
            onChange={(e) => setParadigmFilter(e.target.value as ParadigmFilter)}
          >
            <option value="all">All Paradigms</option>
            <option value="vlm-single-pass">Single-Pass VLM (vlm-single-pass)</option>
            <option value="vlm-zero-shot">Zero-Shot VLM (vlm-zero-shot)</option>
            <option value="agent-multi-pass">Multi-Pass Agent (agent-multi-pass)</option>
            <option value="qwen-vl-sft">Qwen2.5-VL LoRA SFT</option>
            <option value="manual">Human Baseline</option>
          </select>
        </label>

        <label>
          Grid / FPS Ablation
          <select
            value={sheetFilter}
            onChange={(e) => setSheetFilter(e.target.value as SheetAblationFilter)}
          >
            <option value="all">All Grids &amp; FPS</option>
            <option value="2x3">Grid 2x3</option>
            <option value="2x4">Grid 2x4</option>
            <option value="2x6">Grid 2x6</option>
            <option value="5x3">Grid 5x3</option>
            <option value="1fps">Rate 1fps</option>
            <option value="2fps">Rate 2fps</option>
            <option value="3fps">Rate 3fps</option>
          </select>
        </label>

        <label>
          Tactile Conditioning
          <select
            value={tactileFilter}
            onChange={(e) => setTactileFilter(e.target.value as TactileFilter)}
          >
            <option value="all">All Modes (none / raw / filtered)</option>
            <option value="none">Vision-Only (none)</option>
            <option value="raw">Raw 2×11 ADC (raw)</option>
            <option value="filtered">Artifact-Filtered (filtered)</option>
          </select>
        </label>

        <div className="benchmark-header-actions">
          <button
            type="button"
            className="secondary"
            onClick={() => void bench.refreshBenchmarks()}
          >
            ↻ Refresh Metrics
          </button>
          {bench.sourceMode === 'saved' && report && (
            IS_STATIC_DEMO ? (
              <button
                type="button"
                className="secondary"
                onClick={() => downloadBenchmarkSuiteCsvClient(report)}
              >
                Export Suite CSV ↓
              </button>
            ) : (
              <a
                className="button-link secondary"
                href={buildBenchmarkSuiteCsvUrl(report.suite_id)}
              >
                Export Suite CSV ↓
              </a>
            )
          )}
        </div>
      </div>

      {bench.errorMessage && (
        <div className="media-status" role="alert">
          {bench.errorMessage}
        </div>
      )}

      {bench.isLoading && !report ? (
        <div className="status-banner">Computing temporal segmentation metrics…</div>
      ) : report ? (
        <>
          <div className="benchmark-summary-cards">
            {report.summary_notes.map((note, idx) => (
              <div key={`summary-${idx}`} className="summary-note-card">
                {note}
              </div>
            ))}
          </div>

          {paradigmScorecards.length > 0 && (
            <div className="paradigm-scorecard-grid" aria-label="Paradigm aggregate comparison">
              {paradigmScorecards.map((card) => (
                <div key={card.paradigm} className="panel paradigm-scorecard">
                  <span className="eyebrow">
                    {card.paradigm} · {card.runCount} run(s) · {card.paretoCount} Pareto ★
                  </span>
                  <h3>{card.label}</h3>
                  <div className="paradigm-metrics-row">
                    <div>
                      <small>Mean EgoHome PSJ</small>
                      <strong>{card.meanPsj.toFixed(1)}%</strong>
                    </div>
                    <div>
                      <small>Sem F1 · F1@0.75</small>
                      <strong>
                        {card.meanSemanticF1.toFixed(1)}% · {card.meanActionF1At75.toFixed(1)}%
                      </strong>
                    </div>
                    <div>
                      <small>Mean Bound Err</small>
                      <strong>{card.meanBoundaryError.toFixed(2)}s</strong>
                    </div>
                    <div>
                      <small>Tactile ΔF1 / Cost</small>
                      <strong>
                        {card.meanTactileGain !== 0
                          ? `${card.meanTactileGain >= 0 ? '+' : ''}${card.meanTactileGain.toFixed(1)} · `
                          : ''}
                        ${card.meanCostPerHour.toFixed(2)}/hr
                      </strong>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {filteredEntries.length > 0 && <ParetoScatterChart entries={filteredEntries} />}

          <div className="panel annotation-list">
            <div className="list-heading">
              <div>
                <h2>
                  {report.suite_name} ({filteredEntries.length} / {report.entries.length}{' '}
                  Evaluated Runs)
                </h2>
                <p>
                  Quantitative VLM Agent &amp; Ablation Leaderboard: EgoHome PSJ (Permissible
                  Subsegment Jaccard) × Semantic F1 (LLM Judge) × Segment/Temporal F1 (IoU@0.50,
                  IoU@0.75 &amp; &lt;2s / &gt;20s strata) × Frame MoF &amp; Boundary Error × Hand
                  Attribution × Cost ($/hr) &amp; Contact-Sheet Grid/FPS.
                </p>
              </div>
            </div>

            {filteredEntries.length === 0 ? (
              <div className="empty-ledger">
                No runs match the selected Paradigm / Grid / Tactile filters. Reset filters above
                to inspect all runs.
              </div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Clip</th>
                      <th>Candidate Run</th>
                      <th>Model &amp; Contact Sheet</th>
                      <th>Tactile</th>
                      <th title="Perceptron EgoHome Permissible Subsegment Jaccard (many-to-many temporal-semantic coverage)">
                        EgoHome PSJ
                      </th>
                      <th>Sem F1</th>
                      <th>Act F1@50</th>
                      <th>Act F1@75</th>
                      <th>Duration (&lt;2s / &gt;20s)</th>
                      <th>MoF &amp; Bound Err</th>
                      <th>Hand &amp; Density</th>
                      <th>Tactile Gain</th>
                      <th>$/hr</th>
                      <th>Composite</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredEntries.map((row) => {
                      const costSummary = resolveRunCostSummary(
                        row.telemetry,
                        row.clip_duration_s
                      );
                      const costHr = costSummary.costPerHourUsd;
                      const tacGain = row.tactile_gain_f1 ?? 0;
                      const semF1 =
                        row.action_metrics.semantic_f1 ?? row.action_metrics.f1_at_50;
                      const egoHomePsj =
                        row.action_metrics.permissible_subsegment_jaccard ?? semF1;
                      const subtaskPsj =
                        row.subtask_metrics.permissible_subsegment_jaccard ??
                        row.subtask_metrics.f1_at_50;
                      const densityPred =
                        row.action_metrics.pred_segments_per_min ?? 0;
                      const densityGt = row.action_metrics.gt_segments_per_min ?? 0;
                      const paradigmSpec = getParadigmBadgeSpec(row.telemetry.paradigm);
                      const modelInfo = resolveModelInfo(row.telemetry.model_name);
                      const sheetSpec = extractContactSheetSpec(
                        row.telemetry,
                        row.candidate_run_name
                      );

                      return (
                        <tr
                          key={`${row.clip_id}-${row.candidate_run_id}`}
                          className={row.is_pareto_optimal ? 'pareto-row' : ''}
                        >
                          <td>
                            <strong>{row.clip_id}</strong>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="row-select"
                              onClick={() =>
                                onInspectClipAndRun(row.clip_id, row.candidate_run_id)
                              }
                              title={`Open ${row.candidate_run_name} (${row.telemetry.model_name}) in Review Workbench`}
                            >
                              {row.is_pareto_optimal ? '★ ' : ''}
                              {formatRunDisplayName(
                                row.candidate_run_name,
                                row.telemetry.model_name
                              )}
                            </button>
                            <div className="run-sub-badges">
                              <span
                                className={`level-pill ${paradigmSpec.toneClass}`}
                                title={row.telemetry.paradigm}
                              >
                                {paradigmSpec.shortLabel}
                              </span>
                              <small className="muted">
                                {row.telemetry.image_input_count} imgs
                              </small>
                            </div>
                          </td>
                          <td>
                            <span
                              className="level-pill model-pill"
                              title={
                                modelInfo
                                  ? `${row.telemetry.model_name} (${modelInfo.tierLabel}) · ${
                                      costSummary.rateNote ?? ''
                                    }`
                                  : row.telemetry.model_name
                              }
                            >
                              {formatModelShortName(row.telemetry.model_name)}
                            </span>{' '}
                            {sheetSpec.usedContactSheet ? (
                              <>
                                <span className="sheet-ablation-pill">
                                  {sheetSpec.gridTag}
                                </span>
                                {sheetSpec.fpsTag && (
                                  <span className="sheet-ablation-pill fps">
                                    {sheetSpec.fpsTag}
                                  </span>
                                )}
                              </>
                            ) : (
                              <small className="muted">{sheetSpec.compactBadge}</small>
                            )}
                            <div>
                              <small className="muted">
                                {row.telemetry.resolution_tier}
                                {(row.telemetry.high_freq_frames_sampled ?? 0) > 0
                                  ? ` · +${row.telemetry.high_freq_frames_sampled} HF`
                                  : ''}
                              </small>
                            </div>
                          </td>
                          <td>
                            <span
                              className={`level-pill ${
                                row.telemetry.tactile_mode === 'filtered' ? 'action' : ''
                              }`}
                            >
                              {row.telemetry.tactile_mode}
                            </span>
                          </td>
                          <td title={`Subtask PSJ: ${subtaskPsj.toFixed(1)}%`}>
                            <strong>{egoHomePsj.toFixed(1)}%</strong>
                          </td>
                          <td>
                            <strong>{semF1.toFixed(1)}%</strong>
                          </td>
                          <td>{row.action_metrics.f1_at_50.toFixed(1)}%</td>
                          <td>
                            <strong>{row.action_metrics.f1_at_75.toFixed(1)}%</strong>
                          </td>
                          <td>
                            <small>
                              {formatOptionalF1(row.action_metrics.brief_action_f1)} /{' '}
                              {formatOptionalF1(row.action_metrics.sustained_action_f1)}
                            </small>
                          </td>
                          <td>
                            {row.action_metrics.mof_accuracy.toFixed(1)}% ·{' '}
                            <small className="muted">
                              {row.action_metrics.mean_boundary_error_s.toFixed(2)}s
                            </small>
                          </td>
                          <td>
                            {row.action_metrics.hand_accuracy.toFixed(1)}% ·{' '}
                            <small className="muted">
                              {densityPred.toFixed(1)}/{densityGt.toFixed(1)}/m
                            </small>
                          </td>
                          <td>
                            {row.telemetry.tactile_mode === 'none' ? (
                              <span className="muted">—</span>
                            ) : (
                              <span
                                className={`tactile-gain-pill ${
                                  tacGain > 0 ? 'positive' : tacGain < 0 ? 'negative' : ''
                                }`}
                              >
                                {tacGain >= 0 ? '+' : ''}
                                {tacGain.toFixed(1)} F1
                              </span>
                            )}
                          </td>
                          <td title={costSummary.rateNote ?? undefined}>
                            ${costHr.toFixed(3)}
                          </td>
                          <td>
                            <strong>{row.composite_score.toFixed(1)}</strong>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {sceneReport && sceneReport.run_summaries.length > 0 && (
            <div
              className="panel annotation-list scene-generalization-panel"
              aria-label="In-the-wild scene generalization validation"
            >
              <div className="list-heading">
                <div>
                  <h2>
                    In-the-Wild Scene Generalization Validation ({sceneReport.scenes_evaluated}{' '}
                    Unstructured Scenarios)
                  </h2>
                  <p>
                    Cross-scene robustness across diverse kitchen, tabletop prep, dining cleanup,
                    laundry basin, balcony drying, and wardrobe/appliance stations on{' '}
                    <strong>{sceneReport.clip_id}</strong>.
                  </p>
                </div>
                {activeSceneRun && (
                  <label className="scene-run-picker">
                    <span>Inspect Per-Scene Breakdown: </span>
                    <select
                      value={activeSceneRun.candidate_run_id}
                      onChange={(e) => setSelectedSceneRunId(e.target.value)}
                    >
                      {sceneReport.run_summaries.map((rs) => (
                        <option
                          key={rs.candidate_run_id}
                          value={rs.candidate_run_id}
                          title={`${rs.candidate_run_name} (${rs.model_name})`}
                        >
                          {formatRunDisplayName(rs.candidate_run_name, rs.model_name)} (Consistency{' '}
                          {rs.generalization_consistency_score.toFixed(1)})
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Candidate Run</th>
                      <th>Paradigm, Model &amp; Tactile</th>
                      <th>Mean Scene F1@50</th>
                      <th>Mean Sem F1</th>
                      <th>Cross-Scene Std (↓)</th>
                      <th>Consistency Score (↑)</th>
                      <th>$/hr</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sceneReport.run_summaries.map((rs) => {
                      const pSpec = getParadigmBadgeSpec(rs.paradigm);
                      return (
                        <tr
                          key={rs.candidate_run_id}
                          className={
                            activeSceneRun?.candidate_run_id === rs.candidate_run_id
                              ? 'pareto-row'
                              : ''
                          }
                        >
                          <td>
                            <button
                              type="button"
                              className="row-select"
                              onClick={() => setSelectedSceneRunId(rs.candidate_run_id)}
                              title={`${rs.candidate_run_name} (${rs.model_name})`}
                            >
                              {formatRunDisplayName(rs.candidate_run_name, rs.model_name)}
                            </button>
                          </td>
                          <td>
                            <span
                              className={`level-pill ${pSpec.toneClass}`}
                              title={rs.paradigm}
                            >
                              {pSpec.shortLabel}
                            </span>{' '}
                            <span className="level-pill model-pill" title={rs.model_name}>
                              {formatModelShortName(rs.model_name)}
                            </span>{' '}
                            <span
                              className={`level-pill ${
                                rs.tactile_mode === 'filtered' ? 'action' : ''
                              }`}
                            >
                              {rs.tactile_mode}
                            </span>
                          </td>
                          <td>
                            <strong>{rs.mean_scene_f1_at_50.toFixed(1)}%</strong>
                          </td>
                          <td>{rs.mean_scene_semantic_f1.toFixed(1)}%</td>
                          <td>{rs.cross_scene_std_f1.toFixed(2)}%</td>
                          <td>
                            <strong>{rs.generalization_consistency_score.toFixed(1)}</strong>
                          </td>
                          <td>${rs.cost_per_hour_usd.toFixed(3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {activeSceneRun && activeSceneRun.scene_slices.length > 0 && (
                <div className="scene-slice-breakdown">
                  <h3>
                    Per-Scene Breakdown:{' '}
                    <span title={activeSceneRun.candidate_run_name}>
                      {formatRunDisplayName(
                        activeSceneRun.candidate_run_name,
                        activeSceneRun.model_name
                      )}
                    </span>
                  </h3>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Scene</th>
                          <th>Unstructured Environment</th>
                          <th>Window</th>
                          <th>GT / Pred</th>
                          <th>Sem F1</th>
                          <th>F1@50</th>
                          <th>F1@75</th>
                          <th>Bound Err</th>
                          <th>Hand (%)</th>
                          <th>Tactile ΔF1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeSceneRun.scene_slices.map((sl) => (
                          <tr key={sl.scene_id}>
                            <td>
                              <strong>{sl.scene_id}</strong>
                            </td>
                            <td>
                              {sl.environment_category}
                              <div>
                                <small className="muted">{sl.scene_name}</small>
                              </div>
                            </td>
                            <td>
                              {sl.start_s.toFixed(1)}s–{sl.end_s.toFixed(1)}s
                            </td>
                            <td>
                              {sl.gt_action_count} / {sl.pred_action_count}
                            </td>
                            <td>{sl.semantic_f1.toFixed(1)}%</td>
                            <td>
                              <strong>{sl.f1_at_50.toFixed(1)}%</strong>
                            </td>
                            <td>{sl.f1_at_75.toFixed(1)}%</td>
                            <td>{sl.mean_boundary_error_s.toFixed(2)}s</td>
                            <td>{sl.hand_accuracy.toFixed(1)}%</td>
                            <td>
                              {activeSceneRun.tactile_mode === 'none' ? (
                                <span className="muted">—</span>
                              ) : (
                                <span
                                  className={`tactile-gain-pill ${
                                    sl.tactile_gain_f1 > 0
                                      ? 'positive'
                                      : sl.tactile_gain_f1 < 0
                                        ? 'negative'
                                        : ''
                                  }`}
                                >
                                  {sl.tactile_gain_f1 >= 0 ? '+' : ''}
                                  {sl.tactile_gain_f1.toFixed(1)}
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      ) : null}
    </section>
  );
}

export const BenchmarkDashboard = memo(BenchmarkDashboardComponent);
export default BenchmarkDashboard;
