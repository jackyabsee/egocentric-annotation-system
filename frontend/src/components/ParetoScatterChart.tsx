import { memo, useMemo, useState } from 'react';
import type { PairwiseRunEvaluation } from '../types/annotation-schema';
import {
  formatModelShortName,
  formatRunDisplayName,
} from '../utils/model-telemetry';

export type ScatterXAxisMode = 'auto' | 'cost' | 'images';
export type ScatterYAxisMetric =
  | 'composite'
  | 'psj'
  | 'semantic_f1'
  | 'f1_50'
  | 'f1_75'
  | 'mof'
  | 'edit';

export interface ParetoScatterChartProps {
  entries: PairwiseRunEvaluation[];
}

const CHART_WIDTH = 740;
const CHART_HEIGHT = 280;
const PAD_LEFT = 56;
const PAD_RIGHT = 28;
const PAD_TOP = 24;
const PAD_BOTTOM = 42;

const PARADIGM_COLORS: Record<string, string> = {
  'agent-multi-pass': '#4ea1ff',
  'vlm-single-pass': '#38bdf8',
  'vlm-zero-shot': '#5cc9a0',
  'qwen-vl-sft': '#b794f4',
  manual: '#d9a441',
  'trs-import': '#d9a441',
};

/**
 * Interactive SVG scatter plot visualizing Cost/Images vs. Segmentation Quality and Pareto Frontier.
 */
function ParetoScatterChartComponent({ entries }: ParetoScatterChartProps) {
  const [xAxisMode, setXAxisMode] = useState<ScatterXAxisMode>('auto');
  const [yMetric, setYMetric] = useState<ScatterYAxisMetric>('composite');
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const hasNonZeroUsd = useMemo(
    () => entries.some((e) => e.telemetry.cost_per_minute_usd > 0),
    [entries]
  );

  const effectiveXAxis =
    xAxisMode === 'auto' ? (hasNonZeroUsd ? 'cost' : 'images') : xAxisMode;

  const points = useMemo(() => {
    return entries.map((entry) => {
      const hourlyCost =
        entry.telemetry.cost_per_hour_usd ?? entry.telemetry.cost_per_minute_usd * 60;
      const xRaw =
        effectiveXAxis === 'cost' ? hourlyCost : entry.telemetry.image_input_count;

      let yRaw = entry.composite_score;
      if (yMetric === 'psj') {
        yRaw =
          entry.action_metrics.permissible_subsegment_jaccard ??
          entry.action_metrics.semantic_f1 ??
          entry.action_metrics.f1_at_50;
      } else if (yMetric === 'semantic_f1') {
        yRaw = entry.action_metrics.semantic_f1 ?? entry.action_metrics.f1_at_50;
      } else if (yMetric === 'f1_50') {
        yRaw = entry.action_metrics.f1_at_50;
      } else if (yMetric === 'f1_75') {
        yRaw = entry.action_metrics.f1_at_75;
      } else if (yMetric === 'mof') {
        yRaw = entry.action_metrics.mof_accuracy;
      } else if (yMetric === 'edit') {
        yRaw = entry.action_metrics.edit_score;
      }

      return { entry, xRaw, yRaw, hourlyCost };
    });
  }, [entries, effectiveXAxis, yMetric]);

  const maxX = useMemo(() => {
    const rawMax = Math.max(...points.map((p) => p.xRaw), 0);
    return rawMax > 0 ? rawMax * 1.12 : 1;
  }, [points]);

  const plotW = CHART_WIDTH - PAD_LEFT - PAD_RIGHT;
  const plotH = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;

  const toSvgX = (val: number) => PAD_LEFT + (val / maxX) * plotW;
  const toSvgY = (val: number) =>
    PAD_TOP + plotH - (Math.max(0, Math.min(100, val)) / 100) * plotH;

  const frontierLinePoints = useMemo(() => {
    const sorted = [...points].sort(
      (a, b) => a.xRaw - b.xRaw || b.yRaw - a.yRaw
    );
    const frontier: typeof points = [];
    let bestY = -1;
    for (const pt of sorted) {
      if (pt.yRaw > bestY + 1e-6) {
        frontier.push(pt);
        bestY = pt.yRaw;
      }
    }
    return frontier.map((pt) => `${toSvgX(pt.xRaw)},${toSvgY(pt.yRaw)}`).join(' ');
  }, [points, maxX]);

  const hoveredPoint = points.find(
    (p) => `${p.entry.clip_id}-${p.entry.candidate_run_id}` === hoveredId
  );

  return (
    <div className="media-panel pareto-chart-card">
      <div className="media-toolbar">
        <span>EFFICIENCY VS. ACCURACY PARETO FRONTIER</span>
        <div className="chart-axis-selectors">
          <label>
            X-Axis{' '}
            <select
              value={xAxisMode}
              onChange={(e) => setXAxisMode(e.target.value as ScatterXAxisMode)}
            >
              <option value="auto">
                Auto ({hasNonZeroUsd ? '$/hr' : 'Images Sent'})
              </option>
              <option value="cost">Annotation Cost ($/hr)</option>
              <option value="images">Visual Inputs (Images)</option>
            </select>
          </label>
          <label>
            Y-Axis{' '}
            <select
              value={yMetric}
              onChange={(e) => setYMetric(e.target.value as ScatterYAxisMetric)}
            >
              <option value="composite">Composite Score</option>
              <option value="psj">EgoHome PSJ (%)</option>
              <option value="semantic_f1">Semantic F1 (LLM Judge %)</option>
              <option value="f1_50">Temporal F1@0.50 (%)</option>
              <option value="f1_75">Temporal F1@0.75 (%)</option>
              <option value="mof">Frame-wise MoF (%)</option>
              <option value="edit">Action Edit Score</option>
            </select>
          </label>
        </div>
      </div>

      <div className="pareto-svg-wrap">
        <svg
          viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
          role="img"
          aria-label="Cost versus segmentation quality Pareto scatter chart"
        >
          {[0, 25, 50, 75, 100].map((tickVal) => {
            const yPos = toSvgY(tickVal);
            return (
              <g key={`y-tick-${tickVal}`}>
                <line
                  x1={PAD_LEFT}
                  y1={yPos}
                  x2={CHART_WIDTH - PAD_RIGHT}
                  y2={yPos}
                  stroke="#242a33"
                  strokeDasharray="3 3"
                />
                <text
                  x={PAD_LEFT - 8}
                  y={yPos + 4}
                  textAnchor="end"
                  fill="#9aa0a6"
                  fontSize={10}
                >
                  {tickVal}
                </text>
              </g>
            );
          })}

          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const xVal = maxX * frac;
            const xPos = toSvgX(xVal);
            const label =
              effectiveXAxis === 'cost'
                ? `$${xVal.toFixed(2)}`
                : String(Math.round(xVal));
            return (
              <g key={`x-tick-${frac}`}>
                <line
                  x1={xPos}
                  y1={PAD_TOP}
                  x2={xPos}
                  y2={CHART_HEIGHT - PAD_BOTTOM}
                  stroke="#1f242d"
                />
                <text
                  x={xPos}
                  y={CHART_HEIGHT - PAD_BOTTOM + 16}
                  textAnchor="middle"
                  fill="#9aa0a6"
                  fontSize={10}
                >
                  {label}
                </text>
              </g>
            );
          })}

          <text
            x={PAD_LEFT + plotW / 2}
            y={CHART_HEIGHT - 6}
            textAnchor="middle"
            fill="#9aa0a6"
            fontSize={11}
          >
            {effectiveXAxis === 'cost'
              ? 'Annotation Cost ($ / Hour of Video) — lower is cheaper →'
              : 'Visual Inputs Sent (Frames / Contact Sheets) — lower uses fewer visual tokens →'}
          </text>

          {frontierLinePoints && (
            <polyline
              fill="none"
              stroke="#5cc9a0"
              strokeWidth={2}
              strokeDasharray="5 4"
              points={frontierLinePoints}
            />
          )}

          {points.map(({ entry, xRaw, yRaw }) => {
            const key = `${entry.clip_id}-${entry.candidate_run_id}`;
            const cx = toSvgX(xRaw);
            const cy = toSvgY(yRaw);
            const fill = PARADIGM_COLORS[entry.telemetry.paradigm] ?? '#4ea1ff';

            return (
              <g
                key={key}
                onMouseEnter={() => setHoveredId(key)}
                onMouseLeave={() => setHoveredId(null)}
                style={{ cursor: 'pointer' }}
              >
                {entry.is_pareto_optimal && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={9}
                    fill="none"
                    stroke="#d9a441"
                    strokeWidth={2}
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={5.5}
                  fill={fill}
                  stroke="#0b0d10"
                  strokeWidth={1.5}
                />
                <text
                  x={cx + 8}
                  y={cy - 6}
                  fill="#cfe0f7"
                  fontSize={9.5}
                >
                  {formatRunDisplayName(
                    entry.candidate_run_name,
                    entry.telemetry.model_name
                  )}
                </text>
              </g>
            );
          })}
        </svg>

        {hoveredPoint && (
          <div className="pareto-tooltip">
            <strong title={hoveredPoint.entry.candidate_run_name}>
              {hoveredPoint.entry.clip_id} ·{' '}
              {formatRunDisplayName(
                hoveredPoint.entry.candidate_run_name,
                hoveredPoint.entry.telemetry.model_name
              )}
            </strong>{' '}
            ({formatModelShortName(hoveredPoint.entry.telemetry.model_name)} ·{' '}
            {hoveredPoint.entry.telemetry.paradigm}) · Score:{' '}
            <strong>{hoveredPoint.yRaw.toFixed(1)}</strong> · Images:{' '}
            {hoveredPoint.entry.telemetry.image_input_count} · Cost: $
            {hoveredPoint.hourlyCost.toFixed(3)}/hr
          </div>
        )}
      </div>
    </div>
  );
}

export const ParetoScatterChart = memo(ParetoScatterChartComponent);
export default ParetoScatterChart;
