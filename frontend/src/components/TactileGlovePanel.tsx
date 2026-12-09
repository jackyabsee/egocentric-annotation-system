import { memo, useCallback, useMemo, useState } from 'react';
import { useTactileStream } from '../hooks/useTactileStream';
import type {
  ClipRecord,
  TactileArtifactEvent,
  TactileContactBout,
  TaxelLayoutItem,
} from '../types/annotation-schema';
import { formatClockTime } from '../utils/time-lanes';

export interface TactileGlovePanelProps {
  clip: ClipRecord;
  currentTime: number;
  onSeekToTime: (timeSeconds: number) => void;
}

type SignalViewMode = 'filtered' | 'raw';

const WAVEFORM_WIDTH = 860;
const WAVEFORM_HEIGHT = 175;
const WAVEFORM_PAD_LEFT = 46;
const WAVEFORM_PAD_RIGHT = 18;
const WAVEFORM_PAD_TOP = 16;
const WAVEFORM_PAD_BOTTOM = 26;

/**
 * Map a normalized taxel intensity [0, 1] to an accessible slate-to-emerald-to-amber fill color.
 * @param ratio Clamped intensity ratio in [0, 1]
 * @returns CSS hsl() color string
 */
function mapIntensityToColor(ratio: number): string {
  const clamped = Math.max(0, Math.min(1, ratio));
  if (clamped < 0.08) {
    return '#1a222d';
  }
  // Interpolate hue from cool cyan-emerald (165 deg) to warm amber-gold (38 deg) under high force.
  const hue = Math.round(168 - clamped * 130);
  const lightness = Math.round(32 + clamped * 26);
  return `hsl(${hue}, 78%, ${lightness}%)`;
}

interface PalmarHandCardProps {
  handSide: 'left' | 'right';
  layout: TaxelLayoutItem[];
  adcValues: number[];
  rawAdcValues: number[];
  adcScaleCeiling: number;
  visualOverlap: number;
  wristSpeed: number;
  contactProb: number;
  isContactActive: boolean;
  artifactFlags: string[];
  signalMode: SignalViewMode;
}

/**
 * Anatomical 11-taxel palmar heatmap card for a single hand.
 */
function PalmarHandCard({
  handSide,
  layout,
  adcValues,
  rawAdcValues,
  adcScaleCeiling,
  visualOverlap,
  wristSpeed,
  contactProb,
  isContactActive,
  artifactFlags,
  signalMode,
}: PalmarHandCardProps) {
  const hasCrosstalkFlag = artifactFlags.includes(`${handSide}_flexion_crosstalk_suppressed`);
  const hasBlindspotFlag = artifactFlags.includes(`${handSide}_lateral_blindspot_recovered`);
  const peakVal = adcValues.length > 0 ? Math.max(...adcValues) : 0;

  return (
    <div className="panel tactile-hand-card">
      <div className="tactile-hand-header">
        <div>
          <span className="eyebrow">{handSide.toUpperCase()} PALMAR 11-TAXEL ARRAY</span>
          <h3>
            {handSide === 'left' ? 'Left Hand Glove' : 'Right Hand Glove'}{' '}
            <span className={`contact-badge ${isContactActive ? 'active' : 'idle'}`}>
              {isContactActive ? 'IN CONTACT' : 'FREE SPACE'}
            </span>
          </h3>
        </div>
        <div className="tactile-prob-readout">
          <strong>{(contactProb * 100).toFixed(1)}%</strong>
          <small>Fused p(contact)</small>
        </div>
      </div>

      {(hasCrosstalkFlag || hasBlindspotFlag) && (
        <div
          className={`tactile-artifact-banner ${
            hasCrosstalkFlag ? 'crosstalk' : 'blindspot'
          }`}
        >
          {hasCrosstalkFlag
            ? 'Stage 1 Gate Active: Free-space finger-flexion crosstalk spike suppressed'
            : 'Stage 2 Recovery Active: Lateral finger-edge contact rescued via visual overlap + wrist arrest'}
        </div>
      )}

      <div className="tactile-hand-body">
        <svg
          viewBox="0 0 240 250"
          className="palmar-svg"
          role="img"
          aria-label={`${handSide} palmar 11-taxel force heatmap`}
        >
          {/* Subtle palmar anatomical contour */}
          <rect
            x="44"
            y="84"
            width="152"
            height="128"
            rx="38"
            fill="#11161e"
            stroke="#273140"
            strokeWidth="1.5"
          />
          {layout.map((item) => {
            // NOTE: Mirror horizontal coordinate for left hand so both palms face the viewer anatomically.
            const normX = handSide === 'left' ? 1.0 - item.palmar_x : item.palmar_x;
            const cx = 24 + normX * 192;
            const cy = 18 + item.palmar_y * 204;
            const val = adcValues[item.taxel_index] ?? 0;
            const rawVal = rawAdcValues[item.taxel_index] ?? 0;
            const ratio = Math.min(1, val / Math.max(1, adcScaleCeiling));
            const fill = mapIntensityToColor(ratio);

            return (
              <g key={`${handSide}-taxel-${item.taxel_index}`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={15.5}
                  fill={fill}
                  stroke={ratio >= 0.32 ? '#e8f3ff' : '#334154'}
                  strokeWidth={ratio >= 0.32 ? 1.8 : 1.1}
                />
                <text
                  x={cx}
                  y={cy + 3}
                  textAnchor="middle"
                  fontSize="8.5"
                  fontWeight="600"
                  fill="#f1f5f9"
                >
                  {Math.round(val)}
                </text>
                <text
                  x={cx}
                  y={cy + 25}
                  textAnchor="middle"
                  fontSize="7.5"
                  fill="#8b97a8"
                >
                  {item.taxel_name.replace('_', ' ')}
                </text>
                <title>
                  {`${item.taxel_name} (#${item.taxel_index}): ${
                    signalMode === 'filtered' ? `${val.toFixed(0)} detrended` : `${rawVal} raw`
                  } ADC`}
                </title>
              </g>
            );
          })}
        </svg>

        <div className="tactile-kinematic-metrics">
          <div className="kinematic-stat">
            <span>Peak Channel ({signalMode})</span>
            <strong>{Math.round(peakVal).toLocaleString()} ADC</strong>
          </div>
          <div className="kinematic-stat">
            <span>Visual Hand-Object Overlap</span>
            <strong>{(visualOverlap * 100).toFixed(0)}%</strong>
          </div>
          <div className="kinematic-stat">
            <span>Normalized Wrist Speed</span>
            <strong>{wristSpeed.toFixed(2)} u/s</strong>
          </div>
        </div>
      </div>
    </div>
  );
}

/**
 * Phase 5 Visuo-Tactile 2x11 ADC Glove Inspector & Two-Stage Artifact Filtering Panel.
 */
function TactileGlovePanelComponent({
  clip,
  currentTime,
  onSeekToTime,
}: TactileGlovePanelProps) {
  const { stream, activeSample, isLoading, errorMessage, reloadStream } = useTactileStream(
    clip.id,
    currentTime
  );
  const [signalMode, setSignalMode] = useState<SignalViewMode>('filtered');

  const durationSafe = Math.max(0.1, clip.duration_s);
  const plotW = WAVEFORM_WIDTH - WAVEFORM_PAD_LEFT - WAVEFORM_PAD_RIGHT;
  const plotH = WAVEFORM_HEIGHT - WAVEFORM_PAD_TOP - WAVEFORM_PAD_BOTTOM;

  // Use 9500 ADC visual ceiling so 4000-8000 grasp peaks utilize full vertical dynamic range.
  const yMaxAdc = 9500;

  const waveformPaths = useMemo(() => {
    if (!stream || stream.samples.length === 0) {
      return { leftPoints: '', rightPoints: '' };
    }
    const leftCoords: string[] = [];
    const rightCoords: string[] = [];

    for (const sample of stream.samples) {
      const x = WAVEFORM_PAD_LEFT + (sample.time_s / durationSafe) * plotW;
      const leftPeak = Math.max(
        ...(signalMode === 'filtered' ? sample.left_filtered_adc : sample.left_raw_adc)
      );
      const rightPeak = Math.max(
        ...(signalMode === 'filtered' ? sample.right_filtered_adc : sample.right_raw_adc)
      );
      const yL =
        WAVEFORM_PAD_TOP + plotH - Math.min(1, leftPeak / yMaxAdc) * plotH;
      const yR =
        WAVEFORM_PAD_TOP + plotH - Math.min(1, rightPeak / yMaxAdc) * plotH;
      leftCoords.push(`${x.toFixed(1)},${yL.toFixed(1)}`);
      rightCoords.push(`${x.toFixed(1)},${yR.toFixed(1)}`);
    }

    return {
      leftPoints: leftCoords.join(' '),
      rightPoints: rightCoords.join(' '),
    };
  }, [stream, signalMode, durationSafe, plotW, plotH]);

  const handleWaveformClick = useCallback(
    (event: React.MouseEvent<SVGSVGElement>) => {
      const rect = event.currentTarget.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      const svgX = ((event.clientX - rect.left) / rect.width) * WAVEFORM_WIDTH;
      const ratio = Math.max(0, Math.min(1, (svgX - WAVEFORM_PAD_LEFT) / plotW));
      onSeekToTime(ratio * durationSafe);
    },
    [durationSafe, plotW, onSeekToTime]
  );

  if (isLoading) {
    return (
      <div className="status-banner" role="status">
        <h2>Loading 2x11 Wearable Tactile Stream…</h2>
        <p className="muted">Synchronizing palmar taxel telemetry with video PTS timeline.</p>
      </div>
    );
  }

  if (errorMessage) {
    return (
      <div className="status-banner" role="alert">
        <h2>Tactile Telemetry Error</h2>
        <p className="muted">{errorMessage}</p>
        <button type="button" onClick={() => void reloadStream()}>
          Retry Load
        </button>
      </div>
    );
  }

  if (!stream || !activeSample) {
    return (
      <div className="panel empty-sheets-box">
        <h2>No 2x11 Hardware Tactile Stream Attached to Clip {clip.id}</h2>
        <p className="muted">
          Vision-only clips (S1–S25) intentionally omit simulated glove signals. To attach a real
          synchronized 2x11 ADC hardware CSV/JSON log, run the ingestion CLI:
        </p>
        <pre className="cli-snippet">
          {`python cli/tactile.py ingest --clip-id ${clip.id} --log <hardware_log_path>`}
        </pre>
        <button type="button" className="secondary" onClick={() => void reloadStream()}>
          Refresh Tactile Store
        </button>
      </div>
    );
  }

  const activeBouts: TactileContactBout[] =
    signalMode === 'filtered' ? stream.filtered_contact_bouts : stream.raw_contact_bouts;
  const playheadX =
    WAVEFORM_PAD_LEFT + Math.min(1, Math.max(0, currentTime / durationSafe)) * plotW;

  return (
    <section aria-label="Visuo-tactile 2x11 glove synchronization and artifact inspector">
      <div className="compare-controls">
        <label>
          <span>Signal Conditioning Mode</span>
          <select
            value={signalMode}
            onChange={(e) => setSignalMode(e.target.value as SignalViewMode)}
            aria-label="Select raw vs artifact-filtered tactile signal view"
          >
            <option value="filtered">
              Artifact-Filtered (Rolling Q0.15 + Flexion Gate + Blind-Spot Recovery)
            </option>
            <option value="raw">
              Raw Unfiltered 2x11 ADC ([0, 16380] Threshold &gt;= 2200)
            </option>
          </select>
        </label>

        <div className="tactile-diag-chips">
          <span className="telemetry-chip">
            <strong>Rate:</strong> {stream.sample_rate_hz.toFixed(1)} Hz (
            {stream.diagnostics.total_samples} ticks)
          </span>
          <span className="telemetry-chip">
            <strong>Coverage (Raw → Filtered):</strong>{' '}
            {stream.diagnostics.raw_contact_coverage_pct.toFixed(1)}% →{' '}
            {stream.diagnostics.filtered_contact_coverage_pct.toFixed(1)}%
          </span>
          <span className="telemetry-chip crosstalk-chip">
            <strong>Crosstalk Suppressed:</strong>{' '}
            {stream.diagnostics.flexion_crosstalk_frames_suppressed} frames
          </span>
          <span className="telemetry-chip blindspot-chip">
            <strong>Blind Spots Recovered:</strong>{' '}
            {stream.diagnostics.lateral_blindspot_frames_recovered} frames
          </span>
        </div>

        <label className="compare-clock">
          <span>
            Synchronized Playhead: <strong>{formatClockTime(currentTime)}</strong> (sample @{' '}
            {activeSample.time_s.toFixed(2)}s)
          </span>
          <input
            type="range"
            min={0}
            max={clip.duration_s}
            step={0.05}
            value={Math.min(clip.duration_s, currentTime)}
            onChange={(e) => onSeekToTime(Number(e.target.value))}
          />
        </label>
      </div>

      <div className="tactile-hands-grid">
        <PalmarHandCard
          handSide="left"
          layout={stream.taxel_layout}
          adcValues={
            signalMode === 'filtered'
              ? activeSample.left_filtered_adc
              : activeSample.left_raw_adc
          }
          rawAdcValues={activeSample.left_raw_adc}
          adcScaleCeiling={7500}
          visualOverlap={activeSample.left_visual_overlap}
          wristSpeed={activeSample.left_wrist_speed}
          contactProb={activeSample.left_contact_prob}
          isContactActive={
            signalMode === 'filtered'
              ? activeSample.left_filtered_active
              : activeSample.left_raw_active
          }
          artifactFlags={activeSample.artifact_flags}
          signalMode={signalMode}
        />

        <PalmarHandCard
          handSide="right"
          layout={stream.taxel_layout}
          adcValues={
            signalMode === 'filtered'
              ? activeSample.right_filtered_adc
              : activeSample.right_raw_adc
          }
          rawAdcValues={activeSample.right_raw_adc}
          adcScaleCeiling={7500}
          visualOverlap={activeSample.right_visual_overlap}
          wristSpeed={activeSample.right_wrist_speed}
          contactProb={activeSample.right_contact_prob}
          isContactActive={
            signalMode === 'filtered'
              ? activeSample.right_filtered_active
              : activeSample.right_raw_active
          }
          artifactFlags={activeSample.artifact_flags}
          signalMode={signalMode}
        />
      </div>

      <div className="panel tactile-waveform-card">
        <div className="list-heading">
          <div>
            <h2>
              Bimanual Peak ADC Waveform &amp; Contact Bouts ({activeBouts.length}{' '}
              {signalMode} bouts)
            </h2>
            <p>
              Click anywhere along the trace to scrub video + palmar heatmaps · Cyan = Left Hand ·
              Violet = Right Hand · Amber bands = Crosstalk Suppressed · Emerald bands = Lateral
              Blind Spot Recovered
            </p>
          </div>
          <span className="tag">{stream.source_label}</span>
        </div>

        <div className="pareto-svg-wrap">
          <svg
            viewBox={`0 0 ${WAVEFORM_WIDTH} ${WAVEFORM_HEIGHT}`}
            onClick={handleWaveformClick}
            className="tactile-waveform-svg"
            role="img"
            aria-label="Interactive bimanual tactile ADC waveform"
          >
            <rect
              x={WAVEFORM_PAD_LEFT}
              y={WAVEFORM_PAD_TOP}
              width={plotW}
              height={plotH}
              fill="#0d1117"
              stroke="#242c37"
            />

            {/* Highlight artifact intervals */}
            {stream.artifact_events.map((ev: TactileArtifactEvent) => {
              const x0 = WAVEFORM_PAD_LEFT + (ev.start_s / durationSafe) * plotW;
              const w = Math.max(3, ((ev.end_s - ev.start_s) / durationSafe) * plotW);
              const fill =
                ev.kind === 'flexion_crosstalk_suppressed'
                  ? 'rgba(245, 158, 11, 0.18)'
                  : 'rgba(16, 185, 129, 0.20)';
              return (
                <rect
                  key={ev.event_id}
                  x={x0}
                  y={WAVEFORM_PAD_TOP}
                  width={w}
                  height={plotH}
                  fill={fill}
                />
              );
            })}

            {/* Raw contact threshold dashed guide (2200 ADC) */}
            <line
              x1={WAVEFORM_PAD_LEFT}
              x2={WAVEFORM_PAD_LEFT + plotW}
              y1={WAVEFORM_PAD_TOP + plotH - (2200 / yMaxAdc) * plotH}
              y2={WAVEFORM_PAD_TOP + plotH - (2200 / yMaxAdc) * plotH}
              stroke="#475569"
              strokeDasharray="4 4"
              strokeWidth="1"
            />
            <text
              x={WAVEFORM_PAD_LEFT - 6}
              y={WAVEFORM_PAD_TOP + plotH - (2200 / yMaxAdc) * plotH + 3}
              textAnchor="end"
              fontSize="9"
              fill="#8b97a8"
            >
              2.2k
            </text>

            {/* Left & Right peak ADC polylines */}
            <polyline
              fill="none"
              stroke="#38bdf8"
              strokeWidth="1.6"
              points={waveformPaths.leftPoints}
            />
            <polyline
              fill="none"
              stroke="#c084fc"
              strokeWidth="1.6"
              points={waveformPaths.rightPoints}
            />

            {/* Synchronized playhead */}
            <line
              x1={playheadX}
              x2={playheadX}
              y1={WAVEFORM_PAD_TOP}
              y2={WAVEFORM_PAD_TOP + plotH}
              stroke="#f8fafc"
              strokeWidth="1.8"
            />
          </svg>
        </div>
      </div>

      <div className="panel annotation-list">
        <div className="list-heading">
          <div>
            <h2>Detected Hardware Artifact Events ({stream.artifact_events.length})</h2>
            <p>
              Click any event to jump to its exact video timestamp and compare Raw vs.
              Artifact-Filtered palmar states.
            </p>
          </div>
        </div>
        {stream.artifact_events.length === 0 ? (
          <div className="empty-ledger">
            No flexion-crosstalk or lateral blind-spot events flagged in this clip.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Window</th>
                  <th>Event ID</th>
                  <th>Hand</th>
                  <th>Artifact Mechanism</th>
                  <th>Peak Raw ADC</th>
                  <th>Fused p(contact)</th>
                  <th>Diagnostic Note</th>
                </tr>
              </thead>
              <tbody>
                {stream.artifact_events.map((ev) => (
                  <tr key={ev.event_id}>
                    <td>
                      {formatClockTime(ev.start_s)} – {formatClockTime(ev.end_s)}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="row-select"
                        onClick={() => onSeekToTime(ev.start_s)}
                      >
                        <strong>{ev.event_id}</strong>
                      </button>
                    </td>
                    <td>{ev.hand}</td>
                    <td>
                      <span
                        className={`level-pill ${
                          ev.kind === 'flexion_crosstalk_suppressed' ? '' : 'action'
                        }`}
                      >
                        {ev.kind === 'flexion_crosstalk_suppressed'
                          ? 'Stage 1: Crosstalk Suppressed'
                          : 'Stage 2: Blind Spot Recovered'}
                      </span>
                    </td>
                    <td>{ev.peak_raw_adc.toLocaleString()}</td>
                    <td>{(ev.mean_contact_prob * 100).toFixed(1)}%</td>
                    <td className="muted">{ev.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

export const TactileGlovePanel = memo(TactileGlovePanelComponent);
export default TactileGlovePanel;
