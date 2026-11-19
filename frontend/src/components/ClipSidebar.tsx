import { memo } from 'react';
import type { ClipRecord } from '../types/annotation-schema';
import { formatClockTime } from '../utils/time-lanes';

export interface ClipSidebarProps {
  clips: ClipRecord[];
  selectedClipId: string;
  onSelectClip: (clipId: string) => void;
}

/**
 * Left navigation rail listing ingested egocentric clips and multi-run counts.
 */
function ClipSidebarComponent({
  clips,
  selectedClipId,
  onSelectClip,
}: ClipSidebarProps) {
  return (
    <aside className="sidebar" aria-label="Ingested recordings">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          EA
        </div>
        <div>
          Ego-Atlas Bench
          <small>MULTI-MODEL WORKBENCH</small>
        </div>
      </div>

      <div className="side-caption">
        <span>RECORDINGS</span>
        <span>{clips.length}</span>
      </div>

      <nav className="clip-nav" aria-label="Choose a recording">
        {clips.map((clip) => {
          const isSelected = clip.id === selectedClipId;
          const isLocalFile =
            !clip.source.startsWith('http://') && !clip.source.startsWith('https://');
          const hasGroundTruth = clip.runs.some((r) => r.is_ground_truth);

          return (
            <button
              key={clip.id}
              type="button"
              className={`clip-button${isSelected ? ' selected' : ''}`}
              aria-current={isSelected ? 'true' : 'false'}
              onClick={() => onSelectClip(clip.id)}
            >
              <div className="clip-button-top">
                <span className="clip-id-badge">
                  <span
                    className={`source-dot${isLocalFile ? ' local' : ''}`}
                    title={isLocalFile ? 'Local MP4 recording' : 'Remote TRS stream'}
                  />
                  {clip.id}
                </span>
                {hasGroundTruth && <span className="gt-pill">GT ★</span>}
              </div>
              <strong>{clip.title}</strong>
              <small>
                {formatClockTime(clip.duration_s)} · {clip.runs.length}{' '}
                {clip.runs.length === 1 ? 'run' : 'runs'}
              </small>
            </button>
          );
        })}
      </nav>

      <div className="side-bottom">
        <p>
          Automated 9-stage visuo-tactile &amp; VLM inference runs exclusively in Python CLI
          scripts.
        </p>
        <p className="cli-hint">python cli/annotate.py --help</p>
      </div>
    </aside>
  );
}

export const ClipSidebar = memo(ClipSidebarComponent);
export default ClipSidebar;
