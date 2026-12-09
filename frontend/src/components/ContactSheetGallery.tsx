import { memo, useState } from 'react';
import { resolveEvidenceAssetUrl } from '../services/api-client';
import type {
  AnnotationRunPayload,
  ClipRecord,
  ContactSheetItem,
  EvidenceFrameRef,
} from '../types/annotation-schema';
import { formatClockTime } from '../utils/time-lanes';

export interface ContactSheetGalleryProps {
  clip: ClipRecord;
  activeRun: AnnotationRunPayload | null;
  onJumpToTileFrame: (frame: EvidenceFrameRef) => void;
}

/**
 * Contact-Sheet composite grid inspector and clip-scoped Object Registry panel (lazy-loaded).
 */
function ContactSheetGalleryComponent({
  clip,
  activeRun,
  onJumpToTileFrame,
}: ContactSheetGalleryProps) {
  const [selectedSheetIndex, setSelectedSheetIndex] = useState<number>(0);

  const activeSheet: ContactSheetItem | null =
    clip.contact_sheets[selectedSheetIndex] ?? clip.contact_sheets[0] ?? null;

  return (
    <section className="sheets-gallery-panel" aria-label="Contact sheets and objects">
      <div className="sheets-layout">
        <div className="media-panel sheet-viewer-card">
          <div className="media-toolbar">
            <span>
              TIMESTAMPED CONTACT SHEETS ({clip.contact_sheets.length})
            </span>
            {clip.contact_sheets.length > 0 && (
              <select
                value={activeSheet?.sheet_index ?? 0}
                onChange={(e) => setSelectedSheetIndex(Number(e.target.value))}
                aria-label="Choose Contact Sheet"
              >
                {clip.contact_sheets.map((sh) => (
                  <option key={sh.sheet_index} value={sh.sheet_index}>
                    Sheet #{sh.sheet_index} · {formatClockTime(sh.start_s)} –{' '}
                    {formatClockTime(sh.end_s)} ({sh.grid_columns}×{sh.grid_rows})
                  </option>
                ))}
              </select>
            )}
          </div>

          {!activeSheet ? (
            <div className="empty-sheets-box">
              <p>
                No composite Contact Sheets cached on this clip record (remote TRS stream).
                Select local clip <strong>S1</strong> or ingest a local MP4 via{' '}
                <code>cli/ingest.py</code> to inspect timestamped Contact Sheets (2×6, 2×4,
                2×3, 5×3).
              </p>
            </div>
          ) : (
            <div className="sheet-stage">
              <img
                src={resolveEvidenceAssetUrl(activeSheet.image)}
                alt={`Contact sheet ${activeSheet.sheet_index} covering ${activeSheet.start_s.toFixed(
                  2
                )}s to ${activeSheet.end_s.toFixed(2)}s`}
              />

              <div className="sheet-tile-chips">
                <span className="muted">Click any tile timestamp to seek video:</span>
                <div className="tags">
                  {activeSheet.tile_frames.map((tile, idx) => (
                    <button
                      key={`sheet-${activeSheet.sheet_index}-f-${tile.frame_index}`}
                      type="button"
                      className="tag clickable-tag"
                      onClick={() => onJumpToTileFrame(tile)}
                    >
                      #{String(idx + 1).padStart(2, '0')} · {formatClockTime(tile.time_s)}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        <aside className="inspector object-registry-card">
          <div className="inspector-heading">
            <span>CLIP OBJECT REGISTRY</span>
            <span>{activeRun?.objects.length ?? 0} OBJECTS</span>
          </div>

          {!activeRun || activeRun.objects.length === 0 ? (
            <p className="muted">No objects registered for this run.</p>
          ) : (
            <ul className="object-registry-list">
              {activeRun.objects.map((obj) => (
                <li key={obj.id}>
                  <code>{obj.id}</code>
                  <p>{obj.description}</p>
                  <small className="muted">
                    Scope: {obj.identity_scope} · {obj.identity_uncertainty}
                  </small>
                </li>
              ))}
            </ul>
          )}
        </aside>
      </div>
    </section>
  );
}

export const ContactSheetGallery = memo(ContactSheetGalleryComponent);
export default ContactSheetGallery;
