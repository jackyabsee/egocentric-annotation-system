import { memo } from 'react';
import {
  type LevelFilterOption,
  type StatusFilterOption,
  useSegmentFilter,
} from '../hooks/useSegmentFilter';
import { useVirtualScroll } from '../hooks/useVirtualScroll';
import type { AnnotationRunPayload, SegmentSpan } from '../types/annotation-schema';
import { formatClockTime } from '../utils/time-lanes';

export interface VirtualSegmentLedgerProps {
  activeRun: AnnotationRunPayload | null;
  selectedSegmentId: string;
  currentTime: number;
  onSelectSegment: (segment: SegmentSpan) => void;
}

const ROW_HEIGHT_PX = 46;
const VIEWPORT_HEIGHT_PX = 460;

/**
 * Virtual-scrolled annotation ledger handling hundreds of content-driven hierarchical segments at 60fps.
 */
function VirtualSegmentLedgerComponent({
  activeRun,
  selectedSegmentId,
  currentTime,
  onSelectSegment,
}: VirtualSegmentLedgerProps) {
  const {
    levelFilter,
    statusFilter,
    searchQuery,
    filteredSegments,
    setLevelFilter,
    setStatusFilter,
    setSearchQuery,
  } = useSegmentFilter(activeRun);

  const { startIndex, endIndex, topSpacerHeight, bottomSpacerHeight, onScroll } =
    useVirtualScroll(filteredSegments.length, ROW_HEIGHT_PX, VIEWPORT_HEIGHT_PX);

  const visibleSlice = filteredSegments.slice(startIndex, endIndex);

  return (
    <section className="annotation-list" aria-label="Annotation ledger">
      <div className="list-heading">
        <div>
          <h2>Annotation Ledger ({filteredSegments.length})</h2>
          <p>
            Subtasks partition the clip without gaps; actions capture nested bimanual manipulation.
          </p>
        </div>

        <div className="filters">
          <select
            value={levelFilter}
            aria-label="Filter annotation level"
            onChange={(e) => setLevelFilter(e.target.value as LevelFilterOption)}
          >
            <option value="all">All levels</option>
            <option value="subtask">Subtasks only</option>
            <option value="action">Actions only</option>
          </select>

          <select
            value={statusFilter}
            aria-label="Filter review status"
            onChange={(e) => setStatusFilter(e.target.value as StatusFilterOption)}
          >
            <option value="all">All review states</option>
            <option value="pending">Pending</option>
            <option value="accepted">Accepted</option>
            <option value="needs_changes">Needs changes</option>
          </select>

          <input
            type="search"
            placeholder="Search labels, verbs, objects…"
            aria-label="Search annotations"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>
      </div>

      {filteredSegments.length === 0 ? (
        <p className="empty-ledger">
          No matching annotations. Adjust the level, review status, or search filter.
        </p>
      ) : (
        <div
          className="virtual-table-viewport"
          style={{ maxHeight: `${VIEWPORT_HEIGHT_PX}px` }}
          onScroll={onScroll}
        >
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>ID / Level</th>
                <th>What Happens</th>
                <th>Hands</th>
                <th>Objects</th>
                <th>Review</th>
              </tr>
            </thead>
            <tbody>
              {topSpacerHeight > 0 && (
                <tr aria-hidden="true" className="spacer-row">
                  <td colSpan={6} style={{ height: `${topSpacerHeight}px`, padding: 0 }} />
                </tr>
              )}

              {visibleSlice.map((seg) => {
                const isSelected = seg.id === selectedSegmentId;
                const isPlaying = currentTime >= seg.start_s && currentTime < seg.end_s;
                const rowClass = [
                  isSelected ? 'selected' : '',
                  isPlaying ? 'playing' : '',
                ]
                  .filter(Boolean)
                  .join(' ');

                return (
                  <tr
                    key={seg.id}
                    className={rowClass}
                    style={{ height: `${ROW_HEIGHT_PX}px` }}
                  >
                    <td>
                      {formatClockTime(seg.start_s)}–{formatClockTime(seg.end_s)}
                    </td>
                    <td>
                      <span className={`level-pill ${seg.level}`}>{seg.level}</span>{' '}
                      <small>{seg.id}</small>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="row-select"
                        onClick={() => onSelectSegment(seg)}
                      >
                        {seg.label}
                      </button>
                    </td>
                    <td>{seg.hands}</td>
                    <td className="objects-cell">
                      {seg.object_ids.map((o) => o.split('.').pop()).join(', ') || '—'}
                    </td>
                    <td className={`review-${seg.review_status}`}>
                      {seg.review_status.replace('_', ' ')}
                    </td>
                  </tr>
                );
              })}

              {bottomSpacerHeight > 0 && (
                <tr aria-hidden="true" className="spacer-row">
                  <td
                    colSpan={6}
                    style={{ height: `${bottomSpacerHeight}px`, padding: 0 }}
                  />
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export const VirtualSegmentLedger = memo(VirtualSegmentLedgerComponent);
export default VirtualSegmentLedger;
