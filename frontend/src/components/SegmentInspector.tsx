import { type FormEvent, memo, useEffect, useMemo, useState } from 'react';
import { resolveEvidenceAssetUrl } from '../services/api-client';
import type {
  AnnotationRunPayload,
  EvidenceFrameRef,
  ReviewStatus,
  SegmentEditPayload,
  SegmentSpan,
} from '../types/annotation-schema';
import { formatClockTime } from '../utils/time-lanes';

export interface SegmentInspectorProps {
  clipDurationSeconds: number;
  activeRun: AnnotationRunPayload | null;
  selectedSegment: SegmentSpan | null;
  onSaveEdit: (segmentId: string, patch: SegmentEditPayload) => Promise<void>;
  onJumpToFrame: (frame: EvidenceFrameRef) => void;
}

/**
 * Right-column HITL inspector supporting coupled subtask boundary edits, evidence preview, and audit history.
 */
function SegmentInspectorComponent({
  clipDurationSeconds,
  activeRun,
  selectedSegment,
  onSaveEdit,
  onJumpToFrame,
}: SegmentInspectorProps) {
  const [draftLabel, setDraftLabel] = useState<string>('');
  const [draftStart, setDraftStart] = useState<string>('0');
  const [draftEnd, setDraftEnd] = useState<string>('0');
  const [draftStatus, setDraftStatus] = useState<ReviewStatus>('pending');
  const [draftNote, setDraftNote] = useState<string>('');
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<{
    isError: boolean;
    text: string;
  } | null>(null);

  useEffect(() => {
    if (!selectedSegment) {
      return;
    }
    setDraftLabel(selectedSegment.label);
    setDraftStart(String(selectedSegment.start_s));
    setDraftEnd(String(selectedSegment.end_s));
    setDraftStatus(selectedSegment.review_status);
    setDraftNote(selectedSegment.review_note);
    setStatusMessage(null);
  }, [selectedSegment]);

  const objectDescriptions = useMemo(() => {
    const map = new Map<string, string>();
    for (const obj of activeRun?.objects ?? []) {
      map.set(obj.id, obj.description);
    }
    return map;
  }, [activeRun]);

  const boundaryLocks = useMemo(() => {
    if (!selectedSegment || !activeRun || selectedSegment.level !== 'subtask') {
      return { lockStart: false, lockEnd: false };
    }
    const orderedSubs = [...activeRun.subtasks].sort((a, b) => a.start_s - b.start_s);
    const pos = orderedSubs.findIndex((s) => s.id === selectedSegment.id);
    return {
      lockStart: pos === 0,
      lockEnd: pos === orderedSubs.length - 1,
    };
  }, [selectedSegment, activeRun]);

  if (!selectedSegment) {
    return (
      <aside className="inspector" aria-label="Annotation details">
        <p className="muted">Select a subtask or action span to inspect its evidence.</p>
      </aside>
    );
  }

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const parsedStart = Number(draftStart);
    const parsedEnd = Number(draftEnd);
    if (!Number.isFinite(parsedStart) || !Number.isFinite(parsedEnd)) {
      setStatusMessage({ isError: true, text: 'Start and End must be valid numbers.' });
      return;
    }

    setIsSaving(true);
    setStatusMessage(null);
    try {
      await onSaveEdit(selectedSegment.id, {
        label: draftLabel.trim(),
        start_s: parsedStart,
        end_s: parsedEnd,
        review_status: draftStatus,
        review_note: draftNote.trim(),
      });
      setStatusMessage({
        isError: false,
        text: 'Saved and validated against all 6 TRS mathematical invariants.',
      });
    } catch (err) {
      setStatusMessage({
        isError: true,
        text: err instanceof Error ? err.message : 'Failed to save segment edit.',
      });
    } finally {
      setIsSaving(false);
    }
  };

  const handRoleEntries = Object.entries(selectedSegment.hand_roles ?? {});
  const revisions = selectedSegment.revisions ?? [];

  return (
    <aside className="inspector" aria-label="Annotation details">
      <div className="inspector-heading">
        <span>{selectedSegment.level.toUpperCase()} SPAN</span>
        <span>{selectedSegment.id}</span>
      </div>

      <form onSubmit={(e) => void handleSubmit(e)}>
        <label htmlFor="edit-label">Annotation Label</label>
        <textarea
          id="edit-label"
          rows={3}
          required
          value={draftLabel}
          onChange={(e) => setDraftLabel(e.target.value)}
        />

        <div className="time-fields">
          <label htmlFor="edit-start">
            Start (s)
            <input
              id="edit-start"
              type="number"
              step="any"
              min={0}
              max={clipDurationSeconds}
              required
              readOnly={boundaryLocks.lockStart}
              title={
                boundaryLocks.lockStart
                  ? 'First subtask start_s is anchored at 0.00s.'
                  : undefined
              }
              value={draftStart}
              onChange={(e) => setDraftStart(e.target.value)}
            />
          </label>

          <label htmlFor="edit-end">
            End (s)
            <input
              id="edit-end"
              type="number"
              step="any"
              min={0}
              max={clipDurationSeconds}
              required
              readOnly={boundaryLocks.lockEnd}
              title={
                boundaryLocks.lockEnd
                  ? 'Final subtask end_s is anchored at clip duration.'
                  : undefined
              }
              value={draftEnd}
              onChange={(e) => setDraftEnd(e.target.value)}
            />
          </label>
        </div>

        <p className="muted boundary-bracket-note">
          Start bracket: [{selectedSegment.start_boundary.range_s[0].toFixed(2)}s,{' '}
          {selectedSegment.start_boundary.range_s[1].toFixed(2)}s] · End bracket: [
          {selectedSegment.end_boundary.range_s[0].toFixed(2)}s,{' '}
          {selectedSegment.end_boundary.range_s[1].toFixed(2)}s] (
          {selectedSegment.start_boundary.basis})
          {selectedSegment.level === 'subtask' &&
            ' · Interior subtask edits automatically shift adjacent neighbors.'}
        </p>

        <div className="tags">
          {selectedSegment.verb && (
            <span className="tag verb-tag">verb: {selectedSegment.verb}</span>
          )}
          <span className="tag">hands: {selectedSegment.hands}</span>
          <span className="tag">src: {selectedSegment.provenance}</span>
          {selectedSegment.start_boundary.basis === 'high_freq_visuo_tactile_refinement' && (
            <span className="tag obj-tag">Stage 8 High-Freq Visuo-Tactile Refined</span>
          )}
          {selectedSegment.parent_id && (
            <span className="tag">parent: {selectedSegment.parent_id}</span>
          )}
          {selectedSegment.object_ids.map((objId) => (
            <span
              key={objId}
              className="tag obj-tag"
              title={objectDescriptions.get(objId) ?? objId}
            >
              {objId}
            </span>
          ))}
        </div>

        {handRoleEntries.length > 0 && (
          <div className="hand-roles-box">
            {handRoleEntries.map(([side, roleText]) => (
              <div key={side}>
                <strong>{side}:</strong> {roleText}
              </div>
            ))}
          </div>
        )}

        <h3>Visible Evidence ({selectedSegment.evidence_frames.length})</h3>
        {selectedSegment.evidence_description && (
          <p className="evidence-description">{selectedSegment.evidence_description}</p>
        )}

        {selectedSegment.evidence_frames.length > 0 && (
          <div className="evidence-images">
            {selectedSegment.evidence_frames.map((frame) => (
              <button
                key={`${selectedSegment.id}-f-${frame.frame_index}`}
                type="button"
                className="evidence-button"
                onClick={() => onJumpToFrame(frame)}
                title={`Jump to ${frame.time_s.toFixed(2)}s and preview frame`}
              >
                <div className="thumb-viewport">
                  <img
                    src={resolveEvidenceAssetUrl(frame.image)}
                    alt={`Evidence frame ${frame.frame_index}`}
                    loading="lazy"
                  />
                </div>
                <span>{formatClockTime(frame.time_s)}</span>
              </button>
            ))}
          </div>
        )}

        {(selectedSegment.state_before || selectedSegment.state_after) && (
          <div className="state-change">
            {selectedSegment.state_before && (
              <div>
                <strong>Before:</strong> {selectedSegment.state_before}
              </div>
            )}
            {selectedSegment.state_after && (
              <div>
                <strong>After:</strong> {selectedSegment.state_after}
              </div>
            )}
          </div>
        )}

        {selectedSegment.uncertainty.length > 0 && (
          <div className="uncertainty">
            <strong>Epistemic Uncertainty</strong>
            <ul>
              {selectedSegment.uncertainty.map((note, idx) => (
                <li key={`${selectedSegment.id}-unc-${idx}`}>{note}</li>
              ))}
            </ul>
          </div>
        )}

        <label htmlFor="review-status">Reviewer Decision</label>
        <select
          id="review-status"
          value={draftStatus}
          onChange={(e) => setDraftStatus(e.target.value as ReviewStatus)}
        >
          <option value="pending">Pending review</option>
          <option value="accepted">Accepted by reviewer</option>
          <option value="needs_changes">Needs changes</option>
        </select>

        <label htmlFor="review-note">Reviewer Notes</label>
        <textarea
          id="review-note"
          rows={2}
          placeholder="Corrections, occlusion notes, or boundary adjustments"
          value={draftNote}
          onChange={(e) => setDraftNote(e.target.value)}
        />

        <button type="submit" className="primary" disabled={isSaving}>
          {isSaving ? 'Validating & Saving…' : 'Save Validated Annotation'}
        </button>

        {statusMessage && (
          <p
            className={`save-status${statusMessage.isError ? ' error' : ' ok'}`}
            role="status"
            aria-live="polite"
          >
            {statusMessage.text}
          </p>
        )}
      </form>

      {revisions.length > 0 && (
        <details className="revision-drawer">
          <summary>Revision Audit Log ({revisions.length})</summary>
          <ul className="revision-list">
            {revisions.map((rev, idx) => (
              <li key={`${rev.at}-${idx}`}>
                <span>
                  {rev.at.slice(0, 19).replace('T', ' ')} ({rev.author})
                </span>
                <div>
                  Prev: [{rev.previous.start_s.toFixed(2)}s–
                  {rev.previous.end_s.toFixed(2)}s] &ldquo;{rev.previous.label}&rdquo;
                </div>
              </li>
            ))}
          </ul>
        </details>
      )}
    </aside>
  );
}

export const SegmentInspector = memo(SegmentInspectorComponent);
export default SegmentInspector;
