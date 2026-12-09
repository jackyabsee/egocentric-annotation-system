import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchAllClips,
  patchRunSegment,
  promoteRunToGroundTruth,
} from '../services/api-client';
import type {
  AnnotationRunPayload,
  ClipRecord,
  SegmentEditPayload,
  SegmentSpan,
} from '../types/annotation-schema';

export interface WorkbenchDataState {
  clips: ClipRecord[];
  isLoading: boolean;
  loadError: string | null;
  activeClip: ClipRecord | null;
  activeRun: AnnotationRunPayload | null;
  selectedSegment: SegmentSpan | null;
  selectedClipId: string;
  selectedRunId: string;
  selectedSegmentId: string;
  selectClip: (clipId: string) => void;
  selectRun: (runId: string) => void;
  selectSegment: (segmentId: string) => void;
  saveSegmentEdit: (segmentId: string, patch: SegmentEditPayload) => Promise<void>;
  promoteActiveRunToGroundTruth: () => Promise<void>;
  reloadClips: () => Promise<void>;
}

/**
 * Manage clip catalog, side-by-side run selection, and server-validated HITL mutations.
 * @returns Workbench state and mutation callbacks
 */
export function useWorkbenchData(): WorkbenchDataState {
  const [clips, setClips] = useState<ClipRecord[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedClipId, setSelectedClipId] = useState<string>('');
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [selectedSegmentId, setSelectedSegmentId] = useState<string>('');

  const reloadClips = useCallback(async () => {
    setIsLoading(true);
    setLoadError(null);
    try {
      const loaded = await fetchAllClips();
      // Prioritize TRS featured clip M7 and TRS reference recordings first, followed by local recordings.
      const trsOrder = ['M7', 'E3', 'E6', 'E9', 'M1', 'M3'];
      const ordered = [...loaded].sort((left, right) => {
        const leftTrs = trsOrder.indexOf(left.id);
        const rightTrs = trsOrder.indexOf(right.id);
        if (leftTrs !== -1 && rightTrs !== -1) return leftTrs - rightTrs;
        if (leftTrs !== -1) return -1;
        if (rightTrs !== -1) return 1;
        return left.id.localeCompare(right.id, undefined, { numeric: true });
      });
      setClips(ordered);

      if (ordered.length > 0) {
        const defaultClip = ordered[0];
        const preferredRun =
          defaultClip.runs.find((r) => r.is_ground_truth) ??
          defaultClip.runs.find((r) => r.telemetry.paradigm === 'trs-import') ??
          defaultClip.runs.find((r) => r.telemetry.paradigm === 'agent-multi-pass') ??
          defaultClip.runs[0] ??
          null;
        setSelectedClipId((prev) => prev || defaultClip.id);
        if (preferredRun) {
          setSelectedRunId((prev) => prev || preferredRun.run_id);
          setSelectedSegmentId((prev) => prev || preferredRun.subtasks[0]?.id || '');
        }
      }
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to load clips.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void reloadClips();
  }, [reloadClips]);

  const activeClip = useMemo(
    () => clips.find((c) => c.id === selectedClipId) ?? clips[0] ?? null,
    [clips, selectedClipId]
  );

  const activeRun = useMemo(() => {
    if (!activeClip || activeClip.runs.length === 0) {
      return null;
    }
    return (
      activeClip.runs.find((r) => r.run_id === selectedRunId) ??
      activeClip.runs.find((r) => r.is_ground_truth) ??
      activeClip.runs[0]
    );
  }, [activeClip, selectedRunId]);

  const allActiveSegments = useMemo(() => {
    if (!activeRun) {
      return [];
    }
    return [...activeRun.subtasks, ...activeRun.actions];
  }, [activeRun]);

  const selectedSegment = useMemo(() => {
    if (allActiveSegments.length === 0) {
      return null;
    }
    return (
      allActiveSegments.find((seg) => seg.id === selectedSegmentId) ??
      allActiveSegments[0]
    );
  }, [allActiveSegments, selectedSegmentId]);

  const selectClip = useCallback(
    (clipId: string) => {
      setSelectedClipId(clipId);
      const targetClip = clips.find((c) => c.id === clipId);
      if (targetClip && targetClip.runs.length > 0) {
        const nextRun =
          targetClip.runs.find((r) => r.is_ground_truth) ??
          targetClip.runs.find((r) => r.telemetry.paradigm === 'trs-import') ??
          targetClip.runs.find((r) => r.telemetry.paradigm === 'agent-multi-pass') ??
          targetClip.runs[0];
        setSelectedRunId(nextRun.run_id);
        setSelectedSegmentId(nextRun.subtasks[0]?.id ?? nextRun.actions[0]?.id ?? '');
      } else {
        setSelectedRunId('');
        setSelectedSegmentId('');
      }
    },
    [clips]
  );

  const selectRun = useCallback(
    (runId: string) => {
      setSelectedRunId(runId);
      const targetRun = activeClip?.runs.find((r) => r.run_id === runId);
      if (targetRun) {
        setSelectedSegmentId(targetRun.subtasks[0]?.id ?? targetRun.actions[0]?.id ?? '');
      }
    },
    [activeClip]
  );

  const selectSegment = useCallback((segmentId: string) => {
    setSelectedSegmentId(segmentId);
  }, []);

  const saveSegmentEdit = useCallback(
    async (segmentId: string, patch: SegmentEditPayload) => {
      if (!activeClip || !activeRun) {
        return;
      }
      const updatedRun = await patchRunSegment(
        activeClip.id,
        activeRun.run_id,
        segmentId,
        patch
      );
      setClips((prevClips) =>
        prevClips.map((clipItem) =>
          clipItem.id !== activeClip.id
            ? clipItem
            : {
                ...clipItem,
                runs: clipItem.runs.map((runItem) =>
                  runItem.run_id === updatedRun.run_id ? updatedRun : runItem
                ),
              }
        )
      );
    },
    [activeClip, activeRun]
  );

  const promoteActiveRunToGroundTruth = useCallback(async () => {
    if (!activeClip || !activeRun) {
      return;
    }
    const promotedRun = await promoteRunToGroundTruth(activeClip.id, activeRun.run_id);
    setClips((prevClips) =>
      prevClips.map((clipItem) =>
        clipItem.id !== activeClip.id
          ? clipItem
          : {
              ...clipItem,
              runs: clipItem.runs.map((runItem) =>
                runItem.run_id === promotedRun.run_id
                  ? promotedRun
                  : { ...runItem, is_ground_truth: false }
              ),
            }
      )
    );
  }, [activeClip, activeRun]);

  return {
    clips,
    isLoading,
    loadError,
    activeClip,
    activeRun,
    selectedSegment,
    selectedClipId: activeClip?.id ?? '',
    selectedRunId: activeRun?.run_id ?? '',
    selectedSegmentId: selectedSegment?.id ?? '',
    selectClip,
    selectRun,
    selectSegment,
    saveSegmentEdit,
    promoteActiveRunToGroundTruth,
    reloadClips,
  };
}
