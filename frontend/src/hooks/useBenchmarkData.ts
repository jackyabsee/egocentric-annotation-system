import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchLiveClipBenchmark,
  fetchSavedBenchmarkSuites,
  fetchSceneGeneralizationReport,
} from '../services/api-client';
import type {
  BenchmarkSuiteReport,
  LabelMatchMode,
  SceneGeneralizationReport,
} from '../types/annotation-schema';

export type BenchmarkSourceMode = 'live' | 'saved';

export interface BenchmarkDataState {
  sourceMode: BenchmarkSourceMode;
  matchMode: LabelMatchMode;
  referenceRunId: string;
  selectedSuiteId: string;
  savedSuites: BenchmarkSuiteReport[];
  activeReport: BenchmarkSuiteReport | null;
  sceneReport: SceneGeneralizationReport | null;
  isLoading: boolean;
  errorMessage: string | null;
  setSourceMode: (mode: BenchmarkSourceMode) => void;
  setMatchMode: (mode: LabelMatchMode) => void;
  setReferenceRunId: (runId: string) => void;
  setSelectedSuiteId: (suiteId: string) => void;
  refreshBenchmarks: () => Promise<void>;
}

/**
 * Coordinate live per-clip quantitative evaluation, scene generalization, and persisted CLI suites.
 * @param clipId Active clip ID in the workbench
 * @param defaultReferenceRunId Initial Ground-Truth or reference run ID
 * @returns Benchmark dashboard state and control setters
 */
export function useBenchmarkData(
  clipId: string,
  defaultReferenceRunId: string
): BenchmarkDataState {
  const [sourceMode, setSourceMode] = useState<BenchmarkSourceMode>('live');
  const [matchMode, setMatchMode] = useState<LabelMatchMode>('verb_or_token');
  const [referenceRunId, setReferenceRunId] = useState<string>(defaultReferenceRunId);
  const [selectedSuiteId, setSelectedSuiteId] = useState<string>('');
  const [savedSuites, setSavedSuites] = useState<BenchmarkSuiteReport[]>([]);
  const [liveReport, setLiveReport] = useState<BenchmarkSuiteReport | null>(null);
  const [sceneReport, setSceneReport] = useState<SceneGeneralizationReport | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    setReferenceRunId(defaultReferenceRunId);
  }, [clipId, defaultReferenceRunId]);

  const refreshBenchmarks = useCallback(async () => {
    if (!clipId) {
      return;
    }
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const [suites, computedLive, computedScene] = await Promise.all([
        fetchSavedBenchmarkSuites(),
        fetchLiveClipBenchmark(clipId, matchMode, referenceRunId || undefined),
        fetchSceneGeneralizationReport(clipId, matchMode, referenceRunId || undefined),
      ]);
      setSavedSuites(suites);
      setLiveReport(computedLive);
      setSceneReport(computedScene);
      if (suites.length > 0) {
        setSelectedSuiteId((prev) => prev || suites[0].suite_id);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Failed to load benchmark metrics.'
      );
    } finally {
      setIsLoading(false);
    }
  }, [clipId, matchMode, referenceRunId]);

  useEffect(() => {
    void refreshBenchmarks();
  }, [refreshBenchmarks]);

  const activeReport = useMemo(() => {
    if (sourceMode === 'saved') {
      return (
        savedSuites.find((s) => s.suite_id === selectedSuiteId) ??
        savedSuites[0] ??
        liveReport
      );
    }
    return liveReport;
  }, [sourceMode, savedSuites, selectedSuiteId, liveReport]);

  return {
    sourceMode,
    matchMode,
    referenceRunId,
    selectedSuiteId,
    savedSuites,
    activeReport,
    sceneReport,
    isLoading,
    errorMessage,
    setSourceMode,
    setMatchMode,
    setReferenceRunId,
    setSelectedSuiteId,
    refreshBenchmarks,
  };
}
