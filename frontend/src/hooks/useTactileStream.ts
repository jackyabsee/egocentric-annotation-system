import { useCallback, useEffect, useMemo, useState } from 'react';
import { fetchClipTactileStream } from '../services/api-client';
import type { TactileFrameSample, TactileStreamRecord } from '../types/annotation-schema';

export interface TactileStreamHookState {
  stream: TactileStreamRecord | null;
  activeSample: TactileFrameSample | null;
  isLoading: boolean;
  errorMessage: string | null;
  reloadStream: () => Promise<void>;
}

/**
 * Locate the closest timestamped 2x11 tactile sample in O(log N) via binary search.
 * @param samples Chronologically ordered tactile samples
 * @param targetTime Current video playhead time in seconds
 * @returns Nearest TactileFrameSample or null if empty
 */
function findNearestTactileSample(
  samples: TactileFrameSample[],
  targetTime: number
): TactileFrameSample | null {
  if (samples.length === 0) {
    return null;
  }
  let lo = 0;
  let hi = samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].time_s < targetTime) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const prev = samples[Math.max(0, lo - 1)];
  const curr = samples[lo];
  return Math.abs(prev.time_s - targetTime) <= Math.abs(curr.time_s - targetTime)
    ? prev
    : curr;
}

/**
 * Single-responsibility custom Hook loading a clip's 2x11 tactile stream and tracking the active sample.
 * @param clipId Active video clip identifier
 * @param currentTime Current video playhead position in seconds
 * @returns Loaded TactileStreamRecord, synchronized active sample, loading state, and reload trigger
 */
export function useTactileStream(
  clipId: string | null,
  currentTime: number
): TactileStreamHookState {
  const [stream, setStream] = useState<TactileStreamRecord | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadStream = useCallback(async () => {
    if (!clipId) {
      setStream(null);
      return;
    }
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const record = await fetchClipTactileStream(clipId, 600);
      setStream(record);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to load tactile stream.');
    } finally {
      setIsLoading(false);
    }
  }, [clipId]);

  useEffect(() => {
    let cancelled = false;
    if (!clipId) {
      setStream(null);
      return () => {
        cancelled = true;
      };
    }
    setIsLoading(true);
    setErrorMessage(null);
    void fetchClipTactileStream(clipId, 600)
      .then((record) => {
        if (!cancelled) {
          setStream(record);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setErrorMessage(err instanceof Error ? err.message : 'Failed to load tactile stream.');
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [clipId]);

  const activeSample = useMemo<TactileFrameSample | null>(() => {
    if (!stream) {
      return null;
    }
    return findNearestTactileSample(stream.samples, currentTime);
  }, [stream, currentTime]);

  return {
    stream,
    activeSample,
    isLoading,
    errorMessage,
    reloadStream: loadStream,
  };
}
