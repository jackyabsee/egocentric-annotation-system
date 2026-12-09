import { type RefObject, useCallback, useEffect, useRef, useState } from 'react';

export interface VideoPlaybackController {
  videoRef: RefObject<HTMLVideoElement>;
  currentTime: number;
  isPlaying: boolean;
  playbackRate: number;
  showFrameOverlay: boolean;
  mediaError: string | null;
  seekTo: (seconds: number) => void;
  nudgeBy: (deltaSeconds: number) => void;
  togglePlayPause: () => void;
  changePlaybackRate: (nextRate: number) => void;
  toggleFrameOverlay: () => void;
  setShowFrameOverlay: (visible: boolean) => void;
  replaySpanRange: (startSeconds: number, endSeconds: number) => void;
}

/**
 * Synchronize HTML5 video playback, scrubbing, span replay bounds, and frame-overlay toggle.
 * @param durationSeconds Total clip duration in seconds
 * @param clipKey Identifier triggering playback reset on clip change
 * @returns Video playback state and imperative transport controls
 */
export function useVideoPlayback(
  durationSeconds: number,
  clipKey: string
): VideoPlaybackController {
  const videoRef = useRef<HTMLVideoElement>(null);
  const replayStopAtRef = useRef<number | null>(null);

  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [showFrameOverlay, setShowFrameOverlay] = useState<boolean>(false);
  const [mediaError, setMediaError] = useState<string | null>(null);

  useEffect(() => {
    replayStopAtRef.current = null;
    setCurrentTime(0);
    setIsPlaying(false);
    setMediaError(null);
    const el = videoRef.current;
    if (el) {
      el.pause();
      el.currentTime = 0;
    }
  }, [clipKey]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el) {
      return undefined;
    }

    const handleTimeUpdate = () => {
      const nextTime = el.currentTime;
      setCurrentTime(nextTime);
      if (replayStopAtRef.current !== null && nextTime >= replayStopAtRef.current) {
        el.pause();
        replayStopAtRef.current = null;
      }
    };

    const handlePlay = () => {
      setIsPlaying(true);
      setShowFrameOverlay(false);
    };
    const handlePause = () => setIsPlaying(false);
    const handleEnded = () => {
      setIsPlaying(false);
      replayStopAtRef.current = null;
    };
    const handleError = () => {
      setIsPlaying(false);
      setMediaError(
        'Video stream unavailable or blocked by network; use "Sampled Frame" mode to inspect timestamped JPEGs.'
      );
    };

    el.addEventListener('timeupdate', handleTimeUpdate);
    el.addEventListener('play', handlePlay);
    el.addEventListener('pause', handlePause);
    el.addEventListener('ended', handleEnded);
    el.addEventListener('error', handleError);

    return () => {
      el.removeEventListener('timeupdate', handleTimeUpdate);
      el.removeEventListener('play', handlePlay);
      el.removeEventListener('pause', handlePause);
      el.removeEventListener('ended', handleEnded);
      el.removeEventListener('error', handleError);
    };
  }, [clipKey]);

  useEffect(() => {
    if (!isPlaying) {
      return undefined;
    }
    let rafId = 0;
    let lastSyncedTime = -1;

    const tick = () => {
      const el = videoRef.current;
      if (el && !el.paused && !el.ended) {
        const nextTime = el.currentTime;
        if (replayStopAtRef.current !== null && nextTime >= replayStopAtRef.current) {
          el.pause();
          replayStopAtRef.current = null;
          setCurrentTime(nextTime);
          return;
        }
        if (Math.abs(nextTime - lastSyncedTime) >= 0.033) {
          lastSyncedTime = nextTime;
          setCurrentTime(nextTime);
        }
        rafId = window.requestAnimationFrame(tick);
      }
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [isPlaying]);

  const seekTo = useCallback(
    (seconds: number) => {
      const clamped = Math.max(0, Math.min(durationSeconds || 0, seconds));
      replayStopAtRef.current = null;
      setCurrentTime(clamped);
      const el = videoRef.current;
      if (el && Number.isFinite(clamped)) {
        try {
          el.currentTime = clamped;
        } catch {
          // NOTE: Ignore DOMException if metadata has not finished loading yet.
        }
      }
    },
    [durationSeconds]
  );

  const nudgeBy = useCallback(
    (deltaSeconds: number) => {
      const baseTime = videoRef.current ? videoRef.current.currentTime : currentTime;
      seekTo(baseTime + deltaSeconds);
    },
    [currentTime, seekTo]
  );

  const togglePlayPause = useCallback(() => {
    const el = videoRef.current;
    if (!el) {
      return;
    }
    if (el.paused || el.ended) {
      replayStopAtRef.current = null;
      void el.play().catch(() => {
        setMediaError('Browser prevented playback or video source could not be decoded.');
      });
    } else {
      el.pause();
    }
  }, []);

  const changePlaybackRate = useCallback((nextRate: number) => {
    setPlaybackRate(nextRate);
    if (videoRef.current) {
      videoRef.current.playbackRate = nextRate;
    }
  }, []);

  const toggleFrameOverlay = useCallback(() => {
    setShowFrameOverlay((prev) => {
      const nextVisible = !prev;
      if (nextVisible && videoRef.current && !videoRef.current.paused) {
        videoRef.current.pause();
      }
      return nextVisible;
    });
  }, []);

  const replaySpanRange = useCallback(
    (startSeconds: number, endSeconds: number) => {
      const el = videoRef.current;
      seekTo(startSeconds);
      replayStopAtRef.current = endSeconds;
      setShowFrameOverlay(false);
      if (el) {
        void el.play().catch(() => {
          replayStopAtRef.current = null;
        });
      }
    },
    [seekTo]
  );

  return {
    videoRef,
    currentTime,
    isPlaying,
    playbackRate,
    showFrameOverlay,
    mediaError,
    seekTo,
    nudgeBy,
    togglePlayPause,
    changePlaybackRate,
    toggleFrameOverlay,
    setShowFrameOverlay,
    replaySpanRange,
  };
}
