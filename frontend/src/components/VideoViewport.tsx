import { memo, useMemo } from 'react';
import type { VideoPlaybackController } from '../hooks/useVideoPlayback';
import { resolveClipVideoUrl, resolveEvidenceAssetUrl } from '../services/api-client';
import type {
  AnnotationRunPayload,
  ClipRecord,
  EvidenceFrameRef,
  SegmentLevel,
} from '../types/annotation-schema';
import {
  computeStepContext,
  findNearestEvidenceFrame,
  formatClockTime,
} from '../utils/time-lanes';

export interface VideoViewportProps {
  clip: ClipRecord;
  activeRun: AnnotationRunPayload | null;
  playback: VideoPlaybackController;
  navigationLevel: SegmentLevel;
  onChangeNavigationLevel: (level: SegmentLevel) => void;
  onSelectAndSeekSpan: (segmentId: string, startSeconds: number) => void;
}

/**
 * Video stage with sampled-frame PTS overlay, transport controls, and content-driven subtask/action stepper.
 */
function VideoViewportComponent({
  clip,
  activeRun,
  playback,
  navigationLevel,
  onChangeNavigationLevel,
  onSelectAndSeekSpan,
}: VideoViewportProps) {
  const mergedEvidencePool = useMemo<EvidenceFrameRef[]>(() => {
    if (clip.sampled_frames.length > 0) {
      return clip.sampled_frames;
    }
    if (!activeRun) {
      return [];
    }
    const byFrameIdx = new Map<number, EvidenceFrameRef>();
    for (const seg of [...activeRun.subtasks, ...activeRun.actions]) {
      for (const fr of seg.evidence_frames) {
        if (!byFrameIdx.has(fr.frame_index)) {
          byFrameIdx.set(fr.frame_index, fr);
        }
      }
    }
    return [...byFrameIdx.values()].sort((a, b) => a.time_s - b.time_s);
  }, [clip.sampled_frames, activeRun]);

  const nearestFrame = useMemo(
    () => findNearestEvidenceFrame(mergedEvidencePool, playback.currentTime),
    [mergedEvidencePool, playback.currentTime]
  );

  const stepCtx = useMemo(
    () =>
      computeStepContext(
        activeRun?.subtasks ?? [],
        activeRun?.actions ?? [],
        clip.duration_s,
        playback.currentTime,
        navigationLevel
      ),
    [activeRun, clip.duration_s, playback.currentTime, navigationLevel]
  );

  const handleStepPrevious = () => {
    if (stepCtx.previous) {
      onSelectAndSeekSpan(stepCtx.previous.id, stepCtx.previous.start_s);
    }
  };

  const handleStepNext = () => {
    if (stepCtx.next) {
      onSelectAndSeekSpan(stepCtx.next.id, stepCtx.next.start_s);
    }
  };

  const handleReplayCurrent = () => {
    if (stepCtx.replay) {
      onSelectAndSeekSpan(stepCtx.replay.id, stepCtx.replay.start_s);
      playback.replaySpanRange(stepCtx.replay.start_s, stepCtx.replay.end_s);
    }
  };

  const videoSrc = useMemo(() => resolveClipVideoUrl(clip), [clip]);
  const posterSrc = useMemo(
    () =>
      mergedEvidencePool.length > 0
        ? resolveEvidenceAssetUrl(mergedEvidencePool[0].image)
        : undefined,
    [mergedEvidencePool]
  );

  return (
    <div className="video-stage-block">
      <div className="media-toolbar">
        <span>
          {playback.showFrameOverlay ? 'SAMPLED FRAME' : 'FULL FRAME'} ·{' '}
          {clip.width} × {clip.height}
        </span>
        <div>
          <button
            type="button"
            className="text-button"
            disabled={!nearestFrame}
            onClick={playback.toggleFrameOverlay}
          >
            {playback.showFrameOverlay ? 'Return to video stream' : 'Show sampled frame'}
          </button>
        </div>
      </div>

      <div
        className="viewport"
        style={{ aspectRatio: `${clip.width} / ${clip.height}` }}
      >
        <video
          ref={playback.videoRef}
          src={videoSrc}
          poster={posterSrc}
          preload="metadata"
          playsInline
          onClick={playback.togglePlayPause}
          hidden={playback.showFrameOverlay && Boolean(nearestFrame)}
        />

        {playback.showFrameOverlay && nearestFrame && (
          <>
            <img
              src={resolveEvidenceAssetUrl(nearestFrame.image)}
              alt={`Sampled frame ${nearestFrame.frame_index} at ${nearestFrame.time_s.toFixed(2)}s`}
            />
            <div className="frame-time-banner">
              Frame f{String(nearestFrame.frame_index).padStart(6, '0')} ·{' '}
              {formatClockTime(nearestFrame.time_s)} (PTS {nearestFrame.source_pts_s.toFixed(3)}s)
            </div>
          </>
        )}

        {!playback.showFrameOverlay && (
          <button
            type="button"
            className={`video-overlay-play${playback.isPlaying ? ' is-playing' : ''}`}
            aria-label={playback.isPlaying ? 'Pause video' : 'Play video'}
            onClick={playback.togglePlayPause}
          >
            {playback.isPlaying ? '❚❚' : '▶'}
          </button>
        )}
      </div>

      <div className="controls">
        <button type="button" className="play-btn" onClick={playback.togglePlayPause}>
          {playback.isPlaying ? '❚❚ Pause' : '▶ Play'}
        </button>
        <button
          type="button"
          title="Step back 0.5 seconds"
          onClick={() => playback.nudgeBy(-0.5)}
        >
          −0.5s
        </button>
        <button
          type="button"
          title="Step forward 0.5 seconds"
          onClick={() => playback.nudgeBy(0.5)}
        >
          +0.5s
        </button>
        <span className="clock-readout">{formatClockTime(playback.currentTime)}</span>
        <span className="duration-readout">/ {formatClockTime(clip.duration_s)}</span>

        <label className="speed-label">
          Speed{' '}
          <select
            value={playback.playbackRate}
            onChange={(e) => playback.changePlaybackRate(Number(e.target.value))}
          >
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={1.5}>1.5×</option>
            <option value={2}>2×</option>
          </select>
        </label>
      </div>

      <input
        className="seek-slider"
        type="range"
        min={0}
        max={clip.duration_s}
        step={0.01}
        value={Math.min(clip.duration_s, playback.currentTime)}
        aria-label="Seek in video"
        onChange={(e) => playback.seekTo(Number(e.target.value))}
      />

      <div className="step-controls">
        <label>
          Navigate{' '}
          <select
            value={navigationLevel}
            onChange={(e) => onChangeNavigationLevel(e.target.value as SegmentLevel)}
          >
            <option value="subtask">Subtasks ({activeRun?.subtasks.length ?? 0})</option>
            <option value="action">Actions ({activeRun?.actions.length ?? 0})</option>
          </select>
        </label>
        <button
          type="button"
          disabled={!stepCtx.previous}
          onClick={handleStepPrevious}
        >
          ← Previous
        </button>
        <button
          type="button"
          disabled={!stepCtx.replay}
          onClick={handleReplayCurrent}
        >
          ↺ Replay
        </button>
        <button
          type="button"
          disabled={!stepCtx.next}
          onClick={handleStepNext}
        >
          Next →
        </button>
      </div>

      <p className="player-hint">
        Space to play/pause · ← → to move 0.5s · [ ] for previous/next selected span
      </p>

      {playback.mediaError && (
        <div className="media-status" role="status">
          {playback.mediaError}
        </div>
      )}
    </div>
  );
}

export const VideoViewport = memo(VideoViewportComponent);
export default VideoViewport;
