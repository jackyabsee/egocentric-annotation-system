import { Suspense, lazy, useCallback, useMemo, useState } from 'react';
import ClipSidebar from './components/ClipSidebar';
import MultiLaneTimeline from './components/MultiLaneTimeline';
import NowPlayingCard from './components/NowPlayingCard';
import SegmentInspector from './components/SegmentInspector';
import TopToolbar from './components/TopToolbar';
import VideoViewport from './components/VideoViewport';
import VirtualSegmentLedger from './components/VirtualSegmentLedger';
import { useKeyboardShortcuts } from './hooks/useKeyboardShortcuts';
import { useVideoPlayback } from './hooks/useVideoPlayback';
import { useWorkbenchData } from './hooks/useWorkbenchData';
import { IS_STATIC_DEMO } from './services/api-client';
import type {
  EvidenceFrameRef,
  SegmentLevel,
  SegmentSpan,
  WorkbenchTab,
} from './types/annotation-schema';

// Lazy-load secondary analytical views per frontend performance architecture rules.
const RunComparisonPanel = lazy(() => import('./components/RunComparisonPanel'));
const ContactSheetGallery = lazy(() => import('./components/ContactSheetGallery'));
const TactileGlovePanel = lazy(() => import('./components/TactileGlovePanel'));
const BenchmarkDashboard = lazy(() => import('./components/BenchmarkDashboard'));

/**
 * Root application component coordinating Review Workbench, Multi-Run Comparison, and Contact-Sheet Gallery.
 */
export function App() {
  const workbench = useWorkbenchData();
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('review');
  const [navigationLevel, setNavigationLevel] = useState<SegmentLevel>('subtask');

  const playback = useVideoPlayback(
    workbench.activeClip?.duration_s ?? 0,
    workbench.selectedClipId
  );

  const orderedActiveSegments = useMemo<SegmentSpan[]>(() => {
    if (!workbench.activeRun) {
      return [];
    }
    return [...workbench.activeRun.subtasks, ...workbench.activeRun.actions].sort(
      (a, b) => a.start_s - b.start_s || (a.level === 'subtask' ? -1 : 1)
    );
  }, [workbench.activeRun]);

  const handleSelectAndSeekSpan = useCallback(
    (segmentId: string, startSeconds: number) => {
      workbench.selectSegment(segmentId);
      playback.seekTo(startSeconds);
    },
    [workbench, playback]
  );

  const handleSelectSegmentObj = useCallback(
    (segment: SegmentSpan) => {
      workbench.selectSegment(segment.id);
      playback.seekTo(segment.start_s);
    },
    [workbench, playback]
  );

  // Inspecting an active span from NowPlayingCard opens it in the right-hand inspector
  // without snapping the playhead back to start_s when already inside the span.
  const handleInspectLiveSegment = useCallback(
    (segment: SegmentSpan) => {
      workbench.selectSegment(segment.id);
      if (
        playback.currentTime < segment.start_s ||
        playback.currentTime >= segment.end_s
      ) {
        playback.seekTo(segment.start_s);
      }
    },
    [workbench, playback]
  );

  const handleStepSelectedSpan = useCallback(
    (delta: -1 | 1) => {
      if (orderedActiveSegments.length === 0) {
        return;
      }
      const curIdx = orderedActiveSegments.findIndex(
        (s) => s.id === workbench.selectedSegmentId
      );
      const nextIdx = Math.max(
        0,
        Math.min(orderedActiveSegments.length - 1, (curIdx === -1 ? 0 : curIdx) + delta)
      );
      const nextSeg = orderedActiveSegments[nextIdx];
      handleSelectSegmentObj(nextSeg);
    },
    [orderedActiveSegments, workbench.selectedSegmentId, handleSelectSegmentObj]
  );

  const shortcutHandlers = useMemo(
    () => ({
      onTogglePlay: playback.togglePlayPause,
      onStepBackward: () => playback.nudgeBy(-0.5),
      onStepForward: () => playback.nudgeBy(0.5),
      onPreviousSpan: () => handleStepSelectedSpan(-1),
      onNextSpan: () => handleStepSelectedSpan(1),
    }),
    [playback, handleStepSelectedSpan]
  );

  useKeyboardShortcuts(shortcutHandlers, activeTab === 'review');

  const handleJumpToFrame = useCallback(
    (frame: EvidenceFrameRef) => {
      playback.seekTo(frame.time_s);
      playback.setShowFrameOverlay(true);
      setActiveTab('review');
    },
    [playback]
  );

  const handleActivateRunAndSegment = useCallback(
    (runId: string, segment: SegmentSpan) => {
      workbench.selectRun(runId);
      workbench.selectSegment(segment.id);
      playback.seekTo(segment.start_s);
      setActiveTab('review');
    },
    [workbench, playback]
  );

  const handleInspectClipAndRun = useCallback(
    (clipId: string, runId: string) => {
      if (!workbench.clips.some((c) => c.id === clipId)) {
        return;
      }
      if (clipId !== workbench.selectedClipId) {
        workbench.selectClip(clipId);
      }
      workbench.selectRun(runId);
      setActiveTab('review');
    },
    [workbench]
  );

  if (workbench.isLoading) {
    return (
      <div className="status-banner" role="status">
        <h2>Loading Egocentric Annotation Workbench…</h2>
        <p className="muted">
          {IS_STATIC_DEMO
            ? 'Loading curated online showcase dataset (6 clips & 7 benchmark suites).'
            : 'Connecting to FastAPI backend and SQLite multi-run store.'}
        </p>
      </div>
    );
  }

  if (workbench.loadError || !workbench.activeClip) {
    return (
      <div className="status-banner" role="alert">
        <h2>Unable to Load Clips</h2>
        <p className="muted">
          {workbench.loadError ?? 'No ingested clips found in database.'}
        </p>
        <button type="button" onClick={() => void workbench.reloadClips()}>
          Retry Connection
        </button>
      </div>
    );
  }

  return (
    <>
      <ClipSidebar
        clips={workbench.clips}
        selectedClipId={workbench.selectedClipId}
        onSelectClip={workbench.selectClip}
      />

      <main className="workbench-main">
        <TopToolbar
          clip={workbench.activeClip}
          activeRun={workbench.activeRun}
          activeTab={activeTab}
          onSelectRun={workbench.selectRun}
          onSelectTab={setActiveTab}
          onPromoteGroundTruth={workbench.promoteActiveRunToGroundTruth}
        />

        {activeTab === 'review' && (
          <>
            <div className="workspace">
              <section className="media-panel" aria-label="Video and timeline">
                <VideoViewport
                  clip={workbench.activeClip}
                  activeRun={workbench.activeRun}
                  playback={playback}
                  navigationLevel={navigationLevel}
                  onChangeNavigationLevel={setNavigationLevel}
                  onSelectAndSeekSpan={handleSelectAndSeekSpan}
                />

                <NowPlayingCard
                  clipDurationSeconds={workbench.activeClip.duration_s}
                  navigationLevel={navigationLevel}
                  activeRun={workbench.activeRun}
                  currentTime={playback.currentTime}
                  onInspectSegment={handleInspectLiveSegment}
                />

                <MultiLaneTimeline
                  clip={workbench.activeClip}
                  activeRun={workbench.activeRun}
                  selectedSegmentId={workbench.selectedSegmentId}
                  currentTime={playback.currentTime}
                  isPlaying={playback.isPlaying}
                  onSelectSegment={handleSelectSegmentObj}
                  onSeekToTime={playback.seekTo}
                />
              </section>

              <SegmentInspector
                clipDurationSeconds={workbench.activeClip.duration_s}
                activeRun={workbench.activeRun}
                selectedSegment={workbench.selectedSegment}
                onSaveEdit={workbench.saveSegmentEdit}
                onJumpToFrame={handleJumpToFrame}
              />
            </div>

            <VirtualSegmentLedger
              activeRun={workbench.activeRun}
              selectedSegmentId={workbench.selectedSegmentId}
              currentTime={playback.currentTime}
              onSelectSegment={handleSelectSegmentObj}
            />
          </>
        )}

        {activeTab === 'compare' && (
          <Suspense
            fallback={
              <div className="status-banner">Loading Multi-Run Comparison View…</div>
            }
          >
            <RunComparisonPanel
              clip={workbench.activeClip}
              currentTime={playback.currentTime}
              onSeekToTime={playback.seekTo}
              onActivateRunAndSegment={handleActivateRunAndSegment}
            />
          </Suspense>
        )}

        {activeTab === 'sheets' && (
          <Suspense
            fallback={
              <div className="status-banner">Loading Contact-Sheet Gallery…</div>
            }
          >
            <ContactSheetGallery
              clip={workbench.activeClip}
              activeRun={workbench.activeRun}
              onJumpToTileFrame={handleJumpToFrame}
            />
          </Suspense>
        )}

        {activeTab === 'tactile' && (
          <Suspense
            fallback={
              <div className="status-banner">
                Loading Visuo-Tactile 2×11 Glove Inspector…
              </div>
            }
          >
            <TactileGlovePanel
              clip={workbench.activeClip}
              currentTime={playback.currentTime}
              onSeekToTime={playback.seekTo}
            />
          </Suspense>
        )}

        {activeTab === 'benchmarks' && (
          <Suspense
            fallback={
              <div className="status-banner">Loading Quantitative Benchmark Dashboard…</div>
            }
          >
            <BenchmarkDashboard
              clip={workbench.activeClip}
              onInspectClipAndRun={handleInspectClipAndRun}
            />
          </Suspense>
        )}
      </main>
    </>
  );
}

export default App;
