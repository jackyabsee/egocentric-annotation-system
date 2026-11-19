import { useEffect } from 'react';

export interface KeyboardShortcutHandlers {
  onTogglePlay: () => void;
  onStepBackward: () => void;
  onStepForward: () => void;
  onPreviousSpan: () => void;
  onNextSpan: () => void;
}

/**
 * Bind TRS-compatible playback and span-stepping hotkeys outside editable form controls.
 * @param handlers Transport and span navigation callbacks
 * @param enabled Whether global keyboard shortcuts are active
 */
export function useKeyboardShortcuts(
  handlers: KeyboardShortcutHandlers,
  enabled = true
): void {
  useEffect(() => {
    if (!enabled) {
      return undefined;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) {
        return;
      }
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }

      if (event.code === 'Space') {
        event.preventDefault();
        handlers.onTogglePlay();
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        handlers.onStepBackward();
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        handlers.onStepForward();
      } else if (event.key === '[') {
        event.preventDefault();
        handlers.onPreviousSpan();
      } else if (event.key === ']') {
        event.preventDefault();
        handlers.onNextSpan();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [enabled, handlers]);
}
