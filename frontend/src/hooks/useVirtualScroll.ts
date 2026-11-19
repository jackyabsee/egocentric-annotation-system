import { type UIEvent, useCallback, useMemo, useState } from 'react';

export interface VirtualScrollWindow {
  startIndex: number;
  endIndex: number;
  topSpacerHeight: number;
  bottomSpacerHeight: number;
  onScroll: (event: UIEvent<HTMLDivElement>) => void;
}

/**
 * Compute visible row window and spacer heights for smooth virtual scrolling on dense runs.
 * @param totalItemCount Total filtered row count
 * @param rowHeightPx Fixed pixel height per row
 * @param viewportHeightPx Scroll container viewport height in pixels
 * @param overscanRows Extra buffer rows rendered above and below viewport
 * @returns Virtualized window bounds and scroll handler
 */
export function useVirtualScroll(
  totalItemCount: number,
  rowHeightPx: number,
  viewportHeightPx: number,
  overscanRows = 6
): VirtualScrollWindow {
  const [scrollTop, setScrollTop] = useState<number>(0);

  const onScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    setScrollTop(event.currentTarget.scrollTop);
  }, []);

  return useMemo(() => {
    if (totalItemCount === 0) {
      return {
        startIndex: 0,
        endIndex: 0,
        topSpacerHeight: 0,
        bottomSpacerHeight: 0,
        onScroll,
      };
    }

    const rawStart = Math.floor(scrollTop / rowHeightPx) - overscanRows;
    const startIndex = Math.max(0, Math.min(totalItemCount - 1, rawStart));
    const visibleCount = Math.ceil(viewportHeightPx / rowHeightPx) + overscanRows * 2;
    const endIndex = Math.min(totalItemCount, startIndex + visibleCount);

    const topSpacerHeight = startIndex * rowHeightPx;
    const bottomSpacerHeight = Math.max(0, (totalItemCount - endIndex) * rowHeightPx);

    return {
      startIndex,
      endIndex,
      topSpacerHeight,
      bottomSpacerHeight,
      onScroll,
    };
  }, [totalItemCount, rowHeightPx, viewportHeightPx, overscanRows, scrollTop, onScroll]);
}
