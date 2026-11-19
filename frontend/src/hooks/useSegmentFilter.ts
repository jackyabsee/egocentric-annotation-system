import { useMemo, useState } from 'react';
import type {
  AnnotationRunPayload,
  ReviewStatus,
  SegmentLevel,
  SegmentSpan,
} from '../types/annotation-schema';

export type LevelFilterOption = 'all' | SegmentLevel;
export type StatusFilterOption = 'all' | ReviewStatus;

export interface SegmentFilterState {
  levelFilter: LevelFilterOption;
  statusFilter: StatusFilterOption;
  searchQuery: string;
  filteredSegments: SegmentSpan[];
  setLevelFilter: (nextLevel: LevelFilterOption) => void;
  setStatusFilter: (nextStatus: StatusFilterOption) => void;
  setSearchQuery: (nextQuery: string) => void;
}

/**
 * Filter and chronologically sort subtasks and actions for the virtualized annotation ledger.
 * @param run Active AnnotationRunPayload or null
 * @returns Filter controls and memoized matching SegmentSpan list
 */
export function useSegmentFilter(run: AnnotationRunPayload | null): SegmentFilterState {
  const [levelFilter, setLevelFilter] = useState<LevelFilterOption>('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilterOption>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');

  const filteredSegments = useMemo(() => {
    if (!run) {
      return [];
    }
    const normalizedQuery = searchQuery.trim().toLowerCase();
    const combined = [...run.subtasks, ...run.actions];

    return combined
      .filter((seg) => {
        if (levelFilter !== 'all' && seg.level !== levelFilter) {
          return false;
        }
        if (statusFilter !== 'all' && seg.review_status !== statusFilter) {
          return false;
        }
        if (!normalizedQuery) {
          return true;
        }
        const searchableText = [
          seg.id,
          seg.label,
          seg.verb ?? '',
          seg.hands,
          seg.object_ids.join(' '),
          seg.review_note,
        ]
          .join(' ')
          .toLowerCase();
        return searchableText.includes(normalizedQuery);
      })
      .sort((left, right) => {
        if (Math.abs(left.start_s - right.start_s) > 1e-6) {
          return left.start_s - right.start_s;
        }
        return left.level === 'subtask' ? -1 : 1;
      });
  }, [run, levelFilter, statusFilter, searchQuery]);

  return {
    levelFilter,
    statusFilter,
    searchQuery,
    filteredSegments,
    setLevelFilter,
    setStatusFilter,
    setSearchQuery,
  };
}
