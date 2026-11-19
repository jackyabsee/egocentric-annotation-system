"""Six-rule TRS ego-atlas v0.3.0 invariant validator and linked-boundary HITL editor."""

from __future__ import annotations

from datetime import datetime, timezone
import math

from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    EgoAtlasClipSchema,
    EvidenceFrameRef,
    SampledFrameMeta,
    SegmentEditRequest,
    SegmentRevisionEntry,
    SegmentRevisionSnapshot,
    SegmentSpan,
)

BOUNDARY_TOLERANCE_SECONDS = 1e-7
VALID_REVIEW_STATUSES = {"pending", "accepted", "needs_changes"}


class ClipValidatorService:
    """Enforces ego-atlas v0.3.0 mathematical invariants for content-driven spans."""

    @staticmethod
    def findNearestFrame(
        frames: list[SampledFrameMeta] | list[EvidenceFrameRef],
        timeSeconds: float,
    ) -> EvidenceFrameRef | None:
        """Locate the closest timestamped evidence frame in O(log N) via binary search."""
        if not frames:
            return None
        lowIndex = 0
        highIndex = len(frames) - 1
        while lowIndex < highIndex:
            midIndex = (lowIndex + highIndex) // 2
            if frames[midIndex].timeSeconds < timeSeconds:
                lowIndex = midIndex + 1
            else:
                highIndex = midIndex

        earlierFrame = frames[max(0, lowIndex - 1)]
        candidateFrame = frames[lowIndex]
        selected = (
            earlierFrame
            if abs(earlierFrame.timeSeconds - timeSeconds)
            <= abs(candidateFrame.timeSeconds - timeSeconds)
            else candidateFrame
        )
        return EvidenceFrameRef(
            frameIndex=selected.frameIndex,
            timeSeconds=selected.timeSeconds,
            sourcePtsSeconds=selected.sourcePtsSeconds,
            imagePath=selected.imagePath,
        )

    @classmethod
    def validateSegments(
        cls,
        durationSeconds: float,
        objects: list[ClipObjectItem],
        subtasks: list[SegmentSpan],
        actions: list[SegmentSpan],
    ) -> list[str]:
        """Validate all 6 TRS mathematical invariants across subtasks and actions."""
        errors: list[str] = []
        allSegments = [*subtasks, *actions]
        seenIds: set[str] = set()
        validObjectIds = {obj.objectId for obj in objects}
        subtaskMap = {sub.segmentId: sub for sub in subtasks}

        for seg in allSegments:
            if seg.segmentId in seenIds:
                errors.append(f"Duplicate ID: {seg.segmentId}")
            seenIds.add(seg.segmentId)

            if not seg.label.strip():
                errors.append(f"{seg.segmentId}: label is empty.")

            if (
                not math.isfinite(seg.startSeconds)
                or not math.isfinite(seg.endSeconds)
                or seg.startSeconds < 0.0
                or seg.endSeconds > durationSeconds + BOUNDARY_TOLERANCE_SECONDS
                or seg.startSeconds >= seg.endSeconds
            ):
                errors.append(f"{seg.segmentId}: start must precede end within the video.")

            if seg.reviewStatus not in VALID_REVIEW_STATUSES:
                errors.append(f"{seg.segmentId}: invalid review status.")

            if any(objId not in validObjectIds for objId in seg.objectIds):
                errors.append(f"{seg.segmentId}: unknown object ID.")

            for boundaryName, boundaryObj, targetTime in (
                ("start_boundary", seg.startBoundary, seg.startSeconds),
                ("end_boundary", seg.endBoundary, seg.endSeconds),
            ):
                minBound, maxBound = boundaryObj.rangeSeconds
                if (
                    abs(boundaryObj.estimateSeconds - targetTime) > BOUNDARY_TOLERANCE_SECONDS
                    or minBound > targetTime + BOUNDARY_TOLERANCE_SECONDS
                    or maxBound < targetTime - BOUNDARY_TOLERANCE_SECONDS
                    or minBound < -BOUNDARY_TOLERANCE_SECONDS
                    or maxBound > durationSeconds + BOUNDARY_TOLERANCE_SECONDS
                ):
                    errors.append(f"{seg.segmentId}: invalid {boundaryName}.")

            if seg.level == "action":
                parentSubtask = subtaskMap.get(seg.parentId or "")
                if (
                    parentSubtask is None
                    or seg.startSeconds < parentSubtask.startSeconds - BOUNDARY_TOLERANCE_SECONDS
                    or seg.endSeconds > parentSubtask.endSeconds + BOUNDARY_TOLERANCE_SECONDS
                ):
                    errors.append(
                        f"{seg.segmentId}: action must remain within its parent subtask."
                    )

        sortedSubtasks = sorted(subtasks, key=lambda item: item.startSeconds)
        runningEnd = 0.0
        for sub in sortedSubtasks:
            if abs(sub.startSeconds - runningEnd) > BOUNDARY_TOLERANCE_SECONDS:
                errors.append(
                    f"{sub.segmentId}: subtasks must cover the clip without gaps or overlaps."
                )
            runningEnd = sub.endSeconds

        if abs(runningEnd - durationSeconds) > BOUNDARY_TOLERANCE_SECONDS:
            errors.append("Subtasks must cover the complete clip.")

        return errors

    @classmethod
    def validateEgoAtlasClip(cls, clip: EgoAtlasClipSchema) -> list[str]:
        """Validate a raw ego-atlas v0.3.0 clip structure."""
        return cls.validateSegments(
            durationSeconds=clip.durationSeconds,
            objects=clip.objects,
            subtasks=clip.subtasks,
            actions=clip.actions,
        )

    @classmethod
    def validateRunAgainstClip(
        cls,
        run: AnnotationRunPayload,
        durationSeconds: float,
    ) -> list[str]:
        """Validate a multi-run AnnotationRunPayload against its parent video duration."""
        return cls.validateSegments(
            durationSeconds=durationSeconds,
            objects=run.objects,
            subtasks=run.subtasks,
            actions=run.actions,
        )

    @classmethod
    def editSegmentWithLinkedPartition(
        cls,
        run: AnnotationRunPayload,
        durationSeconds: float,
        segmentId: str,
        editPatch: SegmentEditRequest,
        sampledFrames: list[SampledFrameMeta],
        author: str = "user_review",
    ) -> AnnotationRunPayload:
        """Apply a HITL edit while keeping adjacent subtask boundaries coupled and valid."""
        updatedRun = run.model_copy(deep=True)
        nowIso = datetime.now(timezone.utc).isoformat()

        subtaskIndices = {s.segmentId: idx for idx, s in enumerate(updatedRun.subtasks)}
        actionIndices = {a.segmentId: idx for idx, a in enumerate(updatedRun.actions)}

        if segmentId in actionIndices:
            target = updatedRun.actions[actionIndices[segmentId]]
            cls._applySingleSpanPatch(
                segment=target,
                newLabel=editPatch.label.strip(),
                newStart=editPatch.startSeconds,
                newEnd=editPatch.endSeconds,
                reviewStatus=editPatch.reviewStatus,
                reviewNote=editPatch.reviewNote.strip(),
                durationSeconds=durationSeconds,
                sampledFrames=sampledFrames,
                editedAt=nowIso,
                author=author,
            )
        elif segmentId in subtaskIndices:
            sortedOrder = sorted(
                range(len(updatedRun.subtasks)),
                key=lambda idx: updatedRun.subtasks[idx].startSeconds,
            )
            posInSorted = sortedOrder.index(subtaskIndices[segmentId])
            target = updatedRun.subtasks[subtaskIndices[segmentId]]
            oldStart = target.startSeconds
            oldEnd = target.endSeconds

            # NOTE: First subtask must stay pinned at 0.0 and last subtask at durationSeconds
            # unless an adjacent neighbor exists to absorb the coupled boundary shift.
            if posInSorted == 0 and abs(editPatch.startSeconds - 0.0) > BOUNDARY_TOLERANCE_SECONDS:
                raise ValueError("First subtask start_s must remain anchored at 0.0s.")
            if (
                posInSorted == len(sortedOrder) - 1
                and abs(editPatch.endSeconds - durationSeconds) > BOUNDARY_TOLERANCE_SECONDS
            ):
                raise ValueError("Final subtask end_s must remain anchored at clip duration.")

            if abs(editPatch.startSeconds - oldStart) > BOUNDARY_TOLERANCE_SECONDS and posInSorted > 0:
                prevSubtask = updatedRun.subtasks[sortedOrder[posInSorted - 1]]
                cls._applySingleSpanPatch(
                    segment=prevSubtask,
                    newLabel=prevSubtask.label,
                    newStart=prevSubtask.startSeconds,
                    newEnd=editPatch.startSeconds,
                    reviewStatus=prevSubtask.reviewStatus,
                    reviewNote=prevSubtask.reviewNote,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    editedAt=nowIso,
                    author=author,
                )

            if (
                abs(editPatch.endSeconds - oldEnd) > BOUNDARY_TOLERANCE_SECONDS
                and posInSorted < len(sortedOrder) - 1
            ):
                nextSubtask = updatedRun.subtasks[sortedOrder[posInSorted + 1]]
                cls._applySingleSpanPatch(
                    segment=nextSubtask,
                    newLabel=nextSubtask.label,
                    newStart=editPatch.endSeconds,
                    newEnd=nextSubtask.endSeconds,
                    reviewStatus=nextSubtask.reviewStatus,
                    reviewNote=nextSubtask.reviewNote,
                    durationSeconds=durationSeconds,
                    sampledFrames=sampledFrames,
                    editedAt=nowIso,
                    author=author,
                )

            cls._applySingleSpanPatch(
                segment=target,
                newLabel=editPatch.label.strip(),
                newStart=editPatch.startSeconds,
                newEnd=editPatch.endSeconds,
                reviewStatus=editPatch.reviewStatus,
                reviewNote=editPatch.reviewNote.strip(),
                durationSeconds=durationSeconds,
                sampledFrames=sampledFrames,
                editedAt=nowIso,
                author=author,
            )
        else:
            raise KeyError(f"Unknown segment ID: {segmentId}")

        validationErrors = cls.validateRunAgainstClip(updatedRun, durationSeconds)
        if validationErrors:
            raise ValueError("\n".join(validationErrors))

        return updatedRun

    @classmethod
    def _applySingleSpanPatch(
        cls,
        segment: SegmentSpan,
        newLabel: str,
        newStart: float,
        newEnd: float,
        reviewStatus: str,
        reviewNote: str,
        durationSeconds: float,
        sampledFrames: list[SampledFrameMeta],
        editedAt: str,
        author: str,
    ) -> None:
        """Mutate one SegmentSpan in-place, updating boundaries, evidence, and revision log."""
        previousSnapshot = SegmentRevisionSnapshot(
            label=segment.label,
            startSeconds=segment.startSeconds,
            endSeconds=segment.endSeconds,
            reviewStatus=segment.reviewStatus,
            reviewNote=segment.reviewNote,
        )
        timingChanged = (
            abs(segment.startSeconds - newStart) > BOUNDARY_TOLERANCE_SECONDS
            or abs(segment.endSeconds - newEnd) > BOUNDARY_TOLERANCE_SECONDS
        )

        segment.label = newLabel
        segment.startSeconds = newStart
        segment.endSeconds = newEnd
        segment.reviewStatus = reviewStatus  # type: ignore[assignment]
        segment.reviewNote = reviewNote

        for attrName, targetTime in (
            ("startBoundary", newStart),
            ("endBoundary", newEnd),
        ):
            boundary: BoundaryEstimate = getattr(segment, attrName)
            if abs(boundary.estimateSeconds - targetTime) > BOUNDARY_TOLERANCE_SECONDS:
                oldMin, oldMax = boundary.rangeSeconds
                isEdge = (
                    abs(targetTime) <= BOUNDARY_TOLERANCE_SECONDS
                    or abs(targetTime - durationSeconds) <= BOUNDARY_TOLERANCE_SECONDS
                )
                setattr(
                    segment,
                    attrName,
                    boundary.model_copy(
                        update={
                            "estimateSeconds": targetTime,
                            "rangeSeconds": (min(oldMin, targetTime), max(oldMax, targetTime)),
                            "basis": "user_edit_preserving_or_widening_original_range",
                            "clipEdge": isEdge,
                        }
                    ),
                )

        if timingChanged and sampledFrames:
            usable = [
                fr
                for fr in sampledFrames
                if newStart <= fr.timeSeconds < newEnd
            ]
            if usable:
                chosenIndices = list(dict.fromkeys([0, len(usable) // 2, len(usable) - 1]))
                supportRefs = [
                    EvidenceFrameRef(
                        frameIndex=usable[idx].frameIndex,
                        timeSeconds=usable[idx].timeSeconds,
                        sourcePtsSeconds=usable[idx].sourcePtsSeconds,
                        imagePath=usable[idx].imagePath,
                    )
                    for idx in chosenIndices
                ]
            else:
                nearest = cls.findNearestFrame(sampledFrames, 0.5 * (newStart + newEnd))
                supportRefs = [nearest] if nearest is not None else []

            segment.evidenceFrames = supportRefs
            segment.evidenceDescription = (
                "Evidence reselected for the edited interval. Nearest context may fall "
                "outside a short span; inspect the video before accepting the timing."
            )

        segment.revisions.append(
            SegmentRevisionEntry(
                editedAt=editedAt,
                author=author,
                previous=previousSnapshot,
            )
        )
