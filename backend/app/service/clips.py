"""Service orchestrating multi-run clip management, HITL review, and TRS export."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
from uuid import uuid4

from app.repository.storage import ClipRepository
from app.schema.annotations import (
    AnnotationRunPayload,
    ClipRecord,
    EgoAtlasClipSchema,
    EgoAtlasDatasetSchema,
    RunCostTelemetry,
    SampledFrameMeta,
    SegmentEditRequest,
)
from app.service.validator import ClipValidatorService

logger = logging.getLogger(__name__)


class ClipManagementService:
    """Business-logic coordinator for viewing, HITL editing, and exporting runs."""

    def __init__(self, repository: ClipRepository) -> None:
        """Initialize service with a ClipRepository dependency."""
        self.repository = repository

    def listClips(self) -> list[ClipRecord]:
        """List all ingested clips and their side-by-side annotation runs."""
        return self.repository.listAllClips()

    def getClipOrRaise(self, clipId: str) -> ClipRecord:
        """Retrieve a clip by ID or raise KeyError if absent."""
        clip = self.repository.getClipById(clipId)
        if clip is None:
            raise KeyError(f"Clip not found: {clipId}")
        return clip

    def resolveLocalVideoPath(self, clipId: str) -> Path:
        """Return the resolved local MP4 path for a clip if stored on local disk."""
        clip = self.getClipOrRaise(clipId)
        if clip.sourceUri.startswith(("http://", "https://")):
            raise FileNotFoundError(
                f"Clip '{clipId}' uses remote media stream '{clip.sourceUri}'."
            )
        candidatePath = Path(clip.sourceUri)
        if not candidatePath.is_file():
            raise FileNotFoundError(
                f"Local video file for clip '{clipId}' does not exist at '{candidatePath}'."
            )
        return candidatePath.resolve()

    def registerRun(
        self,
        clipId: str,
        runPayload: AnnotationRunPayload,
    ) -> AnnotationRunPayload:
        """Validate all 6 invariants on a new or updated run before persisting it."""
        clip = self.getClipOrRaise(clipId)
        if runPayload.clipId != clipId:
            raise ValueError(
                f"Run clipId ({runPayload.clipId}) does not match target clip ({clipId})."
            )
        errors = ClipValidatorService.validateRunAgainstClip(
            run=runPayload,
            durationSeconds=clip.durationSeconds,
        )
        if errors:
            raise ValueError("Annotation run failed validation:\n" + "\n".join(errors))
        return self.repository.saveAnnotationRun(runPayload)

    def editRunSegment(
        self,
        clipId: str,
        runId: str,
        segmentId: str,
        editRequest: SegmentEditRequest,
    ) -> AnnotationRunPayload:
        """Apply a validated HITL edit (with linked subtask boundaries) and persist."""
        clip = self.getClipOrRaise(clipId)
        existingRun = self.repository.getAnnotationRun(clipId, runId)
        if existingRun is None:
            raise KeyError(f"Annotation run {runId} not found under clip {clipId}")

        updatedRun = ClipValidatorService.editSegmentWithLinkedPartition(
            run=existingRun,
            durationSeconds=clip.durationSeconds,
            segmentId=segmentId,
            editPatch=editRequest,
            sampledFrames=clip.sampledFrames,
        )
        return self.repository.saveAnnotationRun(updatedRun)

    def promoteGroundTruth(self, clipId: str, runId: str) -> AnnotationRunPayload:
        """Designate a human-verified annotation run as the clip's Ground Truth."""
        self.getClipOrRaise(clipId)
        promoted = self.repository.markRunAsGroundTruth(clipId, runId)
        if promoted is None:
            raise KeyError(f"Annotation run {runId} not found under clip {clipId}")
        return promoted

    def importEgoAtlasDataset(
        self,
        annotationsJsonPath: Path,
        evidenceMap: dict[str, list[SampledFrameMeta]] | None = None,
        runName: str = "trs-reference-v0.3.0",
        markGroundTruth: bool = True,
    ) -> list[ClipRecord]:
        """Import an ego-atlas v0.3.0 annotations.json bundle into multi-run storage."""
        rawData = json.loads(annotationsJsonPath.read_text(encoding="utf-8"))
        dataset = EgoAtlasDatasetSchema.model_validate(rawData)
        importedClips: list[ClipRecord] = []
        nowIso = datetime.now(timezone.utc).isoformat()

        for trsClip in dataset.clips:
            errors = ClipValidatorService.validateEgoAtlasClip(trsClip)
            if errors:
                raise ValueError(
                    f"Clip {trsClip.clipId} failed TRS invariant check:\n"
                    + "\n".join(errors)
                )

            framesForClip = (evidenceMap or {}).get(trsClip.clipId, [])
            clipRecord = ClipRecord(
                clipId=trsClip.clipId,
                title=trsClip.title,
                sourceUri=trsClip.sourceUri,
                sha256=trsClip.sha256,
                durationSeconds=trsClip.durationSeconds,
                width=trsClip.width,
                height=trsClip.height,
                fpsFraction=trsClip.fpsFraction,
                decodedFrameCount=trsClip.decodedFrameCount,
                audioStreamCount=trsClip.audioStreamCount,
                sourceStartPtsSeconds=trsClip.sourceStartPtsSeconds,
                playbackTimeOffsetSeconds=trsClip.playbackTimeOffsetSeconds,
                frameIntervalMinSeconds=trsClip.frameIntervalMinSeconds,
                frameIntervalMaxSeconds=trsClip.frameIntervalMaxSeconds,
                nonincreasingPtsCount=trsClip.nonincreasingPtsCount,
                credit=trsClip.credit,
                sampling=trsClip.sampling,
                sampledFrames=framesForClip,
                contactSheets=[],
                runs=[],
            )
            self.repository.upsertClip(clipRecord)

            existingAfterUpsert = self.getClipOrRaise(trsClip.clipId)
            hasOtherGroundTruth = any(
                r.isGroundTruth and r.runName != runName for r in existingAfterUpsert.runs
            )
            shouldMarkGt = markGroundTruth and not hasOtherGroundTruth

            runPayload = AnnotationRunPayload(
                runId=f"{trsClip.clipId}--{runName}--{uuid4().hex[:8]}",
                clipId=trsClip.clipId,
                runName=runName,
                isGroundTruth=shouldMarkGt,
                title=trsClip.title,
                observedActivity=trsClip.observedActivity,
                inferredGoal=trsClip.inferredGoal,
                assignedInstruction=trsClip.assignedInstruction,
                visibleOutcome=trsClip.visibleOutcome,
                taskSuccess=trsClip.taskSuccess,
                unknowns=trsClip.unknowns,
                objects=trsClip.objects,
                subtasks=trsClip.subtasks,
                actions=trsClip.actions,
                telemetry=RunCostTelemetry(
                    paradigm="trs-import",
                    modelName="ego-atlas-assistant-visual-review",
                    granularityMode="content-driven",
                    resolutionTier="native",
                    usedContactSheet=False,
                    tactileMode="none",
                    imageInputCount=trsClip.sampling.uniqueFramesVisuallyReviewed,
                ),
                createdAt=nowIso,
            )
            savedRun = self.repository.saveAnnotationRun(runPayload)
            if shouldMarkGt:
                self.repository.markRunAsGroundTruth(trsClip.clipId, savedRun.runId)
            reloaded = self.getClipOrRaise(trsClip.clipId)
            importedClips.append(reloaded)

        logger.info(
            "Imported %d clips from %s under run name '%s'",
            len(importedClips),
            annotationsJsonPath,
            runName,
        )
        return importedClips

    def exportRunAsEgoAtlasClip(
        self,
        clipId: str,
        runId: str,
    ) -> dict[str, object]:
        """Export one AnnotationRun in lossless ego-atlas v0.3.0 JSON format."""
        clip = self.getClipOrRaise(clipId)
        run = self.repository.getAnnotationRun(clipId, runId)
        if run is None:
            raise KeyError(f"Annotation run {runId} not found under clip {clipId}")

        exportedClip = EgoAtlasClipSchema(
            clipId=clip.clipId,
            sourceUri=clip.sourceUri,
            sha256=clip.sha256,
            durationSeconds=clip.durationSeconds,
            width=clip.width,
            height=clip.height,
            fpsFraction=clip.fpsFraction,
            decodedFrameCount=clip.decodedFrameCount,
            audioStreamCount=clip.audioStreamCount,
            sourceStartPtsSeconds=clip.sourceStartPtsSeconds,
            playbackTimeOffsetSeconds=clip.playbackTimeOffsetSeconds,
            frameIntervalMinSeconds=clip.frameIntervalMinSeconds,
            frameIntervalMaxSeconds=clip.frameIntervalMaxSeconds,
            nonincreasingPtsCount=clip.nonincreasingPtsCount,
            title=run.title,
            observedActivity=run.observedActivity,
            inferredGoal=run.inferredGoal,
            assignedInstruction=run.assignedInstruction,
            visibleOutcome=run.visibleOutcome,
            taskSuccess=run.taskSuccess,
            unknowns=run.unknowns,
            credit=clip.credit,
            sampling=clip.sampling,
            objects=run.objects,
            subtasks=run.subtasks,
            actions=run.actions,
        )
        return exportedClip.model_dump(by_alias=True)

    def exportRunAsCsv(self, clipId: str, runId: str) -> str:
        """Export one AnnotationRun in the exact 10-column TRS annotations.csv format."""
        self.getClipOrRaise(clipId)
        run = self.repository.getAnnotationRun(clipId, runId)
        if run is None:
            raise KeyError(f"Annotation run {runId} not found under clip {clipId}")

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "clip_id",
                "segment_id",
                "level",
                "parent_id",
                "start_s",
                "end_s",
                "label",
                "hands",
                "object_ids",
                "review_status",
            ]
        )
        orderedSegments = sorted(
            [*run.subtasks, *run.actions],
            key=lambda seg: (seg.startSeconds, 0 if seg.level == "subtask" else 1),
        )
        for seg in orderedSegments:
            writer.writerow(
                [
                    clipId,
                    seg.segmentId,
                    seg.level,
                    seg.parentId or "",
                    seg.startSeconds,
                    seg.endSeconds,
                    seg.label,
                    seg.hands,
                    ";".join(seg.objectIds),
                    seg.reviewStatus,
                ]
            )
        return buffer.getvalue()
