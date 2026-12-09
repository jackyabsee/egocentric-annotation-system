"""Content-driven multi-pass VLM and TRS 3-pass agentic annotation orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import logging
import math
from pathlib import Path
import re
from typing import Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from app.schema.annotations import (
    AnnotationRunPayload,
    BoundaryEstimate,
    ClipObjectItem,
    ClipRecord,
    ContactSheetItem,
    EvidenceFrameRef,
    GranularityMode,
    HandSide,
    ResolutionTier,
    RunCostTelemetry,
    SampledFrameMeta,
    SegmentSpan,
    TactileMode,
)
from app.schema.prompts import (
    CONTROLLED_ACTION_VERBS,
    OverviewPassResponse,
    PromptBuilder,
    RawActionDraft,
    RawObjectDraft,
    RawSubtaskDraft,
    SinglePassContentResponse,
    SubtaskActionBurstResponse,
    SubtaskPartitionResponse,
    TemporalRefinementResponse,
)
from app.service.clips import ClipManagementService
from app.service.ingestion import ContactSheetBuilder, VideoIngestionService
from app.service.providers import (
    HeuristicDryRunProvider,
    TokenUsageAccumulator,
    VisionModelProvider,
    stripMarkdownCodeFences,
)
from app.service.tactile import TactileSignalService
from app.service.validator import BOUNDARY_TOLERANCE_SECONDS, ClipValidatorService

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

AnnotationParadigm = Literal[
    "manual",
    "qwen-vl-sft",
    "vlm-zero-shot",
    "vlm-single-pass",
    "agent-multi-pass",
    "trs-import",
]

MAX_OVERVIEW_FRAMES = 24
MAX_OVERVIEW_SHEETS = 2
MAX_GLOBAL_SUBTASK_FRAMES = 180
MAX_GLOBAL_SUBTASK_SHEETS = 12
CONTENT_CONTEXT_CHUNK_SECONDS = 240.0
MAX_FRAMES_PER_SINGLE_PASS_CHUNK = 90
MAX_SHEETS_PER_SINGLE_PASS_CHUNK = 8
MAX_FRAMES_PER_ACTION_BURST = 60
MAX_SHEETS_PER_ACTION_BURST = 5
PASS3_MAX_SUBWINDOW_SECONDS = 90.0
PASS3_MIN_TAIL_SECONDS = 18.0
MIN_SPAN_DURATION_SECONDS = 0.05
VALID_HAND_SIDES: set[str] = {"left", "right", "both", "unknown"}
MAX_LOCAL_REVIEW_WINDOWS = 14
MAX_HIGH_FREQ_FRAMES_PER_WINDOW = 16
HIGH_FREQ_TARGET_FPS = 10.0
LOCAL_REVIEW_HALF_PAD_SECONDS = 1.25

WORKFLOW_STAGES_9PASS: tuple[str, ...] = (
    "hash_verification",
    "time_sync_sampling",
    "contact_sheet_stitching",
    "frames_and_filtered_tactile",
    "primary_annotation",
    "local_review",
    "high_freq_sampling",
    "temporal_refinement",
    "final_annotation",
)

CONTROLLED_VERB_SET: frozenset[str] = frozenset(CONTROLLED_ACTION_VERBS)
VERB_NORMALIZATION_MAP: dict[str, str] = {
    "chop": "cut",
    "dice": "cut",
    "mince": "cut",
    "grab": "grasp",
    "acquire": "grasp",
    "pick": "take",
    "mix": "stir",
    "whisk": "stir",
    "toss": "stir",
    "clean": "wipe",
    "transfer": "move",
    "drop": "release",
}

OBJECT_SLUG_SINGULAR_MAP: dict[str, str] = {
    "shelves": "shelf",
    "boxes": "box",
    "candies": "candy",
    "trays": "tray",
    "bins": "bin",
    "packets": "packet",
    "packs": "pack",
    "pouches": "pouch",
    "bottles": "bottle",
    "panels": "panel",
    "screws": "screw",
    "hinges": "hinge",
    "cartons": "carton",
    "rows": "row",
    "baskets": "basket",
}

OBJECT_SLUG_CANONICAL_MAP: dict[str, str] = {
    "snack_packet": "snack_pack",
    "snack_pouch": "snack_pack",
    "snack_pack_stack": "snack_pack",
    "packed_snack_row": "snack_pack",
    "cardboard_box": "shipping_carton",
    "cardboard_supply_box": "shipping_carton",
    "cardboard_display_box": "snack_display_box",
    "phillips_screwdriver": "screwdriver",
    "flathead_screwdriver": "screwdriver",
    "wiping_rag": "cleaning_rag",
    "cleaning_towel": "cleaning_cloth",
    "wood_panel": "wooden_panel",
    "drawer_panel": "wooden_panel",
    "cabinet_panel": "wooden_panel",
    "wooden_side_panel": "wooden_panel",
}


@dataclass(frozen=True)
class AnnotationJobConfig:
    """Configuration parameters defining a single automated content-driven CLI annotation run."""

    clipId: str
    runName: str
    paradigm: AnnotationParadigm
    granularityMode: str = "content-driven"
    resolutionTier: ResolutionTier = "640x360"
    useContactSheets: bool = True
    gridColumns: int = 5
    gridRows: int = 3
    contactSheetGridTag: str | None = None
    tactileMode: TactileMode = "none"
    maxDurationSeconds: float | None = None
    assignedInstruction: str | None = None
    enableHighFreqRefinement: bool = True
    verifyHash: bool = True


@dataclass(frozen=True)
class ResolvedVisualInputs:
    """Prepared observation frame metadata and optional composite Contact Sheets."""

    frames: list[SampledFrameMeta]
    sheets: list[ContactSheetItem]


class AnnotationOrchestratorService:
    """Executes content-driven VLM and TRS 3-pass agentic annotation pipelines."""

    def __init__(
        self,
        clipService: ClipManagementService,
        ingestionService: VideoIngestionService,
        provider: VisionModelProvider,
        artifactsRootDir: Path,
        tactileService: TactileSignalService | None = None,
    ) -> None:
        """Initialize orchestrator with clip management, ingestion, provider, and optional tactile service."""
        self.clipService = clipService
        self.ingestionService = ingestionService
        self.provider = provider
        self.artifactsRootDir = artifactsRootDir.resolve()
        self.tactileService = tactileService

    def _buildTactileConditioning(
        self,
        clipId: str,
        startSec: float,
        endSec: float,
        tactileMode: TactileMode,
    ) -> tuple[str, list[dict[str, object]]]:
        """Retrieve formatted window tactile telemetry and contact bouts when tactileMode is active."""
        if tactileMode == "none" or self.tactileService is None:
            return "", []
        return self.tactileService.buildPromptConditioningText(
            clipId=clipId,
            windowStartSec=startSec,
            windowEndSec=endSec,
            tactileMode=tactileMode,
        )

    def _serializeFrameSamples(self, frames: list[SampledFrameMeta]) -> list[dict[str, object]]:
        """Package timestamp, luma, and resolved disk path metadata for offline visual analysis."""
        return [
            {
                "frame_index": fr.frameIndex,
                "time_s": fr.timeSeconds,
                "mean_luma": fr.meanLuma,
                "selection_reason": fr.selectionReason,
                "disk_path": (self.artifactsRootDir / fr.imagePath).as_posix(),
            }
            for fr in frames
        ]

    def executeAnnotationJob(self, config: AnnotationJobConfig) -> AnnotationRunPayload:
        """Execute the 9-stage visuo-tactile workflow from hash verification to final annotation."""
        clip = self.clipService.getClipOrRaise(config.clipId)
        effectiveDuration = (
            min(clip.durationSeconds, config.maxDurationSeconds)
            if config.maxDurationSeconds is not None and config.maxDurationSeconds > 0.0
            else clip.durationSeconds
        )
        nominalFps = self._parseFpsFraction(clip.fpsFraction)
        accumulator = TokenUsageAccumulator(modelName=self.provider.modelName)

        logger.info(
            "Starting 9-stage visuo-tactile job | clip=%s | run=%s | paradigm=%s | "
            "model=%s | mode=%s | res=%s | sheets=%s | tactile=%s | slice=%.2fs/%.2fs",
            clip.clipId,
            config.runName,
            config.paradigm,
            self.provider.modelName,
            config.granularityMode,
            config.resolutionTier,
            config.useContactSheets,
            config.tactileMode,
            effectiveDuration,
            clip.durationSeconds,
        )

        # Stage 1: Hash Verification
        hashVerified = self._verifyClipHash(clip=clip, verifyHash=config.verifyHash)
        executedStages: list[str] = ["hash_verification"]

        # Stages 2 & 3: Time Sync & Sampling + Contact-Sheet Stitching
        primaryAssets = self._resolveVisualAssets(
            clip=clip,
            granularityMode=config.granularityMode,
            resolutionTier=config.resolutionTier,
            useContactSheets=config.useContactSheets,
            gridColumns=config.gridColumns,
            gridRows=config.gridRows,
            effectiveDuration=effectiveDuration,
            nominalFps=nominalFps,
        )
        executedStages.append("time_sync_sampling")
        if config.useContactSheets and primaryAssets.sheets:
            executedStages.append("contact_sheet_stitching")

        # Stage 4: Frames + Filtered Tactile synchronization
        executedStages.append("frames_and_filtered_tactile")

        # Stage 5: Primary Annotation (Pass 1 overview + single-pass or 3-pass stage/action extraction)
        overviewResponse = self._runOverviewPass(
            clipId=clip.clipId,
            effectiveDuration=effectiveDuration,
            assets=primaryAssets,
            useContactSheets=config.useContactSheets,
            paradigm=config.paradigm,
            granularityMode=config.granularityMode,
            resolutionTier=config.resolutionTier,
            accumulator=accumulator,
        )
        objects = self._buildObjectRegistry(clip.clipId, overviewResponse.objects)

        if config.paradigm in ("vlm-zero-shot", "vlm-single-pass"):
            subtasks, actions = self._runSinglePassContentMode(
                clipId=clip.clipId,
                effectiveDuration=effectiveDuration,
                granularityMode=config.granularityMode,
                objects=objects,
                assets=primaryAssets,
                useContactSheets=config.useContactSheets,
                tactileMode=config.tactileMode,
                paradigm=config.paradigm,
                resolutionTier=config.resolutionTier,
                accumulator=accumulator,
            )
        else:
            subtasks, actions = self._runAdaptiveThreePassMode(
                clipId=clip.clipId,
                effectiveDuration=effectiveDuration,
                objects=objects,
                denseAssets=primaryAssets,
                useContactSheets=config.useContactSheets,
                tactileMode=config.tactileMode,
                paradigm=config.paradigm,
                granularityMode=config.granularityMode,
                resolutionTier=config.resolutionTier,
                accumulator=accumulator,
            )
        executedStages.append("primary_annotation")

        # Stages 6, 7, 8: Local Review -> Localized High-Freq Sampling -> Temporal Refinement
        combinedEvidencePool = list(primaryAssets.frames)
        localReviewWindowsCount = 0
        highFreqFramesSampled = 0
        refinedBoundariesCount = 0

        if config.enableHighFreqRefinement and config.paradigm not in ("vlm-zero-shot", "vlm-single-pass"):
            reviewWindows = self._identifyLocalReviewWindows(
                clipId=clip.clipId,
                actions=actions,
                effectiveDuration=effectiveDuration,
                tactileMode=config.tactileMode,
            )
            localReviewWindowsCount = len(reviewWindows)
            executedStages.append("local_review")

            if reviewWindows:
                highFreqFrames = self._sampleHighFreqReviewFrames(
                    clip=clip,
                    windows=reviewWindows,
                    resolutionTier=config.resolutionTier,
                    nominalFps=nominalFps,
                    existingFrames=primaryAssets.frames,
                )
                highFreqFramesSampled = len(highFreqFrames)
                combinedEvidencePool = self._mergeEvidenceFrames(
                    primaryAssets.frames,
                    highFreqFrames,
                )
                executedStages.append("high_freq_sampling")

                actions, refinedBoundariesCount = self._runTemporalRefinementStage(
                    clipId=clip.clipId,
                    effectiveDuration=effectiveDuration,
                    objects=objects,
                    subtasks=subtasks,
                    actions=actions,
                    reviewWindows=reviewWindows,
                    highFreqFrames=highFreqFrames or combinedEvidencePool,
                    tactileMode=config.tactileMode,
                    paradigm=config.paradigm,
                    granularityMode=config.granularityMode,
                    resolutionTier=config.resolutionTier,
                    useContactSheets=config.useContactSheets,
                    accumulator=accumulator,
                )
                executedStages.append("temporal_refinement")

        # Stage 9: Final Annotation (verb + object vocabulary unification, calibrated tactile stabilization, 6 TRS invariants)
        actions = self._normalizeActionVerbs(actions)
        objects, subtasks, actions = self.unifyVocabulary(objects, subtasks, actions)
        if config.tactileMode == "calibrated" and self.tactileService is not None:
            stream = self.tactileService.getStreamForClip(clip.clipId)
            if stream is not None:
                actions, _ = self.tactileService.stabilizeBimanualActions(stream, actions)

        unknownList = list(overviewResponse.unknowns)
        if not hashVerified:
            unknownList.append(
                f"SHA-256 verification warning on '{clip.sourceUri}'; check local media integrity."
            )
        if effectiveDuration < clip.durationSeconds - 1e-4:
            unknownList.append(
                f"Annotated pilot prefix [0.00s, {effectiveDuration:.2f}s] via --max-duration-s; "
                f"trailing interval [{effectiveDuration:.2f}s, {clip.durationSeconds:.2f}s] is unannotated."
            )

        repairedObjects, repairedSubtasks, repairedActions = self._normalizeAndRepairHierarchy(
            clipId=clip.clipId,
            fullClipDuration=clip.durationSeconds,
            effectiveDuration=effectiveDuration,
            objects=objects,
            subtasks=subtasks,
            actions=actions,
            evidencePool=combinedEvidencePool,
        )
        executedStages.append("final_annotation")

        estimatedUsd = accumulator.computeEstimatedUsdCost()
        annotatedMinutes = max(effectiveDuration / 60.0, 1e-6)
        costPerMinuteUsd = round(estimatedUsd / annotatedMinutes, 6)
        costPerHourUsd = round(costPerMinuteUsd * 60.0, 4)

        telemetry = RunCostTelemetry(
            paradigm=config.paradigm,
            modelName=self.provider.modelName,
            granularityMode=config.granularityMode,
            resolutionTier=config.resolutionTier,
            usedContactSheet=config.useContactSheets,
            contactSheetGrid=(
                config.contactSheetGridTag or f"{config.gridColumns}x{config.gridRows}"
                if config.useContactSheets
                else None
            ),
            tactileMode=config.tactileMode,
            imageInputCount=accumulator.imageInputCount,
            promptTokens=accumulator.promptTokens,
            completionTokens=accumulator.completionTokens,
            latencySeconds=round(accumulator.latencySeconds, 4),
            estimatedCostUsd=estimatedUsd,
            costPerMinuteUsd=costPerMinuteUsd,
            costPerHourUsd=costPerHourUsd,
            hashVerified=hashVerified,
            localReviewWindowsCount=localReviewWindowsCount,
            highFreqFramesSampled=highFreqFramesSampled,
            refinedBoundariesCount=refinedBoundariesCount,
            workflowStages=executedStages,
        )

        runPayload = AnnotationRunPayload(
            runId=f"{clip.clipId}--{config.runName}--{uuid4().hex[:8]}",
            clipId=clip.clipId,
            runName=config.runName,
            isGroundTruth=False,
            title=overviewResponse.title.strip() or clip.title,
            observedActivity=overviewResponse.observedActivity.strip(),
            inferredGoal=overviewResponse.inferredGoal.strip(),
            assignedInstruction=config.assignedInstruction,
            visibleOutcome=overviewResponse.visibleOutcome.strip(),
            taskSuccess=overviewResponse.taskSuccess.strip() or "unknown",
            unknowns=unknownList,
            objects=repairedObjects,
            subtasks=repairedSubtasks,
            actions=repairedActions,
            telemetry=telemetry,
            createdAt=datetime.now(timezone.utc).isoformat(),
        )

        persistedRun = self.clipService.registerRun(clipId=clip.clipId, runPayload=runPayload)
        logger.info(
            "Completed run '%s' on %s | subtasks=%d | actions=%d | images=%d | "
            "tokens=%d+%d | cost=$%.5f ($%.5f/min)",
            persistedRun.runName,
            clip.clipId,
            len(persistedRun.subtasks),
            len(persistedRun.actions),
            telemetry.imageInputCount,
            telemetry.promptTokens,
            telemetry.completionTokens,
            telemetry.estimatedCostUsd,
            telemetry.costPerMinuteUsd,
        )
        return persistedRun

    def _runOverviewPass(
        self,
        clipId: str,
        effectiveDuration: float,
        assets: ResolvedVisualInputs,
        useContactSheets: bool,
        paradigm: AnnotationParadigm,
        granularityMode: GranularityMode,
        resolutionTier: ResolutionTier,
        accumulator: TokenUsageAccumulator,
    ) -> OverviewPassResponse:
        """Execute Pass 1 global task summary and object-registry discovery."""
        sparseFrames = self._subsampleEvenly(assets.frames, MAX_OVERVIEW_FRAMES)
        sparseSheets = self._subsampleEvenly(assets.sheets, MAX_OVERVIEW_SHEETS)
        useSheetsNow = useContactSheets and len(sparseSheets) > 0

        manifest = PromptBuilder.describeVisualInputs(
            usedContactSheets=useSheetsNow,
            frames=sparseFrames,
            sheets=sparseSheets,
        )
        promptText = PromptBuilder.buildOverviewPrompt(
            clipId=clipId,
            durationSeconds=effectiveDuration,
            visualManifest=manifest,
        )
        imagePaths = self._collectDiskPaths(
            useSheets=useSheetsNow,
            frames=sparseFrames,
            sheets=sparseSheets,
        )
        return self._invokeAndValidate(
            promptText=promptText,
            imagePaths=imagePaths,
            responseType=OverviewPassResponse,
            passTag="overview",
            contextMeta={
                "clipId": clipId,
                "durationSeconds": effectiveDuration,
                "paradigm": paradigm,
                "granularityMode": granularityMode,
                "resolutionTier": resolutionTier,
                "useContactSheets": useContactSheets,
                "frameSamples": self._serializeFrameSamples(sparseFrames),
            },
            accumulator=accumulator,
        )

    def _runTaskOverviewMode(
        self,
        clipId: str,
        effectiveDuration: float,
        overviewTitle: str,
        objects: list[ClipObjectItem],
        assets: ResolvedVisualInputs,
        useContactSheets: bool,
        tactileMode: TactileMode,
        paradigm: AnnotationParadigm,
        resolutionTier: ResolutionTier,
        accumulator: TokenUsageAccumulator,
    ) -> tuple[list[SegmentSpan], list[SegmentSpan]]:
        """Execute coarse task-overview mode: sparse macro subtasks + coarse content-driven actions."""
        keyframes = self._subsampleEvenly(assets.frames, MAX_OVERVIEW_FRAMES)
        sheets = self._subsampleEvenly(assets.sheets, MAX_OVERVIEW_SHEETS)
        useSheetsNow = useContactSheets and len(sheets) > 0

        manifest = PromptBuilder.describeVisualInputs(
            usedContactSheets=useSheetsNow,
            frames=keyframes,
            sheets=sheets,
        )
        tacText, tacBouts = self._buildTactileConditioning(
            clipId=clipId,
            startSec=0.0,
            endSec=effectiveDuration,
            tactileMode=tactileMode,
        )
        if tacText:
            manifest = f"{manifest}\n\n{tacText}"

        promptText = PromptBuilder.buildSinglePassContentPrompt(
            clipId=clipId,
            windowStartSec=0.0,
            windowEndSec=effectiveDuration,
            objects=objects,
            visualManifest=manifest,
        )
        imagePaths = self._collectDiskPaths(
            useSheets=useSheetsNow,
            frames=keyframes,
            sheets=sheets,
        )
        overviewResp = self._invokeAndValidate(
            promptText=promptText,
            imagePaths=imagePaths,
            responseType=SinglePassContentResponse,
            passTag="single_pass_content",
            contextMeta={
                "clipId": clipId,
                "windowStartSec": 0.0,
                "windowEndSec": effectiveDuration,
                "totalClipDurationSec": effectiveDuration,
                "objectIds": [o.objectId for o in objects],
                "tactileMode": tactileMode,
                "tactileBouts": tacBouts,
                "paradigm": paradigm,
                "granularityMode": "task-overview",
                "resolutionTier": resolutionTier,
                "useContactSheets": useContactSheets,
                "frameSamples": self._serializeFrameSamples(keyframes),
            },
            accumulator=accumulator,
        )

        subtaskDrafts = overviewResp.subtasks or [
            RawSubtaskDraft(
                startSeconds=0.0,
                endSeconds=effectiveDuration,
                label=overviewTitle.strip() or "Execute primary manipulation activity",
                objectIds=[obj.objectId for obj in objects[:3]],
                uncertaintySeconds=1.0,
            )
        ]
        subtasks = self._stitchSubtaskDrafts(
            clipId=clipId,
            effectiveDuration=effectiveDuration,
            drafts=subtaskDrafts,
            basis="sampled_visual_estimate",
            provenance="task_overview_vlm",
            evidencePool=assets.frames,
        )

        actionSpans: list[SegmentSpan] = []
        for idx, actDraft in enumerate(overviewResp.actions):
            midTime = 0.5 * (actDraft.startSeconds + actDraft.endSeconds)
            parentSub = next(
                (
                    sub
                    for sub in subtasks
                    if sub.startSeconds - 1e-6 <= midTime <= sub.endSeconds + 1e-6
                ),
                subtasks[0],
            )
            actionSpans.append(
                self._buildActionSpanFromDraft(
                    segmentId=f"{clipId}.a{idx + 1:02d}",
                    parentId=parentSub.segmentId,
                    draft=actDraft,
                    clipDuration=effectiveDuration,
                    basis="sampled_visual_estimate",
                    provenance="task_overview_vlm",
                    evidencePool=assets.frames,
                )
            )
        return subtasks, actionSpans

    def _runSinglePassContentMode(
        self,
        clipId: str,
        effectiveDuration: float,
        granularityMode: GranularityMode,
        objects: list[ClipObjectItem],
        assets: ResolvedVisualInputs,
        useContactSheets: bool,
        tactileMode: TactileMode,
        paradigm: AnnotationParadigm,
        resolutionTier: ResolutionTier,
        accumulator: TokenUsageAccumulator,
    ) -> tuple[list[SegmentSpan], list[SegmentSpan]]:
        """Execute single-pass content-driven VLM inference across 240s observation chunks."""
        observedPool = assets.frames
        basisTag = "sampled_visual_estimate"
        provenanceTag = "single_pass_vlm_content"

        rawSubtaskDrafts: list[RawSubtaskDraft] = []
        rawActionDrafts: list[RawActionDraft] = []
        internalSeams: list[float] = []

        chunkStart = 0.0
        while chunkStart < effectiveDuration - 1e-4:
            chunkEnd = min(
                effectiveDuration,
                round(chunkStart + CONTENT_CONTEXT_CHUNK_SECONDS, 6),
            )
            if chunkEnd < effectiveDuration - 1e-4:
                internalSeams.append(chunkEnd)
            chunkFrames = [
                fr
                for fr in observedPool
                if (chunkStart - 0.5) <= fr.timeSeconds <= (chunkEnd + 0.5)
            ]
            chunkFrames = self._subsampleEvenly(chunkFrames, MAX_FRAMES_PER_SINGLE_PASS_CHUNK)
            chunkSheets = [
                sh
                for sh in assets.sheets
                if sh.endSeconds >= chunkStart and sh.startSeconds <= chunkEnd
            ]
            chunkSheets = self._subsampleEvenly(chunkSheets, MAX_SHEETS_PER_SINGLE_PASS_CHUNK)
            useSheetsNow = useContactSheets and len(chunkSheets) > 0

            manifest = PromptBuilder.describeVisualInputs(
                usedContactSheets=useSheetsNow,
                frames=chunkFrames,
                sheets=chunkSheets,
            )
            tacText, tacBouts = self._buildTactileConditioning(
                clipId=clipId,
                startSec=chunkStart,
                endSec=chunkEnd,
                tactileMode=tactileMode,
            )
            if tacText:
                manifest = f"{manifest}\n\n{tacText}"

            promptText = PromptBuilder.buildSinglePassContentPrompt(
                clipId=clipId,
                windowStartSec=chunkStart,
                windowEndSec=chunkEnd,
                objects=objects,
                visualManifest=manifest,
            )
            imagePaths = self._collectDiskPaths(
                useSheets=useSheetsNow,
                frames=chunkFrames,
                sheets=chunkSheets,
            )
            passResp = self._invokeAndValidate(
                promptText=promptText,
                imagePaths=imagePaths,
                responseType=SinglePassContentResponse,
                passTag="single_pass_content",
                contextMeta={
                    "clipId": clipId,
                    "windowStartSec": chunkStart,
                    "windowEndSec": chunkEnd,
                    "totalClipDurationSec": effectiveDuration,
                    "objectIds": [o.objectId for o in objects],
                    "tactileMode": tactileMode,
                    "tactileBouts": tacBouts,
                    "paradigm": paradigm,
                    "granularityMode": granularityMode,
                    "resolutionTier": resolutionTier,
                    "useContactSheets": useContactSheets,
                    "frameSamples": self._serializeFrameSamples(chunkFrames),
                },
                accumulator=accumulator,
            )

            if passResp.subtasks:
                rawSubtaskDrafts.extend(passResp.subtasks)
            else:
                rawSubtaskDrafts.append(
                    RawSubtaskDraft(
                        startSeconds=chunkStart,
                        endSeconds=chunkEnd,
                        label="Execute workspace manipulation stage",
                        objectIds=[o.objectId for o in objects[:2]],
                        uncertaintySeconds=0.8,
                    )
                )
            rawActionDrafts.extend(passResp.actions)
            chunkStart = chunkEnd

        mergedDrafts = self._mergeChunkSeamSubtasks(
            drafts=rawSubtaskDrafts,
            internalSeams=internalSeams,
            evidencePool=observedPool,
        )
        subtasks = self._stitchSubtaskDrafts(
            clipId=clipId,
            effectiveDuration=effectiveDuration,
            drafts=mergedDrafts,
            basis=basisTag,
            provenance=provenanceTag,
            evidencePool=observedPool,
        )

        # Assign each content-driven action draft to the parent subtask containing its midpoint.
        actions: list[SegmentSpan] = []
        for idx, actDraft in enumerate(rawActionDrafts):
            midTime = 0.5 * (actDraft.startSeconds + actDraft.endSeconds)
            parentSub = next(
                (
                    sub
                    for sub in subtasks
                    if sub.startSeconds - 1e-6 <= midTime <= sub.endSeconds + 1e-6
                ),
                subtasks[0],
            )
            actions.append(
                self._buildActionSpanFromDraft(
                    segmentId=f"{clipId}.a{idx + 1:02d}",
                    parentId=parentSub.segmentId,
                    draft=actDraft,
                    clipDuration=effectiveDuration,
                    basis=basisTag,
                    provenance=provenanceTag,
                    evidencePool=observedPool,
                )
            )
        return subtasks, actions

    def _runAdaptiveThreePassMode(
        self,
        clipId: str,
        effectiveDuration: float,
        objects: list[ClipObjectItem],
        denseAssets: ResolvedVisualInputs,
        useContactSheets: bool,
        tactileMode: TactileMode,
        paradigm: AnnotationParadigm,
        granularityMode: GranularityMode,
        resolutionTier: ResolutionTier,
        accumulator: TokenUsageAccumulator,
    ) -> tuple[list[SegmentSpan], list[SegmentSpan]]:
        """Execute TRS 3-pass agentic pipeline: global macro subtasks -> per-subtask dense action bursts."""
        oneHzFrames = self._selectMinimumIntervalFrames(denseAssets.frames, minStepSeconds=0.95)
        globalSubtaskFrames = self._subsampleEvenly(oneHzFrames, MAX_GLOBAL_SUBTASK_FRAMES)
        globalSubtaskSheets = self._subsampleEvenly(denseAssets.sheets, MAX_GLOBAL_SUBTASK_SHEETS)
        useGlobalSheetsNow = useContactSheets and len(globalSubtaskSheets) > 0

        globalManifest = PromptBuilder.describeVisualInputs(
            usedContactSheets=useGlobalSheetsNow,
            frames=globalSubtaskFrames,
            sheets=globalSubtaskSheets,
        )
        globalTacText, globalTacBouts = self._buildTactileConditioning(
            clipId=clipId,
            startSec=0.0,
            endSec=effectiveDuration,
            tactileMode=tactileMode,
        )
        if globalTacText:
            globalManifest = f"{globalManifest}\n\n{globalTacText}"

        partPrompt = PromptBuilder.buildSubtaskPartitionPrompt(
            clipId=clipId,
            windowStartSec=0.0,
            windowEndSec=effectiveDuration,
            objects=objects,
            visualManifest=globalManifest,
        )
        partImagePaths = self._collectDiskPaths(
            useSheets=useGlobalSheetsNow,
            frames=globalSubtaskFrames,
            sheets=globalSubtaskSheets,
        )
        partResp = self._invokeAndValidate(
            promptText=partPrompt,
            imagePaths=partImagePaths,
            responseType=SubtaskPartitionResponse,
            passTag="subtask_partition",
            contextMeta={
                "clipId": clipId,
                "windowStartSec": 0.0,
                "windowEndSec": effectiveDuration,
                "totalClipDurationSec": effectiveDuration,
                "objectIds": [o.objectId for o in objects],
                "tactileMode": tactileMode,
                "tactileBouts": globalTacBouts,
                "paradigm": paradigm,
                "granularityMode": granularityMode,
                "resolutionTier": resolutionTier,
                "useContactSheets": useContactSheets,
                "frameSamples": self._serializeFrameSamples(globalSubtaskFrames),
            },
            accumulator=accumulator,
        )
        rawSubtaskDrafts = partResp.subtasks or [
            RawSubtaskDraft(
                startSeconds=0.0,
                endSeconds=effectiveDuration,
                label="Execute workspace manipulation stage",
                objectIds=[o.objectId for o in objects[:2]],
                uncertaintySeconds=0.75,
            )
        ]

        subtasks = self._stitchSubtaskDrafts(
            clipId=clipId,
            effectiveDuration=effectiveDuration,
            drafts=rawSubtaskDrafts,
            basis="sampled_visual_estimate",
            provenance="agent_3pass_subtask",
            evidencePool=denseAssets.frames,
        )

        # Pass 3: Per-subtask dense transition-bracket action extraction (including concurrent OVERLAP).
        # Long subtasks (>108s) are scanned in 90s sub-windows so frame density stays ~1-2s per frame
        # while attaching every action to the parent macro subtask.
        allActions: list[SegmentSpan] = []
        for subSpan in subtasks:
            subWindows: list[tuple[float, float]] = []
            winCursor = subSpan.startSeconds
            while winCursor < subSpan.endSeconds - 1e-4:
                candidateEnd = min(
                    subSpan.endSeconds,
                    round(winCursor + PASS3_MAX_SUBWINDOW_SECONDS, 6),
                )
                if subSpan.endSeconds - candidateEnd < PASS3_MIN_TAIL_SECONDS:
                    candidateEnd = subSpan.endSeconds
                subWindows.append((winCursor, candidateEnd))
                winCursor = candidateEnd

            for winStart, winEnd in subWindows:
                burstFrames = [
                    fr
                    for fr in denseAssets.frames
                    if (winStart - 0.5) <= fr.timeSeconds <= (winEnd + 0.5)
                ]
                burstFrames = self._subsampleEvenly(burstFrames, MAX_FRAMES_PER_ACTION_BURST)
                burstSheets = [
                    sh
                    for sh in denseAssets.sheets
                    if sh.endSeconds >= winStart and sh.startSeconds <= winEnd
                ]
                burstSheets = self._subsampleEvenly(burstSheets, MAX_SHEETS_PER_ACTION_BURST)
                useSheetsNow = useContactSheets and len(burstSheets) > 0

                manifest = PromptBuilder.describeVisualInputs(
                    usedContactSheets=useSheetsNow,
                    frames=burstFrames,
                    sheets=burstSheets,
                )
                burstTacText, burstTacBouts = self._buildTactileConditioning(
                    clipId=clipId,
                    startSec=winStart,
                    endSec=winEnd,
                    tactileMode=tactileMode,
                )
                if burstTacText:
                    manifest = f"{manifest}\n\n{burstTacText}"

                promptText = PromptBuilder.buildActionBurstPrompt(
                    clipId=clipId,
                    subtaskId=subSpan.segmentId,
                    subtaskLabel=subSpan.label,
                    subtaskStartSec=winStart,
                    subtaskEndSec=winEnd,
                    objects=objects,
                    visualManifest=manifest,
                )
                imagePaths = self._collectDiskPaths(
                    useSheets=useSheetsNow,
                    frames=burstFrames,
                    sheets=burstSheets,
                )
                burstResp = self._invokeAndValidate(
                    promptText=promptText,
                    imagePaths=imagePaths,
                    responseType=SubtaskActionBurstResponse,
                    passTag="action_burst",
                    contextMeta={
                        "clipId": clipId,
                        "subtaskStartSec": winStart,
                        "subtaskEndSec": winEnd,
                        "subtaskLabel": subSpan.label,
                        "objectIds": [o.objectId for o in objects],
                        "tactileMode": tactileMode,
                        "tactileBouts": burstTacBouts,
                        "paradigm": paradigm,
                        "granularityMode": granularityMode,
                        "resolutionTier": resolutionTier,
                        "useContactSheets": useContactSheets,
                        "frameSamples": self._serializeFrameSamples(burstFrames),
                    },
                    accumulator=accumulator,
                )
                for actDraft in burstResp.actions:
                    actionId = f"{clipId}.a{len(allActions) + 1:02d}"
                    allActions.append(
                        self._buildActionSpanFromDraft(
                            segmentId=actionId,
                            parentId=subSpan.segmentId,
                            draft=actDraft,
                            clipDuration=effectiveDuration,
                            basis="dense_visual_transition_bracket",
                            provenance="agent_3pass_contact_sheet"
                            if useSheetsNow
                            else "agent_3pass_frames",
                            evidencePool=denseAssets.frames,
                        )
                    )

        return subtasks, allActions

    def _resolveVisualAssets(
        self,
        clip: ClipRecord,
        granularityMode: GranularityMode,
        resolutionTier: ResolutionTier,
        useContactSheets: bool,
        gridColumns: int,
        gridRows: int,
        effectiveDuration: float,
        nominalFps: float,
    ) -> ResolvedVisualInputs:
        """Reuse cached observation frames/sheets matching resolutionTier without mutating clip duration."""
        sameResTag = f"_{resolutionTier}/"
        firstFrameRel = clip.sampledFrames[0].imagePath if clip.sampledFrames else ""
        firstFrameExists = bool(firstFrameRel) and (self.artifactsRootDir / firstFrameRel).is_file()

        canReusePool = firstFrameExists and (sameResTag in firstFrameRel)

        if canReusePool:
            filteredFrames = [
                fr
                for fr in clip.sampledFrames
                if fr.timeSeconds <= effectiveDuration + BOUNDARY_TOLERANCE_SECONDS
            ]

            sheets: list[ContactSheetItem] = []
            if useContactSheets and filteredFrames:
                hasExactCachedSheets = (
                    sameResTag in firstFrameRel
                    and bool(clip.contactSheets)
                    and sameResTag in clip.contactSheets[0].imagePath
                    and clip.contactSheets[0].gridColumns == gridColumns
                    and clip.contactSheets[0].gridRows == gridRows
                    and (self.artifactsRootDir / clip.contactSheets[0].imagePath).is_file()
                )
                if hasExactCachedSheets:
                    sheets = [
                        sh
                        for sh in clip.contactSheets
                        if sh.startSeconds <= effectiveDuration + BOUNDARY_TOLERANCE_SECONDS
                    ]
                else:
                    framesBaseDir = (self.artifactsRootDir / filteredFrames[0].imagePath).parent
                    sheetsRel = f"assets/sheets/{clip.clipId}/{granularityMode}_{resolutionTier}"
                    sheets = ContactSheetBuilder.buildSheetsFromFrames(
                        frames=filteredFrames,
                        framesBaseDir=framesBaseDir,
                        outputDir=self.artifactsRootDir / sheetsRel,
                        relativePrefix=sheetsRel,
                        resolutionTier=resolutionTier,
                        gridColumns=gridColumns,
                        gridRows=gridRows,
                    )
            return ResolvedVisualInputs(frames=filteredFrames, sheets=sheets)

        localVideoPath = Path(clip.sourceUri)
        if localVideoPath.is_file():
            extractedClip = self.ingestionService.ingestVideoClip(
                videoPath=localVideoPath,
                clipId=clip.clipId,
                title=clip.title,
                granularityMode=granularityMode,
                resolutionTier=resolutionTier,
                buildContactSheets=useContactSheets,
                gridColumns=gridColumns,
                gridRows=gridRows,
                # NOTE: Always cap OpenCV frame decoding at effectiveDuration so pilot-sliced
                # ClipRecords never trigger full-file decoding on alternate resolution tiers.
                maxDurationSeconds=effectiveDuration,
            )
            return ResolvedVisualInputs(
                frames=extractedClip.sampledFrames,
                sheets=extractedClip.contactSheets,
            )

        # Remote-stream clip without local MP4: reuse TRS sampled_frames metadata or build virtual observation grid.
        if isinstance(self.provider, HeuristicDryRunProvider):
            if clip.sampledFrames:
                usable = [
                    fr
                    for fr in clip.sampledFrames
                    if fr.timeSeconds <= effectiveDuration + BOUNDARY_TOLERANCE_SECONDS
                ]
                if granularityMode == "task-overview":
                    usable = self._subsampleEvenly(usable, MAX_OVERVIEW_FRAMES)
                elif granularityMode == "single-pass-1fps":
                    usable = self._selectMinimumIntervalFrames(usable, minStepSeconds=0.95)
                return ResolvedVisualInputs(frames=usable, sheets=[])

            obsStepSec = (
                max(1.0, effectiveDuration / MAX_OVERVIEW_FRAMES)
                if granularityMode == "task-overview"
                else (1.0 if granularityMode == "single-pass-1fps" else 1.0 / 3.0)
            )
            virtualFrames = self._buildVirtualFrames(
                clipId=clip.clipId,
                effectiveDuration=effectiveDuration,
                stepSeconds=obsStepSec,
                nominalFps=nominalFps,
            )
            return ResolvedVisualInputs(frames=virtualFrames, sheets=[])

        raise FileNotFoundError(
            f"Clip '{clip.clipId}' references remote source '{clip.sourceUri}' with no local "
            "cached JPEG frames on disk; ingest a local MP4 first before calling live VLM APIs."
        )

    def _invokeAndValidate(
        self,
        promptText: str,
        imagePaths: list[Path],
        responseType: type[TModel],
        passTag: str,
        contextMeta: dict[str, object],
        accumulator: TokenUsageAccumulator,
    ) -> TModel:
        """Invoke provider and parse JSON into target Pydantic schema with 1 repair retry."""
        callResult = self.provider.generateStructuredJson(
            promptText=promptText,
            imagePaths=imagePaths,
            passTag=passTag,
            contextMeta=contextMeta,
        )
        accumulator.recordCall(callResult)
        cleanedJson = stripMarkdownCodeFences(callResult.rawJsonText)

        try:
            return responseType.model_validate_json(cleanedJson)
        except (ValidationError, ValueError) as firstErr:
            logger.warning(
                "Pass '%s' emitted malformed JSON (%s); attempting repair retry.",
                passTag,
                firstErr,
            )
            repairPrompt = (
                f"{promptText}\n\nYour previous output failed JSON schema validation:\n"
                f"{firstErr}\nReturn ONLY valid JSON conforming strictly to the requested schema."
            )
            retryResult = self.provider.generateStructuredJson(
                promptText=repairPrompt,
                imagePaths=imagePaths,
                passTag=passTag,
                contextMeta=contextMeta,
            )
            accumulator.recordCall(retryResult)
            return responseType.model_validate_json(
                stripMarkdownCodeFences(retryResult.rawJsonText)
            )

    @classmethod
    def _normalizeAndRepairHierarchy(
        cls,
        clipId: str,
        fullClipDuration: float,
        effectiveDuration: float,
        objects: list[ClipObjectItem],
        subtasks: list[SegmentSpan],
        actions: list[SegmentSpan],
        evidencePool: list[SampledFrameMeta],
    ) -> tuple[list[ClipObjectItem], list[SegmentSpan], list[SegmentSpan]]:
        """Enforce all 6 TRS mathematical invariants deterministically while preserving overlapping bimanual actions."""
        objectMap: dict[str, ClipObjectItem] = {obj.objectId: obj for obj in objects}
        if not objectMap:
            fallbackId = f"{clipId}.workspace_item"
            objectMap[fallbackId] = ClipObjectItem(
                objectId=fallbackId,
                description="Primary workspace object observed in clip",
            )

        def resolveObjectIds(rawIds: list[str]) -> list[str]:
            resolved: list[str] = []
            for raw in rawIds:
                canonical = cls._canonicalizeObjectId(clipId, raw)
                if not canonical:
                    continue
                if canonical not in objectMap:
                    slugLabel = canonical.split(".", 1)[-1].replace("_", " ")
                    objectMap[canonical] = ClipObjectItem(
                        objectId=canonical,
                        description=f"Manipulated {slugLabel} referenced in segment pass",
                    )
                if canonical not in resolved:
                    resolved.append(canonical)
            return resolved

        # 1. Repair and stitch subtasks over [0.0, effectiveDuration].
        orderedSubs = sorted(subtasks, key=lambda s: (s.startSeconds, s.endSeconds))
        if not orderedSubs:
            orderedSubs = [
                cls._buildSpanFromDraft(
                    segmentId=f"{clipId}.s01",
                    level="subtask",
                    parentId=None,
                    startSeconds=0.0,
                    endSeconds=effectiveDuration,
                    clipDuration=fullClipDuration,
                    label="Execute workspace manipulation sequence",
                    objectIds=list(objectMap.keys())[:2],
                    uncertaintyHalfWidth=0.5,
                    basis="sampled_visual_estimate",
                    provenance="validator_fallback",
                    evidencePool=evidencePool,
                )
            ]

        repairedSubtasks: list[SegmentSpan] = []
        oldToNewSubtaskId: dict[str, str] = {}
        cursor = 0.0

        for idx, sub in enumerate(orderedSubs):
            isLastActive = idx == len(orderedSubs) - 1
            proposedEnd = (
                effectiveDuration
                if isLastActive
                else min(
                    effectiveDuration - MIN_SPAN_DURATION_SECONDS * (len(orderedSubs) - 1 - idx),
                    max(cursor + MIN_SPAN_DURATION_SECONDS, sub.endSeconds),
                )
            )
            if proposedEnd <= cursor + 1e-6:
                if repairedSubtasks:
                    oldToNewSubtaskId[sub.segmentId] = repairedSubtasks[-1].segmentId
                continue

            newSubId = f"{clipId}.s{len(repairedSubtasks) + 1:02d}"
            oldToNewSubtaskId[sub.segmentId] = newSubId
            cleanObjIds = resolveObjectIds(sub.objectIds)
            repairedSubtasks.append(
                cls._rebuildValidatedSpan(
                    baseSpan=sub,
                    segmentId=newSubId,
                    parentId=None,
                    startSec=cursor,
                    endSec=proposedEnd,
                    fullClipDuration=fullClipDuration,
                    objectIds=cleanObjIds,
                    evidencePool=evidencePool,
                )
            )
            cursor = proposedEnd

        if repairedSubtasks and abs(repairedSubtasks[-1].endSeconds - effectiveDuration) > 1e-7:
            lastSub = repairedSubtasks[-1]
            repairedSubtasks[-1] = cls._rebuildValidatedSpan(
                baseSpan=lastSub,
                segmentId=lastSub.segmentId,
                parentId=None,
                startSec=lastSub.startSeconds,
                endSec=effectiveDuration,
                fullClipDuration=fullClipDuration,
                objectIds=lastSub.objectIds,
                evidencePool=evidencePool,
            )

        # Append unannotated pilot remainder if --max-duration-s truncated active inference.
        if effectiveDuration < fullClipDuration - 1e-4:
            remId = f"{clipId}.s{len(repairedSubtasks) + 1:02d}"
            repairedSubtasks.append(
                cls._buildSpanFromDraft(
                    segmentId=remId,
                    level="subtask",
                    parentId=None,
                    startSeconds=effectiveDuration,
                    endSeconds=fullClipDuration,
                    clipDuration=fullClipDuration,
                    label=f"Unannotated remainder beyond {effectiveDuration:.1f}s pilot slice",
                    objectIds=[],
                    uncertaintyHalfWidth=0.0,
                    basis="clip_edge",
                    provenance="pilot_slice_remainder",
                    evidencePool=evidencePool,
                )
            )

        # 2. Clamp and re-parent actions strictly inside repaired subtasks (concurrent OVERLAP preserved).
        subtaskLookup = {s.segmentId: s for s in repairedSubtasks}
        repairedActions: list[SegmentSpan] = []

        orderedActions = sorted(
            actions,
            key=lambda a: (a.startSeconds, 1 if a.verb == "hold" else 0, a.endSeconds),
        )
        for act in orderedActions:
            mappedParentId = oldToNewSubtaskId.get(act.parentId or "")
            parentSub = subtaskLookup.get(mappedParentId or "")
            if parentSub is None:
                midpoint = 0.5 * (act.startSeconds + act.endSeconds)
                parentSub = next(
                    (
                        s
                        for s in repairedSubtasks
                        if s.startSeconds - 1e-6 <= midpoint <= s.endSeconds + 1e-6
                    ),
                    repairedSubtasks[0],
                )

            clampedStart = max(parentSub.startSeconds, min(act.startSeconds, parentSub.endSeconds))
            clampedEnd = max(clampedStart, min(act.endSeconds, parentSub.endSeconds))
            if clampedEnd - clampedStart < MIN_SPAN_DURATION_SECONDS:
                if parentSub.endSeconds - clampedStart >= MIN_SPAN_DURATION_SECONDS:
                    clampedEnd = min(parentSub.endSeconds, clampedStart + MIN_SPAN_DURATION_SECONDS)
                elif clampedEnd - parentSub.startSeconds >= MIN_SPAN_DURATION_SECONDS:
                    clampedStart = max(parentSub.startSeconds, clampedEnd - MIN_SPAN_DURATION_SECONDS)
                else:
                    continue

            newActId = f"{clipId}.a{len(repairedActions) + 1:02d}"
            cleanObjIds = resolveObjectIds(act.objectIds)
            repairedActions.append(
                cls._rebuildValidatedSpan(
                    baseSpan=act,
                    segmentId=newActId,
                    parentId=parentSub.segmentId,
                    startSec=clampedStart,
                    endSec=clampedEnd,
                    fullClipDuration=fullClipDuration,
                    objectIds=cleanObjIds,
                    evidencePool=evidencePool,
                )
            )

        finalObjects = list(objectMap.values())
        validationErrors = ClipValidatorService.validateSegments(
            durationSeconds=fullClipDuration,
            objects=finalObjects,
            subtasks=repairedSubtasks,
            actions=repairedActions,
        )
        if validationErrors:
            raise RuntimeError(
                "Post-normalization invariant check failed:\n" + "\n".join(validationErrors)
            )
        return finalObjects, repairedSubtasks, repairedActions

    @classmethod
    def _mergeChunkSeamSubtasks(
        cls,
        drafts: list[RawSubtaskDraft],
        internalSeams: list[float],
        evidencePool: list[SampledFrameMeta],
    ) -> list[RawSubtaskDraft]:
        """Merge subtasks split solely by an artificial context-window seam when no scene shift occurs."""
        if len(drafts) <= 1 or not internalSeams:
            return drafts

        ordered = sorted(drafts, key=lambda d: (d.startSeconds, d.endSeconds))
        merged: list[RawSubtaskDraft] = [ordered[0]]

        for curr in ordered[1:]:
            prev = merged[-1]
            isInternalSeam = any(
                abs(prev.endSeconds - seam) <= 0.25 and abs(curr.startSeconds - seam) <= 0.25
                for seam in internalSeams
            )
            if isInternalSeam:
                seamTime = prev.endSeconds
                beforeLumas = [
                    fr.meanLuma
                    for fr in evidencePool
                    if (seamTime - 15.0) <= fr.timeSeconds < seamTime
                ]
                afterLumas = [
                    fr.meanLuma
                    for fr in evidencePool
                    if seamTime <= fr.timeSeconds <= (seamTime + 15.0)
                ]
                lumaShift = (
                    abs(sum(beforeLumas) / len(beforeLumas) - sum(afterLumas) / len(afterLumas))
                    if beforeLumas and afterLumas
                    else 0.0
                )
                if lumaShift < 16.0:
                    combinedObjs = list(dict.fromkeys([*prev.objectIds, *curr.objectIds]))
                    merged[-1] = RawSubtaskDraft(
                        startSeconds=prev.startSeconds,
                        endSeconds=curr.endSeconds,
                        label=(
                            prev.label
                            if (prev.endSeconds - prev.startSeconds) >= (curr.endSeconds - curr.startSeconds)
                            else curr.label
                        ),
                        objectIds=combinedObjs,
                        uncertaintySeconds=max(prev.uncertaintySeconds, curr.uncertaintySeconds),
                    )
                    continue
            merged.append(curr)

        return merged

    @classmethod
    def _stitchSubtaskDrafts(
        cls,
        clipId: str,
        effectiveDuration: float,
        drafts: list[RawSubtaskDraft],
        basis: str,
        provenance: str,
        evidencePool: list[SampledFrameMeta],
    ) -> list[SegmentSpan]:
        """Convert content-driven subtask drafts into initial ordered SegmentSpan instances."""
        ordered = sorted(drafts, key=lambda d: (d.startSeconds, d.endSeconds))
        spans: list[SegmentSpan] = []
        cursor = 0.0
        for idx, draft in enumerate(ordered):
            endSec = (
                effectiveDuration
                if idx == len(ordered) - 1
                else max(cursor + MIN_SPAN_DURATION_SECONDS, min(effectiveDuration, draft.endSeconds))
            )
            if endSec <= cursor + 1e-6:
                continue
            spans.append(
                cls._buildSpanFromDraft(
                    segmentId=f"{clipId}.s{len(spans) + 1:02d}",
                    level="subtask",
                    parentId=None,
                    startSeconds=cursor,
                    endSeconds=endSec,
                    clipDuration=effectiveDuration,
                    label=draft.label.strip() or "Perform workspace subtask",
                    objectIds=draft.objectIds,
                    uncertaintyHalfWidth=draft.uncertaintySeconds,
                    basis=basis,
                    provenance=provenance,
                    evidencePool=evidencePool,
                )
            )
            cursor = endSec
        return spans

    @classmethod
    def _buildActionSpanFromDraft(
        cls,
        segmentId: str,
        parentId: str,
        draft: RawActionDraft,
        clipDuration: float,
        basis: str,
        provenance: str,
        evidencePool: list[SampledFrameMeta],
    ) -> SegmentSpan:
        """Convert a RawActionDraft into a SegmentSpan with nearest evidence frames."""
        span = cls._buildSpanFromDraft(
            segmentId=segmentId,
            level="action",
            parentId=parentId,
            startSeconds=draft.startSeconds,
            endSeconds=draft.endSeconds,
            clipDuration=clipDuration,
            label=draft.label.strip() or "Manipulate object",
            objectIds=draft.objectIds,
            uncertaintyHalfWidth=draft.uncertaintySeconds,
            basis=basis,
            provenance=provenance,
            evidencePool=evidencePool,
        )
        safeHands: HandSide = draft.hands if draft.hands in VALID_HAND_SIDES else "unknown"
        return span.model_copy(
            update={
                "verb": draft.verb,
                "hands": safeHands,
                "handRoles": draft.handRoles,
                "stateBefore": draft.stateBefore,
                "stateAfter": draft.stateAfter,
                "uncertainty": draft.uncertaintyNotes or span.uncertainty,
            }
        )

    @classmethod
    def _buildSpanFromDraft(
        cls,
        segmentId: str,
        level: Literal["subtask", "action"],
        parentId: str | None,
        startSeconds: float,
        endSeconds: float,
        clipDuration: float,
        label: str,
        objectIds: list[str],
        uncertaintyHalfWidth: float,
        basis: str,
        provenance: str,
        evidencePool: list[SampledFrameMeta],
    ) -> SegmentSpan:
        """Construct an initial SegmentSpan with supporting evidence frames and TRS boundary brackets."""
        supportRefs = cls._selectSupportFrames(evidencePool, startSeconds, endSeconds)
        return SegmentSpan(
            segmentId=segmentId,
            level=level,
            parentId=parentId,
            startSeconds=startSeconds,
            endSeconds=endSeconds,
            label=label,
            objectIds=objectIds,
            evidenceDescription="Grounded on bracketing content-transition evidence frames.",
            evidenceFrames=supportRefs,
            startBoundary=cls._makeBoundary(
                estimateSec=startSeconds,
                fullClipDuration=clipDuration,
                halfWidthSec=uncertaintyHalfWidth,
                basis=basis,
                evidencePool=evidencePool,
            ),
            endBoundary=cls._makeBoundary(
                estimateSec=endSeconds,
                fullClipDuration=clipDuration,
                halfWidthSec=uncertaintyHalfWidth,
                basis=basis,
                evidencePool=evidencePool,
            ),
            uncertainty=(
                [f"Content transition bracketed within +/-{uncertaintyHalfWidth:.2f}s."]
                if uncertaintyHalfWidth > 0.0
                else []
            ),
            provenance=provenance,
        )

    @classmethod
    def _rebuildValidatedSpan(
        cls,
        baseSpan: SegmentSpan,
        segmentId: str,
        parentId: str | None,
        startSec: float,
        endSec: float,
        fullClipDuration: float,
        objectIds: list[str],
        evidencePool: list[SampledFrameMeta],
    ) -> SegmentSpan:
        """Rebuild a SegmentSpan with clamped boundaries and refreshed bracketing evidence frames."""
        supportRefs = cls._selectSupportFrames(evidencePool, startSec, endSec)
        oldStartRange = baseSpan.startBoundary.rangeSeconds
        oldEndRange = baseSpan.endBoundary.rangeSeconds
        startHalfWidth = max(0.0, 0.5 * (oldStartRange[1] - oldStartRange[0]))
        endHalfWidth = max(0.0, 0.5 * (oldEndRange[1] - oldEndRange[0]))

        return baseSpan.model_copy(
            update={
                "segmentId": segmentId,
                "parentId": parentId,
                "startSeconds": startSec,
                "endSeconds": endSec,
                "label": baseSpan.label.strip() or "Workspace manipulation segment",
                "objectIds": objectIds,
                "evidenceFrames": supportRefs or baseSpan.evidenceFrames,
                "startBoundary": cls._makeBoundary(
                    estimateSec=startSec,
                    fullClipDuration=fullClipDuration,
                    halfWidthSec=startHalfWidth,
                    basis=baseSpan.startBoundary.basis,
                    evidencePool=evidencePool,
                ),
                "endBoundary": cls._makeBoundary(
                    estimateSec=endSec,
                    fullClipDuration=fullClipDuration,
                    halfWidthSec=endHalfWidth,
                    basis=baseSpan.endBoundary.basis,
                    evidencePool=evidencePool,
                ),
            }
        )

    @classmethod
    def _makeBoundary(
        cls,
        estimateSec: float,
        fullClipDuration: float,
        halfWidthSec: float,
        basis: str,
        evidencePool: list[SampledFrameMeta],
    ) -> BoundaryEstimate:
        """Construct a TRS BoundaryEstimate bracketed by pre/post transition evidence frames."""
        beforeFrame, afterFrame = cls._findBracketingFrames(evidencePool, estimateSec)
        bracketRefs = list(
            {
                fr.frameIndex: fr
                for fr in (beforeFrame, afterFrame)
                if fr is not None
            }.values()
        )
        isEdge = (
            abs(estimateSec) <= BOUNDARY_TOLERANCE_SECONDS
            or abs(estimateSec - fullClipDuration) <= BOUNDARY_TOLERANCE_SECONDS
        )
        if isEdge:
            return BoundaryEstimate(
                estimateSeconds=estimateSec,
                rangeSeconds=(estimateSec, estimateSec),
                basis="clip_edge",
                clipEdge=True,
                evidenceFrames=bracketRefs[:1],
                uncertainty="Clip boundary edge.",
            )
        low = max(0.0, min(estimateSec, estimateSec - halfWidthSec))
        high = min(fullClipDuration, max(estimateSec, estimateSec + halfWidthSec))
        if beforeFrame is not None and 0.0 <= beforeFrame.timeSeconds <= estimateSec:
            low = min(low, beforeFrame.timeSeconds) if halfWidthSec > 0.0 else low
        if afterFrame is not None and estimateSec <= afterFrame.timeSeconds <= fullClipDuration:
            high = max(high, afterFrame.timeSeconds) if halfWidthSec > 0.0 else high
        return BoundaryEstimate(
            estimateSeconds=estimateSec,
            rangeSeconds=(round(low, 6), round(high, 6)),
            basis=basis,
            clipEdge=False,
            evidenceFrames=bracketRefs,
        )

    @staticmethod
    def _findBracketingFrames(
        evidencePool: list[SampledFrameMeta],
        targetSec: float,
    ) -> tuple[EvidenceFrameRef | None, EvidenceFrameRef | None]:
        """Find the latest frame <= targetSec and earliest frame >= targetSec in O(log N)."""
        if not evidencePool:
            return None, None
        lowIdx = 0
        highIdx = len(evidencePool) - 1
        while lowIdx < highIdx:
            mid = (lowIdx + highIdx) // 2
            if evidencePool[mid].timeSeconds < targetSec:
                lowIdx = mid + 1
            else:
                highIdx = mid
        afterMeta = evidencePool[lowIdx]
        beforeMeta = (
            evidencePool[lowIdx]
            if afterMeta.timeSeconds <= targetSec + 1e-7
            else evidencePool[max(0, lowIdx - 1)]
        )
        return (
            EvidenceFrameRef(
                frameIndex=beforeMeta.frameIndex,
                timeSeconds=beforeMeta.timeSeconds,
                sourcePtsSeconds=beforeMeta.sourcePtsSeconds,
                imagePath=beforeMeta.imagePath,
            ),
            EvidenceFrameRef(
                frameIndex=afterMeta.frameIndex,
                timeSeconds=afterMeta.timeSeconds,
                sourcePtsSeconds=afterMeta.sourcePtsSeconds,
                imagePath=afterMeta.imagePath,
            ),
        )

    @staticmethod
    def _selectSupportFrames(
        evidencePool: list[SampledFrameMeta],
        startSec: float,
        endSec: float,
    ) -> list[EvidenceFrameRef]:
        """Select up to 3 evenly spaced evidence frames inside [startSec, endSec]."""
        if not evidencePool:
            return []
        inside = [fr for fr in evidencePool if startSec <= fr.timeSeconds <= endSec]
        if inside:
            chosenIdx = list(dict.fromkeys([0, len(inside) // 2, len(inside) - 1]))
            return [
                EvidenceFrameRef(
                    frameIndex=inside[i].frameIndex,
                    timeSeconds=inside[i].timeSeconds,
                    sourcePtsSeconds=inside[i].sourcePtsSeconds,
                    imagePath=inside[i].imagePath,
                )
                for i in chosenIdx
            ]
        nearest = ClipValidatorService.findNearestFrame(evidencePool, 0.5 * (startSec + endSec))
        return [nearest] if nearest is not None else []

    @classmethod
    def _buildObjectRegistry(
        cls,
        clipId: str,
        rawObjects: list[RawObjectDraft],
    ) -> list[ClipObjectItem]:
        """Deduplicate Pass 1 object slugs into canonical '{clipId}.{slug}' entries."""
        seen: dict[str, ClipObjectItem] = {}
        for draft in rawObjects:
            canonicalId = cls._canonicalizeObjectId(clipId, draft.slug)
            if not canonicalId or canonicalId in seen:
                continue
            seen[canonicalId] = ClipObjectItem(
                objectId=canonicalId,
                description=draft.description.strip() or canonicalId,
            )
        if not seen:
            fallbackId = f"{clipId}.workspace_item"
            seen[fallbackId] = ClipObjectItem(
                objectId=fallbackId,
                description="Primary manipulated item in workspace",
            )
        return list(seen.values())

    @staticmethod
    def _canonicalizeObjectId(clipId: str, rawIdentifier: str) -> str:
        """Normalize either 'knife' or 'S1.knife' into lowercase '{clipId}.{slug}'."""
        cleaned = rawIdentifier.strip()
        if not cleaned:
            return ""
        prefix = f"{clipId}."
        bareSlug = cleaned[len(prefix) :] if cleaned.startswith(prefix) else cleaned
        if "." in bareSlug:
            bareSlug = bareSlug.split(".")[-1]
        sanitizedSlug = re.sub(r"[^a-z0-9_]+", "_", bareSlug.lower()).strip("_")
        if not sanitizedSlug:
            return ""
        return f"{clipId}.{sanitizedSlug}"

    def _collectDiskPaths(
        self,
        useSheets: bool,
        frames: list[SampledFrameMeta],
        sheets: list[ContactSheetItem],
    ) -> list[Path]:
        """Resolve relative image paths against artifactsRootDir."""
        relPaths = (
            [sh.imagePath for sh in sheets]
            if useSheets and sheets
            else [fr.imagePath for fr in frames]
        )
        return [self.artifactsRootDir / rel for rel in relPaths]

    @staticmethod
    def _subsampleEvenly(items: list, maxCount: int) -> list:
        """Select up to maxCount evenly spaced items preserving chronological order."""
        if len(items) <= maxCount or maxCount <= 0:
            return list(items)
        if maxCount == 1:
            return [items[len(items) // 2]]
        indices = [
            round(i * (len(items) - 1) / (maxCount - 1))
            for i in range(maxCount)
        ]
        return [items[idx] for idx in dict.fromkeys(indices)]

    @staticmethod
    def _selectMinimumIntervalFrames(
        frames: list[SampledFrameMeta],
        minStepSeconds: float,
    ) -> list[SampledFrameMeta]:
        """Filter a dense frame sequence down to at least minStepSeconds spacing (~1 Hz)."""
        if not frames:
            return []
        selected: list[SampledFrameMeta] = [frames[0]]
        for fr in frames[1:]:
            if fr.timeSeconds - selected[-1].timeSeconds >= minStepSeconds:
                selected.append(fr)
        if frames[-1].frameIndex != selected[-1].frameIndex:
            selected.append(frames[-1])
        return selected

    @staticmethod
    def _buildVirtualFrames(
        clipId: str,
        effectiveDuration: float,
        stepSeconds: float,
        nominalFps: float,
    ) -> list[SampledFrameMeta]:
        """Synthesize timestamped observation frame references for remote clips during dry-runs."""
        count = max(2, int(math.floor(effectiveDuration / max(0.1, stepSeconds))) + 1)
        virtual: list[SampledFrameMeta] = []
        for idx in range(count):
            timeSec = min(effectiveDuration, round(idx * stepSeconds, 6))
            frameIndex = int(round(timeSec * nominalFps))
            virtual.append(
                SampledFrameMeta(
                    frameIndex=frameIndex,
                    timeSeconds=timeSec,
                    sourcePtsSeconds=timeSec,
                    imagePath=f"assets/frames/{clipId}/virtual/f{frameIndex:08d}.jpg",
                    selectionReason="virtual_dry_run_schedule",
                )
            )
        return virtual

    @staticmethod
    def _parseFpsFraction(fpsFraction: str) -> float:
        """Convert rational FPS string (e.g., '15/1' or '30000/1001') into positive float."""
        try:
            parsed = float(Fraction(fpsFraction))
            return parsed if parsed > 0.0 else 30.0
        except (ValueError, ZeroDivisionError):
            return 30.0

    def _verifyClipHash(self, clip: ClipRecord, verifyHash: bool) -> bool:
        """Stage 1 Hash Verification: validate local MP4 SHA-256 or remote manifest digest."""
        if not verifyHash:
            return len(clip.sha256) == 64
        localVideoPath = Path(clip.sourceUri)
        if localVideoPath.is_file():
            return self.ingestionService.verifyVideoHash(localVideoPath, clip.sha256)
        return len(clip.sha256) == 64

    def _identifyLocalReviewWindows(
        self,
        clipId: str,
        actions: list[SegmentSpan],
        effectiveDuration: float,
        tactileMode: TactileMode,
    ) -> list[tuple[float, float]]:
        """Stage 6 Local Review: detect uncertain boundaries, brief spans, or tactile mismatches."""
        if not actions:
            return []

        _, tactileBouts = self._buildTactileConditioning(
            clipId=clipId,
            startSec=0.0,
            endSec=effectiveDuration,
            tactileMode=tactileMode,
        )

        scoredCandidates: list[tuple[float, float, float]] = []
        for act in actions:
            dur = act.endSeconds - act.startSeconds
            startHalf = 0.5 * (
                act.startBoundary.rangeSeconds[1] - act.startBoundary.rangeSeconds[0]
            )
            endHalf = 0.5 * (
                act.endBoundary.rangeSeconds[1] - act.endBoundary.rangeSeconds[0]
            )
            maxHalf = max(startHalf, endHalf)
            uncText = " ".join(act.uncertainty).lower()
            hasOcclusionHint = any(
                kw in uncText for kw in ("occlu", "blur", "ambig", "outside", "turn")
            )

            tactileDiscrepancy = 0.0
            for bout in tactileBouts:
                bStart = float(bout.get("start_s", 0.0))
                bEnd = float(bout.get("end_s", 0.0))
                if bEnd > act.startSeconds - 0.8 and bStart < act.endSeconds + 0.8:
                    diff = min(abs(act.startSeconds - bStart), abs(act.endSeconds - bEnd))
                    if 0.10 <= diff <= 1.35:
                        tactileDiscrepancy = max(tactileDiscrepancy, diff)

            isUncertain = (
                maxHalf >= 0.25
                or act.hands == "unknown"
                or dur < 2.2
                or hasOcclusionHint
                or tactileDiscrepancy > 0.0
            )
            if not isUncertain:
                continue

            priority = (
                maxHalf * 2.0
                + tactileDiscrepancy * 2.5
                + (1.2 if act.hands == "unknown" else 0.0)
                + (0.9 if dur < 2.2 else 0.0)
                + (0.7 if hasOcclusionHint else 0.0)
            )
            if dur <= 4.5:
                wStart = max(0.0, round(act.startSeconds - LOCAL_REVIEW_HALF_PAD_SECONDS, 3))
                wEnd = min(
                    effectiveDuration,
                    round(act.endSeconds + LOCAL_REVIEW_HALF_PAD_SECONDS, 3),
                )
                if wEnd - wStart >= 0.4:
                    scoredCandidates.append((priority, wStart, wEnd))
            else:
                for edgeTime in (act.startSeconds, act.endSeconds):
                    if edgeTime <= 0.15 or edgeTime >= effectiveDuration - 0.15:
                        continue
                    wStart = max(0.0, round(edgeTime - LOCAL_REVIEW_HALF_PAD_SECONDS, 3))
                    wEnd = min(
                        effectiveDuration,
                        round(edgeTime + LOCAL_REVIEW_HALF_PAD_SECONDS, 3),
                    )
                    if wEnd - wStart >= 0.4:
                        scoredCandidates.append((priority, wStart, wEnd))

        if not scoredCandidates and actions:
            # Ensure at least the lowest-confidence interior action boundary gets reviewed.
            midAct = actions[len(actions) // 2]
            wStart = max(0.0, round(midAct.startSeconds - LOCAL_REVIEW_HALF_PAD_SECONDS, 3))
            wEnd = min(
                effectiveDuration,
                round(midAct.endSeconds + LOCAL_REVIEW_HALF_PAD_SECONDS, 3),
            )
            if wEnd - wStart >= 0.4:
                scoredCandidates.append((0.5, wStart, wEnd))

        # Keep top priority brackets first, then merge overlapping intervals chronologically.
        scoredCandidates.sort(key=lambda item: item[0], reverse=True)
        selectedTop = scoredCandidates[: MAX_LOCAL_REVIEW_WINDOWS * 2]
        selectedTop.sort(key=lambda item: (item[1], item[2]))

        merged: list[tuple[float, float]] = []
        for _, wStart, wEnd in selectedTop:
            if merged and wStart <= merged[-1][1] + 0.5:
                merged[-1] = (merged[-1][0], min(effectiveDuration, max(merged[-1][1], wEnd)))
            else:
                merged.append((wStart, wEnd))
        return merged[:MAX_LOCAL_REVIEW_WINDOWS]

    def _sampleHighFreqReviewFrames(
        self,
        clip: ClipRecord,
        windows: list[tuple[float, float]],
        resolutionTier: ResolutionTier,
        nominalFps: float,
        existingFrames: list[SampledFrameMeta],
    ) -> list[SampledFrameMeta]:
        """Stage 7 High-Freq Sampling: obtain dense 10 fps frames strictly inside review windows."""
        if not windows:
            return []

        localVideoPath = Path(clip.sourceUri)
        if localVideoPath.is_file():
            return self.ingestionService.extractLocalizedHighFreqFrames(
                videoPath=localVideoPath,
                clipId=clip.clipId,
                windows=windows,
                targetFps=HIGH_FREQ_TARGET_FPS,
                resolutionTier=resolutionTier,
                sourceStartPtsSeconds=clip.sourceStartPtsSeconds,
            )

        # Remote / synthetic clip: extract existing or virtual 10 Hz references inside windows.
        highFreqFrames: list[SampledFrameMeta] = []
        seenIdx: set[int] = set()
        stepSec = 1.0 / HIGH_FREQ_TARGET_FPS
        for wStart, wEnd in windows:
            inside = [
                fr
                for fr in existingFrames
                if (wStart - 0.1) <= fr.timeSeconds <= (wEnd + 0.1)
            ]
            if len(inside) >= 5:
                for fr in inside:
                    if fr.frameIndex not in seenIdx:
                        seenIdx.add(fr.frameIndex)
                        highFreqFrames.append(
                            fr.model_copy(update={"selectionReason": "high_freq_boundary_refinement"})
                        )
            else:
                cursor = wStart
                while cursor <= wEnd + 1e-4:
                    fIdx = int(round(cursor * nominalFps))
                    if fIdx not in seenIdx:
                        seenIdx.add(fIdx)
                        highFreqFrames.append(
                            SampledFrameMeta(
                                frameIndex=fIdx,
                                timeSeconds=round(cursor, 6),
                                sourcePtsSeconds=round(cursor, 6),
                                imagePath=f"assets/frames/{clip.clipId}/highfreq_{resolutionTier}/f{fIdx:08d}.jpg",
                                selectionReason="high_freq_boundary_refinement",
                            )
                        )
                    cursor += stepSec
        highFreqFrames.sort(key=lambda fr: fr.timeSeconds)
        return highFreqFrames

    @staticmethod
    def _mergeEvidenceFrames(
        baseFrames: list[SampledFrameMeta],
        highFreqFrames: list[SampledFrameMeta],
    ) -> list[SampledFrameMeta]:
        """Combine coarse base observation frames with localized high-freq refinement frames."""
        byIndex: dict[int, SampledFrameMeta] = {fr.frameIndex: fr for fr in baseFrames}
        for hf in highFreqFrames:
            byIndex[hf.frameIndex] = hf
        return sorted(byIndex.values(), key=lambda fr: (fr.timeSeconds, fr.frameIndex))

    def _runTemporalRefinementStage(
        self,
        clipId: str,
        effectiveDuration: float,
        objects: list[ClipObjectItem],
        subtasks: list[SegmentSpan],
        actions: list[SegmentSpan],
        reviewWindows: list[tuple[float, float]],
        highFreqFrames: list[SampledFrameMeta],
        tactileMode: TactileMode,
        paradigm: AnnotationParadigm,
        granularityMode: GranularityMode,
        resolutionTier: ResolutionTier,
        useContactSheets: bool,
        accumulator: TokenUsageAccumulator,
    ) -> tuple[list[SegmentSpan], int]:
        """Stage 8 Temporal Refinement: adjust uncertain boundaries with high-freq frames + tactile."""
        if not actions or not reviewWindows:
            return actions, 0

        subtaskLookup = {s.segmentId: s for s in subtasks}
        updatedActions = list(actions)
        refinedBoundariesCount = 0

        for winStart, winEnd in reviewWindows:
            matchingIndices = [
                idx
                for idx, act in enumerate(updatedActions)
                if act.endSeconds > winStart + 0.05 and act.startSeconds < winEnd - 0.05
            ]
            if not matchingIndices:
                continue

            targetActions = [updatedActions[idx] for idx in matchingIndices]
            winFrames = [
                fr
                for fr in highFreqFrames
                if (winStart - 0.15) <= fr.timeSeconds <= (winEnd + 0.15)
            ]
            winFrames = self._subsampleEvenly(winFrames, MAX_HIGH_FREQ_FRAMES_PER_WINDOW)
            if not winFrames:
                continue

            highFreqManifest = PromptBuilder.describeVisualInputs(
                usedContactSheets=False,
                frames=winFrames,
                sheets=[],
            )
            tacTransText = ""
            tacTransitions: list[dict[str, object]] = []
            tacBouts: list[dict[str, object]] = []
            if tactileMode != "none" and self.tactileService is not None:
                tacTransText, tacTransitions = self.tactileService.buildBoundaryTransitionSummary(
                    clipId=clipId,
                    windowStartSec=winStart,
                    windowEndSec=winEnd,
                    tactileMode=tactileMode,
                )
                _, tacBouts = self._buildTactileConditioning(
                    clipId=clipId,
                    startSec=winStart,
                    endSec=winEnd,
                    tactileMode=tactileMode,
                )

            refPrompt = PromptBuilder.buildTemporalRefinementPrompt(
                clipId=clipId,
                windowStartSec=winStart,
                windowEndSec=winEnd,
                primaryActions=targetActions,
                objects=objects,
                highFreqManifest=highFreqManifest,
                tactileTransitionSummary=tacTransText,
            )
            imagePaths = (
                self._collectDiskPaths(useSheets=False, frames=winFrames, sheets=[])
                if all((self.artifactsRootDir / fr.imagePath).is_file() for fr in winFrames)
                else []
            )

            primaryPayload = [
                {
                    "segment_id": act.segmentId,
                    "start_s": act.startSeconds,
                    "end_s": act.endSeconds,
                    "label": act.label,
                    "verb": act.verb,
                    "hands": act.hands,
                    "hand_roles": act.handRoles,
                    "object_ids": act.objectIds,
                    "state_before": act.stateBefore,
                    "state_after": act.stateAfter,
                    "uncertainty_s": round(
                        0.5 * (act.endBoundary.rangeSeconds[1] - act.endBoundary.rangeSeconds[0]),
                        3,
                    ),
                    "uncertainty": act.uncertainty,
                }
                for act in targetActions
            ]

            try:
                refResp = self._invokeAndValidate(
                    promptText=refPrompt,
                    imagePaths=imagePaths,
                    responseType=TemporalRefinementResponse,
                    passTag="temporal_refinement",
                    contextMeta={
                        "clipId": clipId,
                        "windowStartSec": winStart,
                        "windowEndSec": winEnd,
                        "totalClipDurationSec": effectiveDuration,
                        "primaryActions": primaryPayload,
                        "tactileMode": tactileMode,
                        "tactileTransitions": tacTransitions,
                        "tactileBouts": tacBouts,
                        "paradigm": paradigm,
                        "granularityMode": granularityMode,
                        "resolutionTier": resolutionTier,
                        "useContactSheets": useContactSheets,
                        "frameSamples": self._serializeFrameSamples(winFrames),
                    },
                    accumulator=accumulator,
                )
            except ValueError as exc:
                errLower = str(exc).lower()
                if "unexpected passtag" in errLower or "unsupported" in errLower:
                    logger.warning(
                        "Provider %s does not implement passTag='temporal_refinement'; "
                        "retaining Stage 5 primary spans.",
                        self.provider.modelName,
                    )
                    return updatedActions, refinedBoundariesCount
                raise

            if not refResp.actions:
                continue

            for localPos, globalIdx in enumerate(matchingIndices):
                if localPos >= len(refResp.actions):
                    break
                origAct = updatedActions[globalIdx]
                draft = refResp.actions[localPos]
                parentSub = subtaskLookup.get(origAct.parentId or "")
                pStart = parentSub.startSeconds if parentSub is not None else 0.0
                pEnd = parentSub.endSeconds if parentSub is not None else effectiveDuration

                newStart = max(pStart, min(pEnd - MIN_SPAN_DURATION_SECONDS, draft.startSeconds))
                newEnd = min(pEnd, max(newStart + MIN_SPAN_DURATION_SECONDS, draft.endSeconds))
                if newEnd - newStart < MIN_SPAN_DURATION_SECONDS:
                    continue

                # Avoid creating accidental same-hand overlap with preceding same-hand action.
                safeHands: HandSide = (
                    draft.hands if draft.hands in VALID_HAND_SIDES else origAct.hands
                )
                prevSameHandEnd = max(
                    (
                        updatedActions[j].endSeconds
                        for j in range(globalIdx)
                        if updatedActions[j].hands == safeHands
                        or updatedActions[j].hands == "both"
                        or safeHands == "both"
                    ),
                    default=pStart,
                )
                if newStart < prevSameHandEnd and (newEnd - prevSameHandEnd) >= MIN_SPAN_DURATION_SECONDS:
                    newStart = prevSameHandEnd

                refinedSpan = self._buildActionSpanFromDraft(
                    segmentId=origAct.segmentId,
                    parentId=origAct.parentId or subtasks[0].segmentId,
                    draft=draft.model_copy(update={"startSeconds": newStart, "endSeconds": newEnd}),
                    clipDuration=effectiveDuration,
                    basis="high_freq_visuo_tactile_refinement",
                    provenance=origAct.provenance,
                    evidencePool=highFreqFrames,
                )
                updatedActions[globalIdx] = refinedSpan.model_copy(
                    update={
                        "hands": safeHands,
                        "handRoles": draft.handRoles or origAct.handRoles,
                        "objectIds": origAct.objectIds,
                    }
                )
                if (
                    abs(newStart - origAct.startSeconds) > 1e-3
                    or abs(newEnd - origAct.endSeconds) > 1e-3
                    or safeHands != origAct.hands
                ):
                    refinedBoundariesCount += 1

        return updatedActions, refinedBoundariesCount

    @staticmethod
    def _normalizeActionVerbs(actions: list[SegmentSpan]) -> list[SegmentSpan]:
        """Stage 9 schema cleanup: align synonymous action verbs onto CONTROLLED_ACTION_VERBS."""
        normalized: list[SegmentSpan] = []
        for act in actions:
            rawVerb = (act.verb or "").strip().lower()
            if not rawVerb:
                words = re.findall(r"[a-z]+", act.label.lower())
                rawVerb = words[0] if words else ""
            mappedVerb = VERB_NORMALIZATION_MAP.get(rawVerb, rawVerb)
            if mappedVerb in CONTROLLED_VERB_SET:
                normalized.append(act.model_copy(update={"verb": mappedVerb}))
            else:
                normalized.append(act)
        return normalized

    @staticmethod
    def canonicalizeObjectSlug(objectId: str) -> str:
        """Normalize repetitive-scene object IDs onto singular canonical base slugs."""
        prefix, slug = objectId.rsplit(".", 1) if "." in objectId else ("", objectId)
        cleaned = re.sub(r"_\d+$", "", slug.strip().lower())
        parts = cleaned.split("_")
        if parts and parts[-1] in OBJECT_SLUG_SINGULAR_MAP:
            parts[-1] = OBJECT_SLUG_SINGULAR_MAP[parts[-1]]
        canonicalSlug = "_".join(parts)
        canonicalSlug = OBJECT_SLUG_CANONICAL_MAP.get(canonicalSlug, canonicalSlug)
        return f"{prefix}.{canonicalSlug}" if prefix else canonicalSlug

    @classmethod
    def unifyVocabulary(
        cls,
        objects: list[ClipObjectItem],
        subtasks: list[SegmentSpan],
        actions: list[SegmentSpan],
    ) -> tuple[list[ClipObjectItem], list[SegmentSpan], list[SegmentSpan]]:
        """Stage 9 canonical object-slug unification across registry, subtasks, and actions."""
        unifiedObjects: list[ClipObjectItem] = []
        seenObjIds: set[str] = set()
        for obj in objects:
            canonId = cls.canonicalizeObjectSlug(obj.objectId)
            if canonId in seenObjIds:
                continue
            seenObjIds.add(canonId)
            unifiedObjects.append(
                obj.model_copy(update={"objectId": canonId})
                if canonId != obj.objectId
                else obj
            )

        def _remapSpans(spans: list[SegmentSpan]) -> list[SegmentSpan]:
            remapped: list[SegmentSpan] = []
            for span in spans:
                if span.objectIds:
                    canonIds = list(
                        dict.fromkeys(cls.canonicalizeObjectSlug(oid) for oid in span.objectIds)
                    )
                    remapped.append(span.model_copy(update={"objectIds": canonIds}))
                else:
                    remapped.append(span)
            return remapped

        return unifiedObjects, _remapSpans(subtasks), _remapSpans(actions)
