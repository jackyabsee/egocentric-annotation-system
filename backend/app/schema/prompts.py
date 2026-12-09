"""Structured VLM response schemas and content-driven prompt templates following TRS ego-atlas v0.3.0."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schema.annotations import (
    ClipObjectItem,
    ContactSheetItem,
    HandSide,
    SampledFrameMeta,
    SegmentSpan,
)

# Controlled action verb vocabulary reverse-engineered from TRS ego-atlas v0.3.0 plus cooking/cleaning primitives.
CONTROLLED_ACTION_VERBS: tuple[str, ...] = (
    "adjust",
    "approach",
    "bring",
    "carry",
    "clear",
    "close",
    "cut",
    "draw",
    "fold",
    "fry",
    "gather",
    "grasp",
    "hold",
    "lift",
    "make",
    "move",
    "open",
    "peel",
    "place",
    "pour",
    "press",
    "pull",
    "push",
    "put",
    "reach",
    "release",
    "remove",
    "reposition",
    "rest",
    "resume",
    "return",
    "rinse",
    "scoop",
    "scrape",
    "season",
    "set",
    "slice",
    "slide",
    "stir",
    "sweep",
    "take",
    "tend",
    "tuck",
    "turn",
    "unfold",
    "wipe",
    "work",
)


class RawObjectDraft(BaseModel):
    """VLM output item representing a clip-scoped object in Pass 1."""

    model_config = ConfigDict(extra="ignore")

    slug: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class OverviewPassResponse(BaseModel):
    """Structured output returned by Pass 1 (Clip Overview & Object Registry)."""

    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., min_length=1)
    observedActivity: str = Field(default="")
    inferredGoal: str = Field(default="")
    visibleOutcome: str = Field(default="")
    taskSuccess: str = Field(default="unknown")
    unknowns: list[str] = Field(default_factory=list)
    objects: list[RawObjectDraft] = Field(default_factory=list)


class RawSubtaskDraft(BaseModel):
    """Content-driven functional subtask span emitted during stage partitioning."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    label: str = Field(..., min_length=1)
    objectIds: list[str] = Field(default_factory=list, alias="object_ids")
    uncertaintySeconds: float = Field(default=0.75, alias="uncertainty_s", ge=0.0)


class SubtaskPartitionResponse(BaseModel):
    """Structured output returned by Pass 2 (Content-Driven Subtask Partition)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    subtasks: list[RawSubtaskDraft] = Field(default_factory=list)


class RawActionDraft(BaseModel):
    """Content-driven bimanual or concurrent overlap action span."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    startSeconds: float = Field(..., alias="start_s", ge=0.0)
    endSeconds: float = Field(..., alias="end_s", gt=0.0)
    label: str = Field(..., min_length=1)
    verb: str | None = Field(default=None)
    hands: HandSide = Field(default="unknown")
    handRoles: dict[str, str] = Field(default_factory=dict, alias="hand_roles")
    objectIds: list[str] = Field(default_factory=list, alias="object_ids")
    stateBefore: str | None = Field(default=None, alias="state_before")
    stateAfter: str | None = Field(default=None, alias="state_after")
    uncertaintySeconds: float = Field(default=0.35, alias="uncertainty_s", ge=0.0)
    uncertaintyNotes: list[str] = Field(default_factory=list, alias="uncertainty")


class SubtaskActionBurstResponse(BaseModel):
    """Structured output returned by Pass 3 for a single parent subtask."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    actions: list[RawActionDraft] = Field(default_factory=list)


class SinglePassContentResponse(BaseModel):
    """Joint content-driven subtask and action spans emitted by a single-pass VLM."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    subtasks: list[RawSubtaskDraft] = Field(default_factory=list)
    actions: list[RawActionDraft] = Field(default_factory=list)


class TemporalRefinementResponse(BaseModel):
    """Refined action boundary drafts returned by Stage 8 Temporal Refinement."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    actions: list[RawActionDraft] = Field(default_factory=list)


class PromptBuilder:
    """Constructs TRS-aligned, content-driven multimodal prompts for VLM and Agent passes."""

    @staticmethod
    def describeVisualInputs(
        usedContactSheets: bool,
        frames: list[SampledFrameMeta],
        sheets: list[ContactSheetItem],
    ) -> str:
        """Format exact timestamp manifest of attached observation frames or Contact Sheets."""
        if usedContactSheets and sheets:
            lines = [
                "Each attached image is a composite Contact Sheet tiling chronological observation "
                "frames left-to-right, top-to-bottom. Every tile has a top header bar formatted as "
                "'#tile | f<frame_index> | <time_s>s'. Use these frame timestamps ONLY as visual "
                "evidence to locate when content transitions occur—NEVER divide intervals into fixed "
                "frame or second blocks."
            ]
            for idx, sheet in enumerate(sheets):
                lines.append(
                    f"- Image {idx + 1}: Contact Sheet #{sheet.sheetIndex} "
                    f"({sheet.gridColumns}x{sheet.gridRows}), covering "
                    f"{sheet.startSeconds:.2f}s to {sheet.endSeconds:.2f}s "
                    f"({len(sheet.tileFrames)} tiles)."
                )
            return "\n".join(lines)

        lines = [
            "Attached images are ordered visual evidence frames (use their timestamps solely to "
            "locate genuine content transitions—NEVER slice intervals by fixed frames or seconds):"
        ]
        for idx, frame in enumerate(frames):
            lines.append(
                f"- Image {idx + 1}: frame_index={frame.frameIndex}, "
                f"time_s={frame.timeSeconds:.3f}s"
            )
        return "\n".join(lines)

    @classmethod
    def buildOverviewPrompt(
        cls,
        clipId: str,
        durationSeconds: float,
        visualManifest: str,
    ) -> str:
        """Build Pass 1 global task summary and object-registry prompt."""
        return (
            f"You are annotating egocentric manipulation recording '{clipId}' "
            f"(duration {durationSeconds:.3f}s) following The Robotics Stack (ego-atlas v0.3.0) "
            "epistemic task-level standard.\n\n"
            f"{visualManifest}\n\n"
            "Rules:\n"
            "1. Describe only visually supported facts; list occlusions, out-of-frame actions, or "
            "unverified goal assumptions inside 'unknowns'.\n"
            "2. Identify all manipulated tools, containers, surfaces, and ingredients in 'objects' "
            "using singular canonical lowercase slugs without trailing numeric suffixes for "
            "repetitive lookalike items (e.g., 'snack_pack', 'shipping_carton', 'wooden_panel', "
            "'screwdriver', 'knife', 'board').\n"
            "Return strict JSON matching schema:\n"
            '{"title": str, "observedActivity": str, "inferredGoal": str, '
            '"visibleOutcome": str, "taskSuccess": "unknown"|"yes"|"partial"|"no", '
            '"unknowns": [str], "objects": [{"slug": str, "description": str}]}'
        )

    @classmethod
    def buildSubtaskPartitionPrompt(
        cls,
        clipId: str,
        windowStartSec: float,
        windowEndSec: float,
        objects: list[ClipObjectItem],
        visualManifest: str,
    ) -> str:
        """Build Pass 2 content-driven subtask stage partitioning prompt."""
        objCatalog = ", ".join(f"{o.objectId} ({o.description})" for o in objects)
        return (
            f"Partition interval [{windowStartSec:.3f}s, {windowEndSec:.3f}s) of egocentric "
            f"clip '{clipId}' into contiguous, non-overlapping functional subtasks driven strictly "
            "by changes in the video content.\n"
            f"Known object IDs: [{objCatalog}]\n\n"
            f"{visualManifest}\n\n"
            "Rules:\n"
            f"1. Subtasks MUST cover [{windowStartSec:.3f}, {windowEndSec:.3f}) without gaps or overlaps.\n"
            "2. Determine every start_s and end_s strictly from visible functional stage transitions "
            "in the video content (subtasks may last 1.5s or 35s+ depending on the manipulation); "
            "NEVER slice into uniform second or frame intervals.\n"
            "3. Only reference object_ids from the known object list.\n"
            "Return strict JSON:\n"
            '{"subtasks": [{"start_s": float, "end_s": float, "label": str, '
            '"object_ids": [str], "uncertainty_s": float}]}'
        )

    @classmethod
    def buildActionBurstPrompt(
        cls,
        clipId: str,
        subtaskId: str,
        subtaskLabel: str,
        subtaskStartSec: float,
        subtaskEndSec: float,
        objects: list[ClipObjectItem],
        visualManifest: str,
    ) -> str:
        """Build Pass 3 content-driven bimanual & concurrent overlap action extraction prompt."""
        objCatalog = ", ".join(f"{o.objectId} ({o.description})" for o in objects)
        verbsStr = ", ".join(CONTROLLED_ACTION_VERBS)
        return (
            f"Extract content-driven bimanual actions inside subtask '{subtaskId}' "
            f"('{subtaskLabel}', [{subtaskStartSec:.3f}s, {subtaskEndSec:.3f}s)) of clip '{clipId}' "
            "following The Robotics Stack (ego-atlas v0.3.0) schema.\n"
            f"Known object IDs: [{objCatalog}]\n"
            f"Preferred verb vocabulary: [{verbsStr}]\n\n"
            f"{visualManifest}\n\n"
            "Rules:\n"
            f"1. Every action MUST satisfy {subtaskStartSec:.3f} <= start_s < end_s <= {subtaskEndSec:.3f}.\n"
            "2. Define start_s and end_s strictly by when the physical action visibly begins and ends "
            "in the video content—NEVER partition into fixed frame counts or fixed second blocks, and "
            "group continuous repetitive strokes (e.g., chopping or stirring) into one coherent span.\n"
            "3. Distinguish 'left', 'right', 'both', or 'unknown' (anatomical first-person perspective):\n"
            "   - Use 'both' when both hands jointly perform one shared action (e.g., carrying a plate).\n"
            "   - Emit TWO concurrent overlapping action spans (one 'left' and one 'right') when the two "
            "hands perform distinct verbs simultaneously (e.g., left hand holds/feeds item while right "
            "hand cuts with knife).\n"
            "4. Leave non-manipulation pauses unannotated rather than inventing filler actions.\n"
            "5. Populate 'state_before' and 'state_after' when a visible object state change occurs.\n"
            "Return strict JSON:\n"
            '{"actions": [{"start_s": float, "end_s": float, "label": str, "verb": str, '
            '"hands": "left"|"right"|"both"|"unknown", "hand_roles": {"left"?: str, "right"?: str}, '
            '"object_ids": [str], "state_before": str|null, "state_after": str|null, '
            '"uncertainty_s": float, "uncertainty": [str]}]}'
        )

    @classmethod
    def buildSinglePassContentPrompt(
        cls,
        clipId: str,
        windowStartSec: float,
        windowEndSec: float,
        objects: list[ClipObjectItem],
        visualManifest: str,
    ) -> str:
        """Build single-pass content-driven joint subtask + bimanual action prompt."""
        objCatalog = ", ".join(f"{o.objectId} ({o.description})" for o in objects)
        verbsStr = ", ".join(CONTROLLED_ACTION_VERBS)
        return (
            f"Annotate interval [{windowStartSec:.3f}s, {windowEndSec:.3f}s) of egocentric "
            f"recording '{clipId}' into content-driven subtasks and nested bimanual actions "
            "following The Robotics Stack (ego-atlas v0.3.0) schema.\n"
            f"Known object IDs: [{objCatalog}]\n"
            f"Preferred verb vocabulary: [{verbsStr}]\n\n"
            f"{visualManifest}\n\n"
            "Rules:\n"
            f"1. 'subtasks' MUST form a complete, gapless partition of [{windowStartSec:.3f}, {windowEndSec:.3f}).\n"
            "2. Every interval [start_s, end_s) MUST depend strictly on visible transitions in the "
            "video content—NEVER divide time into fixed seconds or fixed frame counts.\n"
            "3. 'actions' MUST sit inside their parent subtask interval; emit concurrent overlapping "
            "'left' and 'right' actions when both hands perform distinct roles simultaneously, and "
            "leave idle intervals without filler actions.\n"
            "Return strict JSON:\n"
            '{"subtasks": [{"start_s": float, "end_s": float, "label": str, '
            '"object_ids": [str], "uncertainty_s": float}], '
            '"actions": [{"start_s": float, "end_s": float, "label": str, "verb": str, '
            '"hands": "left"|"right"|"both"|"unknown", "hand_roles": {"left"?: str, "right"?: str}, '
            '"object_ids": [str], "state_before": str|null, "state_after": str|null, '
            '"uncertainty_s": float, "uncertainty": [str]}]}'
        )

    @classmethod
    def buildTemporalRefinementPrompt(
        cls,
        clipId: str,
        windowStartSec: float,
        windowEndSec: float,
        primaryActions: list[SegmentSpan],
        objects: list[ClipObjectItem],
        highFreqManifest: str,
        tactileTransitionSummary: str,
    ) -> str:
        """Build Stage 8 localized high-frequency visuo-tactile boundary refinement prompt."""
        objCatalog = ", ".join(f"{o.objectId} ({o.description})" for o in objects)
        verbsStr = ", ".join(CONTROLLED_ACTION_VERBS)
        actionSummaryLines = [
            (
                f"- {act.segmentId}: [{act.startSeconds:.3f}s, {act.endSeconds:.3f}s) | "
                f"verb={act.verb or 'adjust'} | hands={act.hands} | label={act.label}"
            )
            for act in primaryActions
        ]
        actionsBlock = "\n".join(actionSummaryLines) or "- (none)"
        tactileBlock = (
            f"\n\nSynchronized 2x11 Tactile Transitions:\n{tactileTransitionSummary}"
            if tactileTransitionSummary
            else ""
        )
        return (
            f"Perform Stage 8 Temporal Refinement inside Local Review window "
            f"[{windowStartSec:.3f}s, {windowEndSec:.3f}s) of clip '{clipId}'.\n"
            f"Known object IDs: [{objCatalog}]\n"
            f"Controlled verb vocabulary: [{verbsStr}]\n\n"
            f"Primary action drafts needing boundary/hand verification:\n{actionsBlock}\n\n"
            f"High-frequency localized visual frames:\n{highFreqManifest}"
            f"{tactileBlock}\n\n"
            "Rules:\n"
            f"1. Refine every start_s and end_s within [{windowStartSec:.3f}, {windowEndSec:.3f}] "
            "to match exact physical contact onset/offset and tool-stroke transitions.\n"
            "2. Use filtered/calibrated 2x11 tactile contact evidence (if provided) to resolve visual "
            "self-occlusion, recover lateral finger-edge contacts, and disambiguate 'left', "
            "'right', 'both', or concurrent overlapping bimanual roles—always preserve sustained "
            "'both' bimanual holds against brief single-hand palmar pressure dips.\n"
            "3. Map every action verb to the controlled verb vocabulary.\n"
            "Return strict JSON:\n"
            '{"actions": [{"start_s": float, "end_s": float, "label": str, "verb": str, '
            '"hands": "left"|"right"|"both"|"unknown", "hand_roles": {"left"?: str, "right"?: str}, '
            '"object_ids": [str], "state_before": str|null, "state_after": str|null, '
            '"uncertainty_s": float, "uncertainty": [str]}]}'
        )
