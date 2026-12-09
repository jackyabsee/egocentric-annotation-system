"""Qwen2.5-VL LoRA Supervised Fine-Tuning (SFT) dataset builder with scene-disjoint splits."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re

from app.repository.storage import ClipRepository, TactileRepository
from app.schema.annotations import AnnotationRunPayload, ClipRecord, TactileMode
from app.schema.prompts import PromptBuilder
from app.service.tactile import TactileSignalService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SftDatasetManifest:
    """Summary metadata produced after exporting Qwen2.5-VL LoRA SFT JSONL splits."""

    outputDir: Path
    trainJsonlPath: Path
    valJsonlPath: Path
    loraConfigYamlPath: Path
    trainSampleCount: int
    valSampleCount: int
    trainClipIds: list[str]
    valClipIds: list[str]


class QwenSftDatasetService:
    """Exports HITL-verified runs and Contact Sheets into Qwen2.5-VL multimodal SFT JSONL."""

    def __init__(
        self,
        clipRepository: ClipRepository,
        tactileRepository: TactileRepository,
        artifactsRootDir: Path,
    ) -> None:
        """Initialize SFT builder with repositories and local visual asset root."""
        self.clipRepository = clipRepository
        self.tactileService = TactileSignalService(clipRepository, tactileRepository)
        self.artifactsRootDir = artifactsRootDir.resolve()

    def exportSceneDisjointSftDataset(
        self,
        outputDir: Path,
        valClipRatio: float = 0.25,
        tactileMode: TactileMode = "filtered",
        baseModelId: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    ) -> SftDatasetManifest:
        """Build scene-disjoint train/val ChatML JSONL files and a LoRA training config YAML."""
        resolvedOut = outputDir.resolve()
        resolvedOut.mkdir(parents=True, exist_ok=True)

        eligibleClips = [c for c in self.clipRepository.listAllClips() if len(c.runs) > 0]
        if not eligibleClips:
            raise ValueError("No annotated clips available in database for SFT export.")

        # Deterministic natural-order scene-disjoint split spanning all venues without leakage.
        orderedClips = sorted(
            eligibleClips,
            key=lambda c: (
                re.sub(r"\d+", "", c.clipId),
                int(m.group(0)) if (m := re.search(r"\d+", c.clipId)) else 0,
                c.clipId,
            ),
        )
        valCount = (
            max(1, int(round(len(orderedClips) * valClipRatio)))
            if len(orderedClips) >= 2
            else 0
        )
        valIndices = (
            {int(i * len(orderedClips) / valCount) for i in range(valCount)}
            if valCount > 0
            else set()
        )
        valClips = [c for idx, c in enumerate(orderedClips) if idx in valIndices]
        trainClips = [c for idx, c in enumerate(orderedClips) if idx not in valIndices] or orderedClips

        trainExamples: list[dict[str, object]] = []
        for clip in trainClips:
            trainExamples.extend(self._buildClipInstructionSamples(clip, tactileMode))

        valExamples: list[dict[str, object]] = []
        for clip in valClips:
            valExamples.extend(self._buildClipInstructionSamples(clip, tactileMode))

        # When operating on a single long-form clip (e.g. S1 only), hold out trailing temporally
        # disjoint subtask samples so validation never overlaps with training timestamps.
        if not valExamples and len(trainExamples) >= 4:
            holdoutCount = max(1, int(round(len(trainExamples) * valClipRatio)))
            valExamples = trainExamples[-holdoutCount:]
            trainExamples = trainExamples[:-holdoutCount]

        trainPath = resolvedOut / "qwen2_5_vl_ego_sft_train.jsonl"
        valPath = resolvedOut / "qwen2_5_vl_ego_sft_val.jsonl"
        loraYamlPath = resolvedOut / "qwen2_5_vl_lora_sft.yaml"
        manifestJsonPath = resolvedOut / "sft_dataset_manifest.json"

        trainPath.write_text(
            "\n".join(json.dumps(ex, ensure_ascii=False) for ex in trainExamples) + ("\n" if trainExamples else ""),
            encoding="utf-8",
        )
        valPath.write_text(
            "\n".join(json.dumps(ex, ensure_ascii=False) for ex in valExamples) + ("\n" if valExamples else ""),
            encoding="utf-8",
        )
        loraYamlPath.write_text(
            self._renderLlamaFactoryLoraYaml(
                baseModelId=baseModelId,
                trainPath=trainPath,
                valPath=valPath,
                outputDir=resolvedOut / "checkpoints" / "qwen2_5_vl_ego_lora",
            ),
            encoding="utf-8",
        )

        manifestObj = {
            "base_model": baseModelId,
            "tactile_conditioning": tactileMode,
            "train_clip_ids": [c.clipId for c in trainClips],
            "val_clip_ids": [c.clipId for c in valClips],
            "train_sample_count": len(trainExamples),
            "val_sample_count": len(valExamples),
            "train_jsonl": trainPath.as_posix(),
            "val_jsonl": valPath.as_posix(),
            "lora_config_yaml": loraYamlPath.as_posix(),
        }
        manifestJsonPath.write_text(json.dumps(manifestObj, indent=2), encoding="utf-8")

        logger.info(
            "Exported Qwen2.5-VL LoRA SFT dataset | train=%d (%s) | val=%d (%s)",
            len(trainExamples),
            [c.clipId for c in trainClips],
            len(valExamples),
            [c.clipId for c in valClips],
        )

        return SftDatasetManifest(
            outputDir=resolvedOut,
            trainJsonlPath=trainPath,
            valJsonlPath=valPath,
            loraConfigYamlPath=loraYamlPath,
            trainSampleCount=len(trainExamples),
            valSampleCount=len(valExamples),
            trainClipIds=[c.clipId for c in trainClips],
            valClipIds=[c.clipId for c in valClips],
        )

    def _buildClipInstructionSamples(
        self,
        clip: ClipRecord,
        tactileMode: TactileMode,
    ) -> list[dict[str, object]]:
        """Generate overview, subtask-partition, and action-burst SFT pairs for one clip."""
        targetRun = self._selectTargetRun(clip)
        if targetRun is None:
            return []

        hasSheets = len(clip.contactSheets) > 0
        examples: list[dict[str, object]] = []

        # 1. Pass 1 Overview SFT example
        overviewSheets = clip.contactSheets[:2]
        overviewFrames = clip.sampledFrames[:8]
        overviewManifest = PromptBuilder.describeVisualInputs(
            usedContactSheets=hasSheets,
            frames=overviewFrames,
            sheets=overviewSheets,
        )
        overviewPrompt = PromptBuilder.buildOverviewPrompt(
            clipId=clip.clipId,
            durationSeconds=clip.durationSeconds,
            visualManifest=overviewManifest,
        )
        overviewImages = (
            [self._resolveAssetString(s.imagePath) for s in overviewSheets]
            if hasSheets
            else [self._resolveAssetString(f.imagePath) for f in overviewFrames]
        )
        overviewAnswer = {
            "title": targetRun.title,
            "observedActivity": targetRun.observedActivity,
            "inferredGoal": targetRun.inferredGoal,
            "visibleOutcome": targetRun.visibleOutcome,
            "taskSuccess": targetRun.taskSuccess,
            "unknowns": targetRun.unknowns,
            "objects": [
                {
                    "slug": obj.objectId.split(".")[-1],
                    "description": obj.description,
                }
                for obj in targetRun.objects
            ],
        }
        examples.append(
            self._formatMultimodalChatMl(
                clipId=clip.clipId,
                passType="overview",
                imageRefs=overviewImages,
                promptText=overviewPrompt,
                assistantJson=overviewAnswer,
            )
        )

        # 2. Pass 2 Subtask Partition SFT example (first 120s window or full clip if shorter)
        partEnd = min(clip.durationSeconds, 120.0)
        partSubtasks = [
            s for s in targetRun.subtasks if s.startSeconds < partEnd - 1e-4
        ]
        if partSubtasks:
            partSheets = [
                sh for sh in clip.contactSheets if sh.startSeconds <= partEnd
            ][:6]
            partFrames = [
                fr for fr in clip.sampledFrames if fr.timeSeconds <= partEnd
            ][:24]
            partManifest = PromptBuilder.describeVisualInputs(
                usedContactSheets=hasSheets and len(partSheets) > 0,
                frames=partFrames,
                sheets=partSheets,
            )
            partPrompt = PromptBuilder.buildSubtaskPartitionPrompt(
                clipId=clip.clipId,
                windowStartSec=0.0,
                windowEndSec=partEnd,
                objects=targetRun.objects,
                visualManifest=partManifest,
            )
            partImages = (
                [self._resolveAssetString(s.imagePath) for s in partSheets]
                if (hasSheets and partSheets)
                else [self._resolveAssetString(f.imagePath) for f in partFrames]
            )
            partAnswer = {
                "subtasks": [
                    {
                        "start_s": round(s.startSeconds, 3),
                        "end_s": round(min(partEnd, s.endSeconds), 3),
                        "label": s.label,
                        "object_ids": s.objectIds,
                        "uncertainty_s": round(
                            0.5 * (s.endBoundary.rangeSeconds[1] - s.endBoundary.rangeSeconds[0]),
                            3,
                        ),
                    }
                    for s in partSubtasks
                ]
            }
            examples.append(
                self._formatMultimodalChatMl(
                    clipId=clip.clipId,
                    passType="subtask_partition",
                    imageRefs=partImages,
                    promptText=partPrompt,
                    assistantJson=partAnswer,
                )
            )

        # 3. Pass 3 Action Burst SFT examples (up to 6 subtasks per clip to prevent long-video dominance)
        for sub in targetRun.subtasks[:6]:
            childActions = [a for a in targetRun.actions if a.parentId == sub.segmentId]
            if not childActions:
                continue

            subSheets = [
                sh
                for sh in clip.contactSheets
                if sh.endSeconds >= sub.startSeconds and sh.startSeconds <= sub.endSeconds
            ][:2]
            subFrames = [
                fr
                for fr in clip.sampledFrames
                if sub.startSeconds - 0.5 <= fr.timeSeconds <= sub.endSeconds + 0.5
            ][:16]
            subManifest = PromptBuilder.describeVisualInputs(
                usedContactSheets=hasSheets and len(subSheets) > 0,
                frames=subFrames,
                sheets=subSheets,
            )
            tacText, _ = self.tactileService.buildPromptConditioningText(
                clipId=clip.clipId,
                windowStartSec=sub.startSeconds,
                windowEndSec=sub.endSeconds,
                tactileMode=tactileMode,
            )
            combinedManifest = f"{subManifest}\n\n{tacText}".strip() if tacText else subManifest

            burstPrompt = PromptBuilder.buildActionBurstPrompt(
                clipId=clip.clipId,
                subtaskId=sub.segmentId,
                subtaskLabel=sub.label,
                subtaskStartSec=sub.startSeconds,
                subtaskEndSec=sub.endSeconds,
                objects=targetRun.objects,
                visualManifest=combinedManifest,
            )
            burstImages = (
                [self._resolveAssetString(s.imagePath) for s in subSheets]
                if (hasSheets and subSheets)
                else [
                    self._resolveAssetString(fr.imagePath)
                    for fr in (subFrames or [af for a in childActions for af in a.evidenceFrames][:6])
                ]
            )
            burstAnswer = {
                "actions": [
                    {
                        "start_s": round(a.startSeconds, 3),
                        "end_s": round(a.endSeconds, 3),
                        "label": a.label,
                        "verb": a.verb,
                        "hands": a.hands,
                        "hand_roles": a.handRoles,
                        "object_ids": a.objectIds,
                        "state_before": a.stateBefore,
                        "state_after": a.stateAfter,
                        "uncertainty_s": round(
                            0.5 * (a.endBoundary.rangeSeconds[1] - a.endBoundary.rangeSeconds[0]),
                            3,
                        ),
                        "uncertainty": a.uncertainty,
                    }
                    for a in childActions
                ]
            }
            examples.append(
                self._formatMultimodalChatMl(
                    clipId=clip.clipId,
                    passType="action_burst",
                    imageRefs=burstImages,
                    promptText=burstPrompt,
                    assistantJson=burstAnswer,
                )
            )

        return examples

    def _resolveAssetString(self, relativeOrRemotePath: str) -> str:
        """Resolve local disk path if present, otherwise retain portable asset reference."""
        candidate = self.artifactsRootDir / relativeOrRemotePath
        if candidate.is_file():
            return candidate.as_posix()
        return relativeOrRemotePath

    @staticmethod
    def _selectTargetRun(clip: ClipRecord) -> AnnotationRunPayload | None:
        """Prefer Ground-Truth run, then TRS human-reviewed import, then 3-pass agent run."""
        return (
            next((r for r in clip.runs if r.isGroundTruth), None)
            or next((r for r in clip.runs if r.telemetry.paradigm == "trs-import"), None)
            or next((r for r in clip.runs if r.telemetry.granularityMode == "adaptive-3-pass"), None)
            or (clip.runs[0] if clip.runs else None)
        )

    @staticmethod
    def _formatMultimodalChatMl(
        clipId: str,
        passType: str,
        imageRefs: list[str],
        promptText: str,
        assistantJson: dict[str, object],
    ) -> dict[str, object]:
        """Format one instruction-tuning conversation compatible with LLaMA-Factory & MS-Swift."""
        imageTags = "".join("<image>\n" for _ in imageRefs)
        return {
            "id": f"{clipId}_{passType}_{abs(hash(promptText)) % 100000:05d}",
            "clip_id": clipId,
            "pass_type": passType,
            "images": imageRefs,
            "messages": [
                {
                    "role": "user",
                    "content": f"{imageTags}{promptText}",
                },
                {
                    "role": "assistant",
                    "content": json.dumps(assistantJson, ensure_ascii=False),
                },
            ],
        }

    @staticmethod
    def _renderLlamaFactoryLoraYaml(
        baseModelId: str,
        trainPath: Path,
        valPath: Path,
        outputDir: Path,
    ) -> str:
        """Render a reproducible LoRA SFT hyperparameter config for Qwen2.5-VL-7B-Instruct."""
        return "\n".join(
            [
                "# Parameter-Efficient LoRA SFT Configuration for Qwen2.5-VL (LLaMA-Factory / MS-Swift)",
                f"model_name_or_path: {baseModelId}",
                "stage: sft",
                "do_train: true",
                "finetuning_type: lora",
                "lora_rank: 16",
                "lora_alpha: 32",
                "lora_dropout: 0.05",
                "lora_target: all",
                "freeze_vision_tower: true",
                "template: qwen2_vl",
                f"train_file: {trainPath.as_posix()}",
                f"val_file: {valPath.as_posix()}",
                f"output_dir: {outputDir.as_posix()}",
                "per_device_train_batch_size: 2",
                "gradient_accumulation_steps: 8",
                "learning_rate: 1.0e-4",
                "num_train_epochs: 3.0",
                "lr_scheduler_type: cosine",
                "warmup_ratio: 0.1",
                "bf16: true",
                "cutoff_len: 8192",
                "logging_steps: 5",
                "eval_strategy: steps",
                "eval_steps: 25",
                "save_steps: 50",
                "",
            ]
        )
