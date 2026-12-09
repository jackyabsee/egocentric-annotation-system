"""Phase 2 verification suite covering VLM providers, multi-model labeling, and auto-repair."""

from __future__ import annotations

import json
from pathlib import Path
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.model.entities import Base
from app.repository.storage import ClipRepository
from app.schema.annotations import EgoAtlasClipSchema
from app.service.clips import ClipManagementService
from app.service.ingestion import VideoIngestionService
from app.service.orchestrator import AnnotationJobConfig, AnnotationOrchestratorService
from app.service.providers import (
    GeminiVisionProvider,
    HeuristicDryRunProvider,
    OpenAiCompatibleVisionProvider,
    ProviderCallResult,
    TokenUsageAccumulator,
    VisionModelProvider,
)
from app.service.validator import ClipValidatorService

SAMPLE_VIDEO_PATH = Path(
    r"C:\Users\jacky\OneDrive\文件\DSC4116 Data Science Capstone\Video\S01_tabletop_manipulation_1239s.mp4"
)


@pytest.fixture()
def isolatedEnv(tmp_path: Path) -> tuple[ClipManagementService, VideoIngestionService, Path]:
    """Create an isolated SQLite DB and artifact root directory for Phase 2 tests."""
    dbUrl = f"sqlite:///{(tmp_path / 'phase2.sqlite3').as_posix()}"
    engine = create_engine(dbUrl, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=engine)
    sessionMaker = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = sessionMaker()

    artifactsDir = tmp_path / "artifacts"
    clipService = ClipManagementService(ClipRepository(session))
    ingestionService = VideoIngestionService(artifactsRootDir=artifactsDir)
    return clipService, ingestionService, artifactsDir


class FaultyMockVlmProvider(VisionModelProvider):
    """Simulates malformed first-pass JSON, bare object slugs, gaps, and overflowing actions."""

    def __init__(self) -> None:
        """Initialize faulty mock provider with call counter."""
        super().__init__(modelName="gemini-2.5-flash")
        self.overviewAttempts = 0

    def generateStructuredJson(
        self,
        promptText: str,
        imagePaths: list[Path],
        passTag: str = "generic",
        contextMeta: dict[str, object] | None = None,
    ) -> ProviderCallResult:
        """Emit intentional defects to verify retry and deterministic TRS auto-repair."""
        del promptText
        if passTag == "overview":
            self.overviewAttempts += 1
            if self.overviewAttempts == 1:
                # Intentional syntax error to trigger orchestrator JSON repair retry.
                return ProviderCallResult(
                    rawJsonText="{broken_json_without_quotes: true",
                    promptTokens=500,
                    completionTokens=20,
                    imageCount=len(imagePaths),
                    latencySeconds=0.05,
                )
            payload: dict[str, object] = {
                "title": "Stir-fry vegetables in wok",
                "observedActivity": "Cook stirs chopped greens inside wok.",
                "inferredGoal": "Cook stir-fry dish.",
                "visibleOutcome": "Ingredients heated and mixed.",
                "taskSuccess": "yes",
                "unknowns": ["Exact stove heat setting out of frame."],
                "objects": [
                    {"slug": "wok", "description": "Round metal cooking wok"},
                    {"slug": "spatula", "description": "Long metal cooking spatula"},
                ],
            }
        elif passTag == "subtask_partition":
            # Intentional 0.6s gap between subtasks and tail shortfall (ends at 9.2s instead of 10.0s).
            payload = {
                "subtasks": [
                    {
                        "start_s": 0.0,
                        "end_s": 4.2,
                        "label": "Add ingredients to hot wok",
                        "object_ids": ["wok"],
                        "uncertainty_s": 0.5,
                    },
                    {
                        "start_s": 4.8,
                        "end_s": 9.2,
                        "label": "Toss and stir ingredients with spatula",
                        "object_ids": ["wok", "spatula"],
                        "uncertainty_s": 0.5,
                    },
                ]
            }
        elif passTag == "action_burst":
            meta = contextMeta or {}
            subStart = float(meta.get("subtaskStartSec", 0.0))
            subEnd = float(meta.get("subtaskEndSec", 4.0))
            # Intentional overflow past subEnd (+1.5s) and unregistered object slug 'oil_bottle'.
            payload = {
                "actions": [
                    {
                        "start_s": max(0.0, subStart - 0.3),
                        "end_s": subEnd + 1.5,
                        "label": "Stir contents vigorously and drizzle oil",
                        "verb": "stir",
                        "hands": "both",
                        "hand_roles": {"left": "Steady wok handle", "right": "Drive spatula"},
                        "object_ids": ["wok", "spatula", "oil_bottle"],
                        "state_before": "Raw greens",
                        "state_after": "Coated sizzling greens",
                        "uncertainty_s": 0.4,
                        "uncertainty": ["Motion blur on rapid toss."],
                    }
                ]
            }
        else:
            raise ValueError(f"Unexpected passTag in FaultyMockVlmProvider: {passTag}")

        return ProviderCallResult(
            rawJsonText=f"```json\n{json.dumps(payload)}\n```",
            promptTokens=1000,
            completionTokens=250,
            imageCount=len(imagePaths),
            latencySeconds=0.1,
        )


def testGeminiAndOpenAiCompatibleProvidersWithMockTransport(tmp_path: Path) -> None:
    """Verify multimodal payload encoding, code-fence stripping, and USD cost calculation."""
    dummyJpeg = tmp_path / "tile.jpg"
    dummyJpeg.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9")

    def geminiHandler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-gemini-key"
        parsedReq = json.loads(request.content.decode("utf-8"))
        parts = parsedReq["contents"][0]["parts"]
        assert "inline_data" in parts[0]
        assert parts[1]["text"] == "Annotate frame"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '```json\n{"title": "Test Gemini"}\n```'}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 200_000,
                    "candidatesTokenCount": 50_000,
                },
            },
        )

    geminiClient = httpx.Client(transport=httpx.MockTransport(geminiHandler))
    geminiProvider = GeminiVisionProvider(
        modelName="gemini-2.5-flash",
        apiKey="test-gemini-key",
        httpClient=geminiClient,
    )
    gemRes = geminiProvider.generateStructuredJson("Annotate frame", [dummyJpeg])
    assert json.loads(gemRes.rawJsonText)["title"] == "Test Gemini"
    assert gemRes.imageCount == 1

    acc = TokenUsageAccumulator("gemini-2.5-flash")
    acc.recordCall(gemRes)
    # 0.2M * $0.15 + 0.05M * $0.60 = $0.03 + $0.03 = $0.06
    assert acc.computeEstimatedUsdCost() == pytest.approx(0.06)

    def qwenHandler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-qwen-token"
        parsedReq = json.loads(request.content.decode("utf-8"))
        assert parsedReq["model"] == "qwen2.5-vl-72b"
        blocks = parsedReq["messages"][0]["content"]
        assert blocks[0]["type"] == "image_url"
        assert blocks[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"title": "Test Qwen"}'}}],
                "usage": {"prompt_tokens": 100_000, "completion_tokens": 25_000},
            },
        )

    qwenClient = httpx.Client(transport=httpx.MockTransport(qwenHandler))
    qwenProvider = OpenAiCompatibleVisionProvider(
        modelName="qwen2.5-vl-72b",
        baseUrl="http://localhost:8000/v1",
        apiKey="test-qwen-token",
        httpClient=qwenClient,
    )
    qwenRes = qwenProvider.generateStructuredJson("Annotate frame", [dummyJpeg])
    assert json.loads(qwenRes.rawJsonText)["title"] == "Test Qwen"
    assert qwenRes.promptTokens == 100_000
    assert qwenRes.completionTokens == 25_000


def testMultiModelContentDrivenLabelingProducesValidVariableDurationSpans(
    isolatedEnv: tuple[ClipManagementService, VideoIngestionService, Path],
) -> None:
    """Verify VLM zero-shot and 3-pass agent models produce valid content-driven variable intervals."""
    clipService, ingestionService, artifactsDir = isolatedEnv
    ingested = ingestionService.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="S1_SLICE",
        title="Sample video 1 (18s slice)",
        resolutionTier="320x200",
        buildContactSheets=True,
        maxDurationSeconds=18.0,
    )
    clipService.repository.upsertClip(ingested)

    modelCases = [
        ("qwen-zs", "vlm-zero-shot", "qwen2.5-vl-7b"),
        ("flash-zs", "vlm-zero-shot", "gemini-2.5-flash"),
        ("flash-3pass", "agent-multi-pass", "gemini-2.5-flash"),
        ("pro-3pass", "agent-multi-pass", "gemini-2.5-pro"),
    ]
    for runName, paradigm, modelName in modelCases:
        orchestrator = AnnotationOrchestratorService(
            clipService=clipService,
            ingestionService=ingestionService,
            provider=HeuristicDryRunProvider(modelName=modelName),
            artifactsRootDir=artifactsDir,
        )
        runPayload = orchestrator.executeAnnotationJob(
            AnnotationJobConfig(
                clipId="S1_SLICE",
                runName=f"dryrun-{runName}-cs",
                paradigm=paradigm,  # type: ignore[arg-type]
                resolutionTier="320x200",
                useContactSheets=True,
            )
        )
        errors = ClipValidatorService.validateRunAgainstClip(
            runPayload,
            ingested.durationSeconds,
        )
        assert errors == []
        assert runPayload.telemetry.imageInputCount >= 1
        assert len(runPayload.subtasks) >= 1
        assert len(runPayload.actions) >= 1
        # Ensure intervals are never quantized onto uniform 5.0s or 10-frame buckets.
        if len(runPayload.subtasks) >= 2:
            durations = [round(s.endSeconds - s.startSeconds, 3) for s in runPayload.subtasks]
            assert not all(abs(d - 5.0) < 1e-3 for d in durations[:-1])

        # Verify lossless ego-atlas v0.3.0 export compatibility.
        exportedDict = clipService.exportRunAsEgoAtlasClip("S1_SLICE", runPayload.runId)
        validatedExport = EgoAtlasClipSchema.model_validate(exportedDict)
        assert ClipValidatorService.validateEgoAtlasClip(validatedExport) == []

    # Compare Contact-Sheet image count vs single-frame image count on zero-shot flash.
    noSheetOrch = AnnotationOrchestratorService(
        clipService=clipService,
        ingestionService=ingestionService,
        provider=HeuristicDryRunProvider(modelName="gemini-2.5-flash"),
        artifactsRootDir=artifactsDir,
    )
    noSheetRun = noSheetOrch.executeAnnotationJob(
        AnnotationJobConfig(
            clipId="S1_SLICE",
            runName="dryrun-flash-zs-no-cs",
            paradigm="vlm-zero-shot",
            resolutionTier="320x200",
            useContactSheets=False,
        )
    )
    storedClip = clipService.getClipOrRaise("S1_SLICE")
    assert len(storedClip.runs) == 5
    sheetRun = next(r for r in storedClip.runs if r.runName == "dryrun-flash-zs-cs")
    assert sheetRun.telemetry.imageInputCount < noSheetRun.telemetry.imageInputCount


def testFaultyVlmRetryAutoRepairAndMaxDurationPadding(
    isolatedEnv: tuple[ClipManagementService, VideoIngestionService, Path],
) -> None:
    """Verify JSON retry, foreign-key object auto-registration, action clamping, and slice padding."""
    clipService, ingestionService, artifactsDir = isolatedEnv
    ingested = ingestionService.ingestVideoClip(
        videoPath=SAMPLE_VIDEO_PATH,
        clipId="S1_REPAIR",
        title="Sample video 1 (16s repair test)",
        resolutionTier="320x200",
        buildContactSheets=True,
        maxDurationSeconds=16.0,
    )
    clipService.repository.upsertClip(ingested)

    faultyProvider = FaultyMockVlmProvider()
    orchestrator = AnnotationOrchestratorService(
        clipService=clipService,
        ingestionService=ingestionService,
        provider=faultyProvider,
        artifactsRootDir=artifactsDir,
    )

    repairedRun = orchestrator.executeAnnotationJob(
        AnnotationJobConfig(
            clipId="S1_REPAIR",
            runName="faulty-vlm-pilot-10s",
            paradigm="agent-multi-pass",
            resolutionTier="320x200",
            useContactSheets=True,
            maxDurationSeconds=10.0,
        )
    )

    assert faultyProvider.overviewAttempts == 2  # Retried after malformed JSON on attempt 1
    assert ClipValidatorService.validateRunAgainstClip(repairedRun, ingested.durationSeconds) == []

    registeredIds = {obj.objectId for obj in repairedRun.objects}
    assert "S1_REPAIR.wok" in registeredIds
    assert "S1_REPAIR.spatula" in registeredIds
    assert "S1_REPAIR.oil_bottle" in registeredIds  # Auto-registered from Pass 3 action draft

    # Subtasks cover [0, 10.0) plus trailing pilot-slice remainder [10.0, 16.0].
    assert repairedRun.subtasks[-1].provenance == "pilot_slice_remainder"
    assert repairedRun.subtasks[-1].startSeconds == pytest.approx(10.0)
    assert repairedRun.subtasks[-1].endSeconds == pytest.approx(ingested.durationSeconds)
    assert repairedRun.telemetry.estimatedCostUsd > 0.0
    assert repairedRun.telemetry.costPerMinuteUsd > 0.0

    # Re-running with the identical runName updates in-place and keeps runId consistent for export.
    rerunPayload = orchestrator.executeAnnotationJob(
        AnnotationJobConfig(
            clipId="S1_REPAIR",
            runName="faulty-vlm-pilot-10s",
            paradigm="agent-multi-pass",
            resolutionTier="320x200",
            useContactSheets=True,
            maxDurationSeconds=10.0,
        )
    )
    assert rerunPayload.runId == repairedRun.runId
    exportedAfterOverwrite = clipService.exportRunAsEgoAtlasClip("S1_REPAIR", rerunPayload.runId)
    assert exportedAfterOverwrite["id"] == "S1_REPAIR"
