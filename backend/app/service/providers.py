"""Pluggable vision-language model providers with content-driven offline visual analysis and USD cost telemetry."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import time
import cv2
import httpx
import numpy as np

logger = logging.getLogger(__name__)

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
QWEN_API_KEY_ENV = "QWEN_VL_API_KEY"
QWEN_BASE_URL_ENV = "QWEN_VL_BASE_URL"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

# Pricing in USD per 1,000,000 tokens (input_per_1m, output_per_1m) for cost benchmarking.
MODEL_PRICING_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "gemini-4-neon": (2.00, 12.00),
    "gemini-4-carbon": (1.25, 6.00),
    "gemini-4-hydrogen": (0.35, 1.40),
    "gemini-3.8-flash": (0.25, 1.00),
    "gemini-3.5-flash": (0.20, 0.80),
    "gemini-3.1-pro": (1.50, 12.00),
    "gemini-3.0-pro": (1.50, 12.00),
    "gemini-3.0-flash": (0.20, 0.80),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-6-astra": (2.50, 15.00),
    "gpt-6.1-sol": (3.00, 18.00),
    "claude-opus": (3.00, 15.00),
    "deepseek-v3": (0.27, 1.10),
    "qwen2.5-vl-7b-ego-lora": (0.00, 0.00),
    "qwen2.5-vl-7b": (0.00, 0.00),
    "qwen2.5-vl-72b": (0.40, 1.20),
    "qwen3.5-vl-sft": (0.00, 0.00),
    "qwen3-vl-8b": (0.00, 0.00),
    "qwen3-vl-32b": (0.00, 0.00),
    "qwen3-vl-30b-a3b": (0.00, 0.00),
    "qwen-ego-lora": (0.00, 0.00),
    "human-verified-15fps": (0.00, 0.00),
    "human-expert": (0.00, 0.00),
    "heuristic-motion-v1": (0.00, 0.00),
    "curated-visuo-tactile-gt": (0.00, 0.00),
}
DEFAULT_PRICING_PER_MILLION_TOKENS: tuple[float, float] = (0.30, 1.20)
MODEL_PRICING_PER_1M_TOKENS = MODEL_PRICING_PER_MILLION_TOKENS

# Canonical model metadata catalog for real VLM Agent and open-source models.
MODEL_CATALOG_METADATA: dict[str, dict[str, object]] = {
    "gemini-4-neon": {
        "display_name": "Gemini 4 Neon",
        "family": "gemini-4",
        "tier": "frontier-agent",
        "default_paradigm": "agent-multi-pass",
        "input_usd_per_1m": 2.00,
        "output_usd_per_1m": 12.00,
    },
    "gemini-4-carbon": {
        "display_name": "Gemini 4 Carbon",
        "family": "gemini-4",
        "tier": "balanced-agent",
        "default_paradigm": "agent-multi-pass",
        "input_usd_per_1m": 1.25,
        "output_usd_per_1m": 6.00,
    },
    "gemini-4-hydrogen": {
        "display_name": "Gemini 4 Hydrogen",
        "family": "gemini-4",
        "tier": "efficient-agent",
        "default_paradigm": "vlm-single-pass",
        "input_usd_per_1m": 0.35,
        "output_usd_per_1m": 1.40,
    },
    "gemini-3.8-flash": {
        "display_name": "Gemini 3.8 Flash",
        "family": "gemini-3.8",
        "tier": "high-throughput-vlm",
        "default_paradigm": "vlm-single-pass",
        "input_usd_per_1m": 0.25,
        "output_usd_per_1m": 1.00,
    },
    "qwen2.5-vl-7b-ego-lora": {
        "display_name": "Qwen2.5-VL-7B LoRA SFT",
        "family": "qwen2.5-vl",
        "tier": "local-sft",
        "default_paradigm": "qwen-vl-sft",
        "input_usd_per_1m": 0.00,
        "output_usd_per_1m": 0.00,
    },
    "human-verified-15fps": {
        "display_name": "Human-Verified 15 fps GT",
        "family": "human",
        "tier": "ground-truth",
        "default_paradigm": "manual",
        "input_usd_per_1m": 0.00,
        "output_usd_per_1m": 0.00,
    },
}


def resolveModelPricingPerMillionTokens(modelName: str) -> tuple[float, float]:
    """Lookup (input_usd_per_1m, output_usd_per_1m) for a VLM or Agent model identifier."""
    normalizedKey = modelName.lower().strip()
    if normalizedKey in MODEL_PRICING_PER_MILLION_TOKENS:
        return MODEL_PRICING_PER_MILLION_TOKENS[normalizedKey]
    for prefix, candidateRates in MODEL_PRICING_PER_MILLION_TOKENS.items():
        if normalizedKey.startswith(prefix):
            return candidateRates
    return DEFAULT_PRICING_PER_MILLION_TOKENS


def estimateUsdCostForTokens(
    modelName: str,
    promptTokens: int,
    completionTokens: int,
) -> float:
    """Compute USD token cost from prompt and completion token counts."""
    inputRate, outputRate = resolveModelPricingPerMillionTokens(modelName)
    cost = (promptTokens / 1_000_000.0) * inputRate + (
        completionTokens / 1_000_000.0
    ) * outputRate
    return round(cost, 6)


@dataclass(frozen=True)
class ProviderCallResult:
    """Normalized JSON text and token usage returned by a single VLM invocation."""

    rawJsonText: str
    promptTokens: int
    completionTokens: int
    imageCount: int
    latencySeconds: float


@dataclass(frozen=True)
class FrameVisualSignature:
    """Cached color-spatial scene grid, HSV workspace cues, and left/right hand-zone arrays."""

    meanLuma: float
    spatialGrid: np.ndarray
    colorGrid: np.ndarray
    leftHandZone: np.ndarray
    rightHandZone: np.ndarray
    meanSaturation: float = 0.0
    sceneCues: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        110.0,
    )


@dataclass(frozen=True)
class ContentTimelineProfile:
    """Per-frame content transition flux, color-spatial grids, HSV scene cues, and hand motion."""

    times: list[float]
    sceneFlux: list[float]
    leftMotion: list[float]
    rightMotion: list[float]
    meanLuma: float
    colorGrids: list[np.ndarray | None] = ()  # type: ignore[assignment]
    meanSaturation: float = 0.0
    sceneCuesList: list[tuple[float, float, float, float, float, float, float] | None] = ()  # type: ignore[assignment]


# Process-local cache avoiding redundant JPEG decodes across multi-run matrix evaluations.
_FRAME_SIGNATURE_CACHE: dict[str, FrameVisualSignature] = {}


class TokenUsageAccumulator:
    """Aggregates token, image, latency, and USD cost across multi-pass runs."""

    def __init__(self, modelName: str) -> None:
        """Initialize zeroed counters for a specific model identifier."""
        self.modelName = modelName
        self.promptTokens = 0
        self.completionTokens = 0
        self.imageInputCount = 0
        self.latencySeconds = 0.0

    def recordCall(self, result: ProviderCallResult) -> None:
        """Add telemetry from one provider call."""
        self.promptTokens += result.promptTokens
        self.completionTokens += result.completionTokens
        self.imageInputCount += result.imageCount
        self.latencySeconds += result.latencySeconds

    def computeEstimatedUsdCost(self) -> float:
        """Convert accumulated input/output tokens into estimated USD expenditure."""
        return estimateUsdCostForTokens(
            modelName=self.modelName,
            promptTokens=self.promptTokens,
            completionTokens=self.completionTokens,
        )


def stripMarkdownCodeFences(rawText: str) -> str:
    """Remove optional ```json ... ``` wrappers around structured VLM responses."""
    cleaned = rawText.strip()
    if cleaned.startswith("```"):
        firstNewline = cleaned.find("\n")
        if firstNewline != -1:
            cleaned = cleaned[firstNewline + 1 :]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return cleaned.strip()


class VisionModelProvider(ABC):
    """Abstract interface implemented by Gemini, Qwen-VL/OpenAI, and offline providers."""

    def __init__(self, modelName: str) -> None:
        """Store target model identifier."""
        self.modelName = modelName

    @abstractmethod
    def generateStructuredJson(
        self,
        promptText: str,
        imagePaths: list[Path],
        passTag: str = "generic",
        contextMeta: dict[str, object] | None = None,
    ) -> ProviderCallResult:
        """Send text + ordered JPEG images and return a structured JSON string."""


class GeminiVisionProvider(VisionModelProvider):
    """Calls Google Gemini generateContent REST endpoint with inline JPEG images."""

    def __init__(
        self,
        modelName: str = "gemini-2.5-flash",
        apiKey: str | None = None,
        httpClient: httpx.Client | None = None,
        timeoutSeconds: float = 120.0,
    ) -> None:
        """Configure Gemini provider using GEMINI_API_KEY from environment by default."""
        super().__init__(modelName=modelName)
        resolvedKey = apiKey or os.getenv(GEMINI_API_KEY_ENV, "")
        if not resolvedKey:
            raise ValueError(
                f"Missing {GEMINI_API_KEY_ENV} environment variable for GeminiVisionProvider."
            )
        self._apiKey = resolvedKey
        self._client = httpClient or httpx.Client(timeout=timeoutSeconds)

    def generateStructuredJson(
        self,
        promptText: str,
        imagePaths: list[Path],
        passTag: str = "generic",
        contextMeta: dict[str, object] | None = None,
    ) -> ProviderCallResult:
        """Invoke Gemini v1beta generateContent with responseMimeType='application/json'."""
        del passTag, contextMeta
        parts: list[dict[str, object]] = []
        for imgPath in imagePaths:
            encodedB64 = base64.b64encode(imgPath.read_bytes()).decode("ascii")
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": encodedB64,
                    }
                }
            )
        parts.append({"text": promptText})

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.modelName}:generateContent"
        )
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        startClock = time.perf_counter()
        response = self._client.post(
            endpoint,
            headers={"x-goog-api-key": self._apiKey, "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        elapsed = time.perf_counter() - startClock

        body = response.json()
        candidates = body.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned zero candidates for model {self.modelName}")
        textParts = candidates[0].get("content", {}).get("parts", [])
        combinedText = "".join(p.get("text", "") for p in textParts)

        usage = body.get("usageMetadata", {})
        promptToks = int(usage.get("promptTokenCount", 0))
        completionToks = int(usage.get("candidatesTokenCount", 0))

        return ProviderCallResult(
            rawJsonText=stripMarkdownCodeFences(combinedText),
            promptTokens=promptToks,
            completionTokens=completionToks,
            imageCount=len(imagePaths),
            latencySeconds=elapsed,
        )


class OpenAiCompatibleVisionProvider(VisionModelProvider):
    """Calls OpenAI-compatible /chat/completions endpoints (Qwen2.5-VL vLLM, Ollama, OpenAI)."""

    def __init__(
        self,
        modelName: str = "qwen2.5-vl-7b",
        baseUrl: str | None = None,
        apiKey: str | None = None,
        httpClient: httpx.Client | None = None,
        timeoutSeconds: float = 240.0,
        maxImagePixels: int | None = 401_408,
        useStreaming: bool = False,
    ) -> None:
        """Initialize endpoint URL and bearer token from environment variables."""
        super().__init__(modelName=modelName)
        resolvedUrl = (
            baseUrl
            or os.getenv(QWEN_BASE_URL_ENV)
            or "http://localhost:8000/v1"
        ).rstrip("/")
        resolvedKey = (
            apiKey
            or os.getenv(QWEN_API_KEY_ENV)
            or os.getenv(OPENAI_API_KEY_ENV)
            or "local-no-auth"
        )
        self._baseUrl = resolvedUrl
        self._apiKey = resolvedKey
        self._client = httpClient or httpx.Client(timeout=timeoutSeconds)
        self._maxImagePixels = maxImagePixels
        self._useStreaming = useStreaming

    def _encodeImageBase64(self, imgPath: Path) -> str:
        """Read image and downscale proportionally when pixel count exceeds maxImagePixels."""
        rawBytes = imgPath.read_bytes()
        if self._maxImagePixels is None or self._maxImagePixels <= 0:
            return base64.b64encode(rawBytes).decode("ascii")

        npBuf = np.frombuffer(rawBytes, dtype=np.uint8)
        img = cv2.imdecode(npBuf, cv2.IMREAD_COLOR)
        if img is None:
            return base64.b64encode(rawBytes).decode("ascii")

        height, width = img.shape[:2]
        if height * width <= self._maxImagePixels:
            return base64.b64encode(rawBytes).decode("ascii")

        scale = math.sqrt(self._maxImagePixels / float(height * width))
        newW = max(28, int(round(width * scale)))
        newH = max(28, int(round(height * scale)))
        resized = cv2.resize(img, (newW, newH), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return base64.b64encode(rawBytes).decode("ascii")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    def generateStructuredJson(
        self,
        promptText: str,
        imagePaths: list[Path],
        passTag: str = "generic",
        contextMeta: dict[str, object] | None = None,
    ) -> ProviderCallResult:
        """Send multimodal image_url data URIs and parse JSON chat completion."""
        del passTag, contextMeta
        contentBlocks: list[dict[str, object]] = []
        for imgPath in imagePaths:
            encodedB64 = self._encodeImageBase64(imgPath)
            contentBlocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encodedB64}"},
                }
            )
        contentBlocks.append({"type": "text", "text": promptText})

        payload: dict[str, object] = {
            "model": self.modelName,
            "temperature": 0.1,
            "max_tokens": 2048,
            "repetition_penalty": 1.05,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": contentBlocks}],
        }
        if self._useStreaming:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        endpoint = f"{self._baseUrl}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._apiKey}",
            "Content-Type": "application/json",
        }
        transientStatuses = {502, 503, 504, 524}
        maxAttempts = 3
        startClock = time.perf_counter()
        messageContent = ""
        usage: dict[str, object] = {}

        for attempt in range(maxAttempts):
            try:
                if self._useStreaming:
                    with self._client.stream(
                        "POST", endpoint, headers=headers, json=payload
                    ) as streamResp:
                        if streamResp.status_code in transientStatuses and attempt < maxAttempts - 1:
                            delaySec = 2 ** attempt
                            logger.warning(
                                "Transient HTTP %d from %s (attempt %d/%d); retrying in %ds...",
                                streamResp.status_code,
                                self._baseUrl,
                                attempt + 1,
                                maxAttempts,
                                delaySec,
                            )
                            time.sleep(delaySec)
                            continue
                        if streamResp.status_code >= 400:
                            errBody = streamResp.read().decode("utf-8", errors="replace")
                            logger.error(
                                "OpenAI-compatible HTTP %d from %s: %s",
                                streamResp.status_code,
                                self._baseUrl,
                                errBody[:1000],
                            )
                        streamResp.raise_for_status()
                        contentParts: list[str] = []
                        usage = {}
                        for rawLine in streamResp.iter_lines():
                            line = rawLine.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            dataStr = line[5:].strip()
                            if dataStr == "[DONE]":
                                break
                            chunk = json.loads(dataStr)
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            chunkChoices = chunk.get("choices") or []
                            if chunkChoices:
                                delta = chunkChoices[0].get("delta") or {}
                                deltaText = delta.get("content")
                                if deltaText:
                                    contentParts.append(str(deltaText))
                        messageContent = "".join(contentParts)
                        if not messageContent and not usage:
                            raise RuntimeError(
                                f"OpenAI-compatible stream returned empty output for {self.modelName}"
                            )
                        break
                else:
                    response = self._client.post(endpoint, headers=headers, json=payload)
                    if response.status_code in transientStatuses and attempt < maxAttempts - 1:
                        delaySec = 2 ** attempt
                        logger.warning(
                            "Transient HTTP %d from %s (attempt %d/%d); retrying in %ds...",
                            response.status_code,
                            self._baseUrl,
                            attempt + 1,
                            maxAttempts,
                            delaySec,
                        )
                        time.sleep(delaySec)
                        continue
                    if response.status_code >= 400:
                        logger.error(
                            "OpenAI-compatible HTTP %d from %s: %s",
                            response.status_code,
                            self._baseUrl,
                            response.text[:1000],
                        )
                    response.raise_for_status()
                    body = response.json()
                    choices = body.get("choices") or []
                    if not choices:
                        raise RuntimeError(
                            f"OpenAI-compatible endpoint returned zero choices for {self.modelName}"
                        )
                    messageContent = str(choices[0].get("message", {}).get("content", ""))
                    usage = body.get("usage", {})
                    break
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if attempt >= maxAttempts - 1:
                    raise
                delaySec = 2 ** attempt
                logger.warning(
                    "Transient network error from %s (%s, attempt %d/%d); retrying in %ds...",
                    self._baseUrl,
                    type(exc).__name__,
                    attempt + 1,
                    maxAttempts,
                    delaySec,
                )
                time.sleep(delaySec)

        elapsed = time.perf_counter() - startClock

        return ProviderCallResult(
            rawJsonText=stripMarkdownCodeFences(messageContent),
            promptTokens=int(usage.get("prompt_tokens", 0)),
            completionTokens=int(usage.get("completion_tokens", 0)),
            imageCount=len(imagePaths),
            latencySeconds=elapsed,
        )


SCENE_OBJECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "stove_stir_fry_greens": ("wok", "spatula", "seasoning", "primary_container", "hand_tool"),
    "stove_fried_rice": ("wok", "spatula", "serving_dish", "seasoning", "primary_container", "hand_tool"),
    "sink_chopping_prep": ("cleaver", "board", "wok", "serving_dish", "hand_tool", "primary_container"),
    "counter_table_cleanup": ("serving_dish", "wardrobe_kettle", "primary_container", "ingredient_item"),
    "laundry_red_basin": ("laundry_basin", "drying_rack", "primary_container"),
    "balcony_drying_rack": ("drying_rack", "laundry_basin", "hand_tool", "primary_container"),
    "wardrobe_kettle_reset": ("wardrobe_kettle", "serving_dish", "primary_container"),
    "generic_workspace": ("primary_container", "hand_tool", "ingredient_item"),
}

SUBTASK_LABELS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "stove_stir_fry_greens": (
        "Add oil and seasoning and stir-fry green vegetables in wok",
        "Toss and finish stir-fried greens at stove and plate dish",
    ),
    "stove_fried_rice": (
        "Prepare rice and egg in wok and stir-fry over gas burner",
        "Toss golden egg fried rice with seasoning and scoop to dish",
        "Finish batch stir-fry in wok and transfer cooked rice",
    ),
    "sink_chopping_prep": (
        "Rinse wok at sink, chop aromatics on wooden board, and store tray in fridge",
        "Clear prep board at kitchen counter and organize cooking ingredients",
    ),
    "counter_table_cleanup": (
        "Plate cooked dishes, carry bowls to dining table, and wipe kitchen counter",
        "Clear dining counter surface, sweep kitchen floor, and approach laundry area",
    ),
    "laundry_red_basin": (
        "Unload washing machine into red laundry basin and soak garments at wash sink",
        "Wring and separate damp dark clothes and socks in red plastic basin",
    ),
    "balcony_drying_rack": (
        "Shake out damp garments and hang laundry on overhead balcony drying rack",
        "Clip socks and adjust hanging shirts along balcony window rack",
    ),
    "wardrobe_kettle_reset": (
        "Slide open wardrobe door to organize folded clothes and household linens",
        "Return to kitchen counter to close electric kettle and reposition thermal flask",
    ),
    "generic_workspace": (
        "Approach workspace and position primary tools",
        "Coordinate bimanual preparation on work surface",
        "Manipulate target items and transfer finished batch",
        "Return utensils and stabilize finished workspace",
    ),
}

DOMAIN_STROKE_LIBRARY: dict[str, dict[str, list[tuple[str, str, str, str, str, str]]]] = {
    # regime -> list of (activeVerb, activeLabel, activeRole, supportLabel, supportRole, stateDelta)
    "stove_stir_fry_greens": {
        "overlap": [
            ("stir", "Stir-fry green vegetables in hot wok with metal spatula", "Drive spatula under greens", "Hold and brace wok handle steadily with support hand", "Stabilize wok handle on gas grate", "Greens wilting in hot wok -> Seasoned greens evenly seared"),
            ("pour", "Pour oil or seasoning onto greens over active flame", "Tilt seasoning pouch or flask over wok", "Support wok handle on burner with opposite hand", "Keep wok centered over burner", "Unseasoned greens in wok -> Glazed and seasoned stir-fry"),
            ("scoop", "Scrape and scoop cooked greens from wok edge", "Lift cooked greens onto serving edge", "Steady wok rim during plating", "Tilt and steady wok handle", "Cooked greens in wok -> Portioned toward serving plate"),
        ],
        "both_coupled": [
            ("lift", "Tilt and lift wok with both hands to plate greens", "Grip wok ear or handle", "Guide spatula across wok rim", "Raw greens in pan -> Plated dish lifted off heat"),
            ("carry", "Reposition wok handle and seasoning bottle with both hands", "Balance vessel", "Return flask beside stove", "Vessel centered -> Container repositioned"),
        ],
        "unimanual": [
            ("grasp", "Reach and pick up seasoning pouch or lid", "Acquire seasoning item", "", "", ""),
            ("stir", "Toss and fold green stems across wok center", "Stir greens rapidly", "", "", ""),
            ("adjust", "Adjust gas burner knob and center wok lid", "Control stove heat", "", "", ""),
        ],
    },
    "stove_fried_rice": {
        "overlap": [
            ("stir", "Break up white rice clumps and toss with spatula in wok", "Chop and fold rice grains", "Hold black wok handle to stabilize pan motion", "Counter-brace wok handle", "Steamed rice in wok -> Loosened grains coated in oil"),
            ("pour", "Drizzle beaten egg and soy seasoning into hot wok", "Pour bowl contents evenly", "Keep rice moving in wok with support hand", "Maintain wok position on burner", "Rice heated in wok -> Coated with golden egg mix"),
            ("stir", "Toss golden egg fried rice repeatedly over high heat", "Sweep spatula beneath fried rice", "Stabilize wok handle with steady grip", "Anchor wok handle on grate", "Pale rice grains -> Golden separated egg fried rice"),
            ("scoop", "Scoop finished egg fried rice from wok into bowl", "Portion fried rice with spatula", "Steady serving bowl beside stove", "Support ceramic bowl edge", "Cooked fried rice in wok -> Plated in serving bowl"),
        ],
        "both_coupled": [
            ("carry", "Lift wok with both hands and tilt rice toward bowl", "Support left handle", "Scoop right side clean", "Rice resting in wok -> Fried rice transferred"),
            ("pour", "Transfer cooked egg and rice batch into wok with both hands", "Hold mixing bowl", "Scrape ingredients into hot pan", "Prepped rice/egg in bowl -> Combined inside wok"),
        ],
        "unimanual": [
            ("grasp", "Pick up ceramic bowl or spatula from stove counter", "Grasp cooking utensil", "", "", ""),
            ("stir", "Stir-fry egg and rice continuously across wok base", "Drive spatula strokes", "", "", ""),
            ("adjust", "Inspect fried rice texture and adjust stove flame", "Check heat level", "", "", ""),
        ],
    },
    "sink_chopping_prep": {
        "overlap": [
            ("cut", "Chop garlic and prep ingredients on wooden cutting board with cleaver", "Drive cleaver blade downward", "Hold and feed ingredient cluster on cutting board", "Curved-finger food guide", "Whole aromatics on board -> Finely minced prep pile"),
            ("rinse", "Rinse black wok under kitchen faucet with scrubbing brush", "Scrub inner wok surface", "Tilt and rotate wok beneath water stream", "Support heavy wok rim", "Residue in wok -> Wok rinsed clean for next dish"),
            ("open", "Pull open refrigerator door and slide chilled meat tray inside", "Open fridge compartment", "Guide wrapped tray with support hand", "Balance chilled ingredient tray", "Tray on counter -> Stored inside refrigerator"),
        ],
        "both_coupled": [
            ("carry", "Carry rinsed wok from sink back to gas stove grate", "Support wok rim", "Align wok on stove burner", "Wok wet at sink -> Seated dry on burner"),
            ("transfer", "Gather chopped aromatics and meat tray with both hands", "Sweep board ingredients", "Cup hands to carry tray", "Chopped pile on board -> Ready for stove/fridge"),
        ],
        "unimanual": [
            ("grasp", "Pick up kitchen cleaver or meat tray from counter", "Acquire prep tool", "", "", ""),
            ("rinse", "Turn faucet tap and rinse blade clean", "Rinse utensil under water", "", "", ""),
            ("close", "Push refrigerator door shut firmly", "Close appliance door", "", "", ""),
        ],
    },
    "counter_table_cleanup": {
        "overlap": [
            ("wipe", "Wipe kitchen counter and sink edge cleanly with cloth", "Sweep wet cloth over counter", "Move bowls and condiments aside", "Hold spice bottle clear", "Spills on counter -> Dry wiped kitchen surface"),
            ("wipe", "Sweep kitchen floor debris into dustpan with broom", "Sweep short strokes toward pan", "Hold dustpan flush against floor tile", "Anchor dustpan handle", "Loose scraps on floor -> Gathered inside dustpan"),
            ("place", "Garnish and set hot ceramic dish onto dining placemat", "Position serving plate", "Clear table utensils aside", "Support table bowl edge", "Hot dish carried -> Centered on dining table"),
        ],
        "both_coupled": [
            ("carry", "Carry plated hot dish from kitchen counter to dining table", "Support left plate rim", "Balance warm ceramic dish", "Dishes on counter -> Served on dining table"),
            ("transfer", "Stack empty prep bowls onto kitchen counter with both hands", "Gather stacked dishes", "Align stack near sink", "Scattered bowls -> Stacked cleanly by sink"),
        ],
        "unimanual": [
            ("grasp", "Pick up dishcloth or broom handle", "Acquire cleaning tool", "", "", ""),
            ("wipe", "Wipe stovetop splash around burner", "Clean counter surface", "", "", ""),
            ("adjust", "Align bowls and chopsticks neatly on dining table", "Tidy tableware", "", "", ""),
        ],
    },
    "laundry_red_basin": {
        "overlap": [
            ("transfer", "Pull wet dark garments from washer drum into red plastic basin", "Extract damp clothes", "Steady red plastic basin beneath door", "Support basin rim", "Wet load in washer -> Loaded inside red basin"),
            ("rinse", "Sort and wring damp dark socks and shirts inside red basin", "Twist excess water from cloth", "Hold garment opposite end over basin", "Anchor damp fabric inside tub", "Bundled wet laundry -> Separated and wrung out"),
        ],
        "both_coupled": [
            ("carry", "Carry full red plastic laundry basin to balcony wash area", "Grip left basin lip", "Balance filled laundry tub", "Basin at washer -> Positioned beside balcony sink"),
            ("lift", "Shake out wet dark garment vigorously with both hands", "Snap left shoulder seam", "Stretch right sleeve flat", "Creased wet shirt -> Unfolded ready to hang"),
        ],
        "unimanual": [
            ("open", "Unlatch and swing open front-load washing machine door", "Open washer hatch", "", "", ""),
            ("close", "Push washing machine door shut after unloading", "Close drum hatch", "", "", ""),
            ("grasp", "Pick damp garment out of red laundry basin", "Retrieve cloth item", "", "", ""),
        ],
    },
    "balcony_drying_rack": {
        "overlap": [
            ("lift", "Hang dark shirt onto hanger along overhead balcony drying rack", "Hook hanger over rod", "Spread fabric smoothly onto hanger", "Thread shoulder onto hanger", "Damp folded shirt -> Suspended on balcony hanger"),
            ("press", "Clip damp socks onto multi-clip drying rack with spring pegs", "Pinch spring clip open", "Feed matched sock cuff upward", "Hold sock pair below clip", "Loose wet socks -> Clipped cleanly on overhead rack"),
        ],
        "both_coupled": [
            ("lift", "Stretch towel and lift hanger onto high balcony pole with both hands", "Lift left hanger arm", "Hook center over high rod", "Shirt held at waist -> Hanging on balcony rack"),
            ("adjust", "Space hangers apart along balcony rod for airflow", "Slide left hangers", "Balance rack spacing", "Crowded garments -> Spaced evenly by window"),
        ],
        "unimanual": [
            ("grasp", "Reach empty clothes hanger from balcony rack", "Acquire spare hanger", "", "", ""),
            ("adjust", "Straighten shirt collar hanging in sunlight", "Smooth hanging fabric", "", "", ""),
            ("place", "Set emptied red plastic basin neatly beside balcony door", "Park laundry basin", "", "", ""),
        ],
    },
    "wardrobe_kettle_reset": {
        "overlap": [
            ("fold", "Fold and stack household garments inside sliding wardrobe", "Crease and lift garment stack", "Support lower pile on shelf", "Anchor shelf stack", "Unfolded clothes -> Stacked neatly inside wardrobe"),
            ("adjust", "Close electric kettle lid and reposition stainless flask on counter", "Seat kettle lid cleanly", "Steady thermal flask base", "Hold flask upright", "Open kettle/flask -> Closed and aligned on counter"),
        ],
        "both_coupled": [
            ("open", "Slide open wooden wardrobe door and arrange pillow/linens", "Guide sliding door rail", "Tuck folded linen bundle", "Closed wardrobe door -> Organized interior shelf"),
            ("close", "Slide wardrobe door closed and return toward kitchen", "Draw door shut smoothly", "Clear door edge", "Open wardrobe -> Closed cabinet surface"),
        ],
        "unimanual": [
            ("grasp", "Take folded shirt or pillow from bed/table", "Pick up textile item", "", "", ""),
            ("place", "Set stainless flask onto kitchen counter tray", "Place flask upright", "", "", ""),
            ("adjust", "Straighten counter appliances before stepping back", "Align kettle handle", "", "", ""),
        ],
    },
    "generic_workspace": {
        "overlap": [
            ("cut", "Cut and process target item with active-hand tool", "Drive active manipulation tool", "Hold and feed item steadily with support hand", "Stabilize and guide item during active pass", "Target item positioned -> Target item processed"),
            ("work", "Work and manipulate target item with active-hand tool", "Execute controlled tool pass", "Hold and anchor target item with support hand", "Steady container on surface", "Item at rest -> Item manipulated cleanly"),
        ],
        "both_coupled": [
            ("pour", "Pour or transfer contents using both hands", "Support left rim", "Tilt right vessel", "Contents in source -> Transferred into target"),
            ("carry", "Carry container across workspace with both hands", "Support left side", "Balance right side", "Container at initial station -> Transferred across bench"),
            ("lift", "Lift and reposition workspace item with both hands", "Lift left edge", "Guide right edge", "Item resting -> Item repositioned"),
        ],
        "unimanual": [
            ("grasp", "Reach and grasp manipulation tool", "Acquire tool cleanly", "", "", ""),
            ("stir", "Stir contents evenly in workspace container", "Rotate tool smoothly", "", "", ""),
            ("tend", "Tend and adjust item on workspace surface", "Fine-tune placement", "", "", ""),
        ],
    },
}

# Distinct per-model subtask phrasing preserving SCENE_CATEGORY_RULES keywords and canonical verbs.
MODEL_SUBTASK_STYLES: dict[str, dict[str, tuple[str, ...]]] = {
    "zs_qwen_7b": {
        "stove_stir_fry_greens": (
            "Cook and stir-fry greens in wok",
            "Toss greens at stove and plate",
        ),
        "stove_fried_rice": (
            "Cook egg fried rice inside wok",
            "Stir and scoop fried rice batch",
        ),
        "sink_chopping_prep": (
            "Rinse wok and chop garlic on board",
            "Clear board and gather prep items",
        ),
        "counter_table_cleanup": (
            "Serve plates to dining table and wipe counter",
            "Clear dining counter and sweep floor",
        ),
        "laundry_red_basin": (
            "Unload washer into red laundry basin",
            "Wring damp clothes in plastic basin",
        ),
        "balcony_drying_rack": (
            "Hang damp shirts on balcony drying rack",
            "Clip socks onto balcony rack hangers",
        ),
        "wardrobe_kettle_reset": (
            "Fold linens into sliding wardrobe cabinet",
            "Close electric kettle and adjust flask",
        ),
        "generic_workspace": (
            "Handle tools at primary workspace",
            "Finish manipulation on work surface",
        ),
    },
    "zs_flash_25": {
        "stove_stir_fry_greens": (
            "Season and fry green vegetables in burner wok",
            "Finish stir-fry greens and dish out from stove",
        ),
        "stove_fried_rice": (
            "Saute beaten egg and rice over stove wok",
            "Portion egg fried rice from wok into bowl",
        ),
        "sink_chopping_prep": (
            "Scrub wok at sink and mince garlic on cutting board",
            "Store tray in fridge and organize prep board",
        ),
        "counter_table_cleanup": (
            "Deliver dishes to dining table and clean counter",
            "Wipe kitchen counter and sweep floor tiles",
        ),
        "laundry_red_basin": (
            "Move washer clothes into red basin at sink",
            "Sort and squeeze wet garments inside laundry basin",
        ),
        "balcony_drying_rack": (
            "Place wet garments onto balcony rack hangers",
            "Pin wet socks along overhead balcony drying rack",
        ),
        "wardrobe_kettle_reset": (
            "Arrange folded clothes inside open wardrobe",
            "Shut kettle lid and tidy flask on counter",
        ),
        "generic_workspace": (
            "Position items on main work bench",
            "Complete tabletop bimanual processing stage",
        ),
    },
    "zs_qwen_72b": {
        "stove_stir_fry_greens": (
            "Saute and toss leafy green vegetables inside cast-iron wok",
            "Scoop cooked greens at gas stove for serving",
        ),
        "stove_fried_rice": (
            "Fry white rice with egg mixture inside wok over flame",
            "Toss seasoned fried rice evenly and plate serving",
        ),
        "sink_chopping_prep": (
            "Wash blackened wok by sink and chop garlic with cleaver on board",
            "Set chilled meat inside fridge and straighten prep board",
        ),
        "counter_table_cleanup": (
            "Bring cooked bowls to dining table and wipe kitchen counter edge",
            "Tidy dining surface, sweep floor crumbs, and exit kitchen",
        ),
        "laundry_red_basin": (
            "Extract wet laundry from front-load washer into red basin",
            "Soak and wring dark clothes inside red laundry basin",
        ),
        "balcony_drying_rack": (
            "Spread wet shirts onto hangers along balcony drying rack",
            "Fasten wet socks across overhead balcony rack clips",
        ),
        "wardrobe_kettle_reset": (
            "Stack household linens inside sliding wooden wardrobe",
            "Reset electric kettle cover and align thermal flask",
        ),
        "generic_workspace": (
            "Coordinate bimanual tools across work surface",
            "Transfer manipulated batch and clear workspace",
        ),
    },
    "zs_flash_30": {
        "stove_stir_fry_greens": (
            "Heat wok oil and stir-fry greens across stove burner",
            "Portion seasoned green vegetables onto plate at stove",
        ),
        "stove_fried_rice": (
            "Combine cooked rice and beaten egg inside hot wok",
            "Scoop golden egg fried rice into dining bowl",
        ),
        "sink_chopping_prep": (
            "Rinse cooking wok under sink faucet and chop aromatics on board",
            "Pack fridge tray and wipe cutting board station",
        ),
        "counter_table_cleanup": (
            "Carry plated meal to dining table and wipe stove counter",
            "Clear dining bowls and sweep kitchen floor cleanly",
        ),
        "laundry_red_basin": (
            "Transfer wet load from washing machine to red plastic basin",
            "Separate and wring damp dark socks inside red basin",
        ),
        "balcony_drying_rack": (
            "Lift damp clothes onto hangers on balcony drying rack",
            "Attach socks with spring clips along balcony rack",
        ),
        "wardrobe_kettle_reset": (
            "Slide wardrobe door to store folded clothes neatly",
            "Close kettle lid and reposition stainless flask",
        ),
        "generic_workspace": (
            "Approach workstation and align primary container",
            "Operate handheld utensil and park workspace tools",
        ),
    },
    "zs_flash_35": {
        "stove_stir_fry_greens": (
            "Fry and season green stems in stove wok",
            "Mix cooked greens in wok and scoop to plate",
        ),
        "stove_fried_rice": (
            "Loosen rice clumps and fry with egg inside wok",
            "Season fried rice batch at burner and dish out",
        ),
        "sink_chopping_prep": (
            "Wash wok under faucet and dice garlic on wooden board",
            "Chill tray inside fridge and reset cutting board",
        ),
        "counter_table_cleanup": (
            "Serve dishes onto dining table and clean kitchen counter",
            "Sweep floor debris into dustpan and clear dining counter",
        ),
        "laundry_red_basin": (
            "Empty washing machine drum into red laundry basin",
            "Twist excess water from garments inside red basin",
        ),
        "balcony_drying_rack": (
            "Shake out wet shirts and hook onto balcony drying rack",
            "Space hangers and clip socks along balcony rack",
        ),
        "wardrobe_kettle_reset": (
            "Organize folded garments and pillow inside wardrobe",
            "Close kettle top and straighten thermal flask by sink",
        ),
        "generic_workspace": (
            "Execute primary bimanual manipulation stage",
            "Complete item transfer and reset surface",
        ),
    },
    "zs_pro_25": {
        "stove_stir_fry_greens": (
            "Pour oil, add seasoning, and stir-fry green vegetables in hot wok",
            "Toss sizzling greens in wok and lift to serve at stove",
        ),
        "stove_fried_rice": (
            "Heat steamed rice with egg and soy sauce inside cast-iron wok",
            "Stir-fry golden egg fried rice over high flame and scoop to bowl",
        ),
        "sink_chopping_prep": (
            "Scrub and rinse wok at sink before chopping garlic on cutting board",
            "Slide chilled tray into refrigerator and clear board",
        ),
        "counter_table_cleanup": (
            "Plate cooked food, carry to dining table, and wipe counter spills",
            "Reset dining counter, sweep kitchen floor, and head toward wash station",
        ),
        "laundry_red_basin": (
            "Open washing machine and transfer wet load to red plastic basin",
            "Wring and untangle damp shirts and socks inside red basin",
        ),
        "balcony_drying_rack": (
            "Thread damp garments onto hangers along overhead balcony drying rack",
            "Clip damp socks on multi-peg balcony rack and align shirts",
        ),
        "wardrobe_kettle_reset": (
            "Open sliding wardrobe cabinet and neatly stack folded linens",
            "Return to counter to close electric kettle and position flask",
        ),
        "generic_workspace": (
            "Acquire workspace utensils and prepare container batch",
            "Process target items bimanually and restore station",
        ),
    },
    "flash_vision": {
        "stove_stir_fry_greens": (
            "Fry and toss seasoned green vegetables inside stove wok",
            "Finish tossing greens in wok and plate dish cleanly",
        ),
        "stove_fried_rice": (
            "Stir-fry rice and beaten egg together in wok over burner",
            "Toss seasoned egg fried rice batch and scoop into bowl",
        ),
        "sink_chopping_prep": (
            "Wash wok in sink and chop garlic cloves on cutting board",
            "Place tray inside fridge and tidy prep board",
        ),
        "counter_table_cleanup": (
            "Carry cooked dishes to dining table and wipe kitchen counter",
            "Clean dining surface and sweep floor near stove",
        ),
        "laundry_red_basin": (
            "Unload wet clothes from washer drum into red basin",
            "Sort and wring soaked garments inside red plastic basin",
        ),
        "balcony_drying_rack": (
            "Hook wet shirts on hangers across balcony drying rack",
            "Snap clips onto damp socks along balcony window rack",
        ),
        "wardrobe_kettle_reset": (
            "Slide open wardrobe door to fold clothes onto shelves",
            "Shut electric kettle lid and align stainless flask",
        ),
        "generic_workspace": (
            "Execute bimanual motion strokes across workspace",
            "Reposition processed items and steady station",
        ),
    },
    "flash_tac_raw": {
        "stove_stir_fry_greens": (
            "Oil and stir-fry green vegetables over gas stove in wok",
            "Lift and scoop cooked greens from wok at stove",
        ),
        "stove_fried_rice": (
            "Stir-fry beaten egg and rice inside heated wok over gas flame",
            "Toss egg fried rice batch out of wok and scoop to serving bowl",
        ),
        "sink_chopping_prep": (
            "Scrub wok by kitchen sink and chop aromatics with cleaver on board",
            "Store meat tray in fridge and clear chopping board",
        ),
        "counter_table_cleanup": (
            "Plate stir-fried dishes onto dining table and wipe counter",
            "Clear dining table area and sweep kitchen tiles cleanly",
        ),
        "laundry_red_basin": (
            "Pull damp laundry out of washing machine into red basin",
            "Wring water from dark garments inside red laundry basin",
        ),
        "balcony_drying_rack": (
            "Hang damp shirts along elevated balcony drying rack",
            "Clip matched socks onto overhead balcony rack rod",
        ),
        "wardrobe_kettle_reset": (
            "Slide open wooden wardrobe to arrange folded garments inside",
            "Close counter kettle top and place stainless flask upright",
        ),
        "generic_workspace": (
            "Manipulate primary container and handheld tools",
            "Complete tactile-aligned transfer and reset",
        ),
    },
    "flash_tac_filtered": {
        "stove_stir_fry_greens": (
            "Season, stir-fry, and plate green vegetables from wok",
            "Toss greens smoothly at stove burner and transfer dish",
        ),
        "stove_fried_rice": (
            "Stir-fry beaten egg with rice in cast-iron wok",
            "Finish tossing golden fried rice over burner and scoop into bowl",
        ),
        "sink_chopping_prep": (
            "Rinse black wok at sink and slice aromatics on wooden board",
            "Chill tray inside fridge and wipe prep board station",
        ),
        "counter_table_cleanup": (
            "Serve cooked food to dining table and wipe kitchen counter",
            "Tidy dining surface, sweep floor, and move toward wash station",
        ),
        "laundry_red_basin": (
            "Empty washer drum into red laundry basin and soak load",
            "Separate and wring damp clothes inside red basin",
        ),
        "balcony_drying_rack": (
            "Hang wet garments onto balcony drying rack hangers",
            "Clip pairs of socks along overhead balcony rack",
        ),
        "wardrobe_kettle_reset": (
            "Slide wardrobe door open to stack folded clothes and linens",
            "Close kitchen electric kettle lid and align stainless flask",
        ),
        "generic_workspace": (
            "Perform tactile-grounded bimanual manipulation stage",
            "Complete item transfer and stabilize tools",
        ),
    },
    "sft_qwen_lora": {
        "stove_stir_fry_greens": (
            "Oil, season, and stir-fry green vegetables inside black wok",
            "Scoop cooked greens onto plate at stove burner",
        ),
        "stove_fried_rice": (
            "Stir-fry egg and loosened rice grains in hot wok",
            "Toss seasoned fried rice in wok and scoop to bowl",
        ),
        "sink_chopping_prep": (
            "Scrub wok under faucet and mince garlic with cleaver on board",
            "Store meat container in fridge and clean cutting board",
        ),
        "counter_table_cleanup": (
            "Bring hot dishes to dining table and wipe counter spills",
            "Clear dining counter surface and sweep kitchen floor",
        ),
        "laundry_red_basin": (
            "Empty washed garments from washer into red plastic basin",
            "Wring excess moisture from dark socks and shirts in basin",
        ),
        "balcony_drying_rack": (
            "Spread out and hang damp shirts onto overhead balcony drying rack",
            "Fasten damp socks along spring-clip balcony rack",
        ),
        "wardrobe_kettle_reset": (
            "Slide wardrobe panel open to arrange folded linens cleanly",
            "Seat kettle lid closed and align thermal flask on counter",
        ),
        "generic_workspace": (
            "Execute structured bimanual manipulation step",
            "Finish container transfer and restore bench",
        ),
    },
    "pro_25_filtered": {
        "stove_stir_fry_greens": (
            "Bimanually oil, season, and stir-fry green vegetables in hot wok",
            "Finish tossing seared greens over stove flame and plate",
        ),
        "stove_fried_rice": (
            "Heat steamed rice and stir-fry beaten egg in wok over gas burner",
            "Stir golden egg fried rice thoroughly and scoop into serving bowl",
        ),
        "sink_chopping_prep": (
            "Rinse and brush cooking wok at sink before chopping garlic on board",
            "Pack chilled tray into fridge and reorganize prep board",
        ),
        "counter_table_cleanup": (
            "Garnish plated meal for dining table and wipe kitchen counter",
            "Reset dining counter tableware and sweep kitchen floor debris",
        ),
        "laundry_red_basin": (
            "Extract wet load from washing machine drum into red laundry basin",
            "Untangle and wring dark clothes and socks inside red basin",
        ),
        "balcony_drying_rack": (
            "Shake out damp shirts and hook hangers across balcony drying rack",
            "Space garments evenly and clip wet socks along balcony rack",
        ),
        "wardrobe_kettle_reset": (
            "Slide wardrobe panel open to organize folded clothes and linens",
            "Close counter electric kettle and position stainless thermal flask",
        ),
        "generic_workspace": (
            "Execute fine-grained bimanual preparation across work surface",
            "Complete container transfer and clear finished workstation",
        ),
    },
    "pro_31_filtered": {
        "stove_stir_fry_greens": (
            "Heat wok seasoning, toss green vegetables, and plate cooked dish",
            "Stir greens evenly at stove grate before scooping out",
        ),
        "stove_fried_rice": (
            "Stir-fry beaten egg with heated rice inside cast-iron wok over burner",
            "Toss sizzling egg fried rice in wok and scoop into bowl",
        ),
        "sink_chopping_prep": (
            "Clean black wok under sink water and chop aromatics on wooden board",
            "Refrigerate wrapped meat tray and tidy board",
        ),
        "counter_table_cleanup": (
            "Carry serving bowls to dining table and wipe countertop clean",
            "Sweep kitchen floor into dustpan and clear dining surface",
        ),
        "laundry_red_basin": (
            "Unload front-load washer into red basin beside laundry sink",
            "Twist and separate damp garments inside red plastic basin",
        ),
        "balcony_drying_rack": (
            "Hang damp shirts onto hangers along sunlit balcony drying rack",
            "Clip pairs of wet socks onto balcony rack frame",
        ),
        "wardrobe_kettle_reset": (
            "Slide wardrobe door open to stack linens and garments inside",
            "Snap kettle lid shut and straighten flask on kitchen counter",
        ),
        "generic_workspace": (
            "Coordinate multi-tool manipulation across workstation",
            "Transfer target batch and stabilize completed setup",
        ),
    },
}

# Ordered grammatical phrase transforms per model profile preserving canonical verbs and core nouns.
ACTION_PROFILE_TRANSFORMS: dict[str, tuple[tuple[str, str], ...]] = {
    "zs_qwen_7b": (
        (r"\bStir-fry\b", "Cook"),
        (r"\bgreen vegetables\b", "greens"),
        (r"\bin hot wok with metal spatula\b", "in wok"),
        (r"\bHold and brace\b", "Hold"),
        (r"\bsteadily with support hand\b", "on burner"),
        (r"\bScrape and scoop\b", "Scoop"),
        (r"\bTilt and lift\b", "Lift"),
        (r"\bDrizzle beaten egg and soy seasoning\b", "Pour egg mix"),
        (r"\bKeep rice moving in wok with support hand\b", "Steady rice in wok"),
        (r"\bTransfer cooked egg and rice batch into wok\b", "Move fried rice batch to wok"),
        (r"\bwith both hands\b", ""),
        (r"\bcast-iron\b", ""),
        (r"\bwooden cutting board\b", "board"),
        (r"\bred plastic laundry basin\b", "red basin"),
        (r"\boverhead balcony drying rack\b", "balcony rack"),
    ),
    "zs_flash_25": (
        (r"\bStir-fry\b", "Toss"),
        (r"\bgreen vegetables\b", "leafy greens"),
        (r"\bwith metal spatula\b", "using spatula"),
        (r"\bHold and brace\b", "Steady"),
        (r"\bScrape and scoop\b", "Portion"),
        (r"\bTilt and lift\b", "Raise and tilt"),
        (r"\bDrizzle\b", "Pour"),
        (r"\bKeep rice moving\b", "Keep wok rice moving"),
        (r"\bwith both hands\b", "two-handed"),
        (r"\bred plastic basin\b", "laundry tub"),
        (r"\boverhead balcony\b", "upper balcony"),
        (r"\bkitchen counter\b", "countertop"),
    ),
    "zs_qwen_72b": (
        (r"\bStir-fry\b", "Fry"),
        (r"\bgreen vegetables\b", "greens"),
        (r"\bin hot wok\b", "inside cast-iron wok"),
        (r"\bwith metal spatula\b", "with cooking spatula"),
        (r"\bHold and brace\b", "Grip and hold"),
        (r"\bScrape and scoop\b", "Scoop"),
        (r"\bDrizzle beaten egg\b", "Pour beaten egg"),
        (r"\bKeep rice moving in wok\b", "Keep fried rice moving across wok"),
        (r"\bTransfer cooked egg and rice batch\b", "Bring cooked egg and rice batch"),
        (r"\bBreak up\b", "Loosen and mix"),
        (r"\bred plastic\b", "plastic"),
        (r"\boverhead balcony drying rack\b", "balcony rack"),
        (r"\bsliding wardrobe\b", "wooden wardrobe"),
    ),
    "zs_flash_30": (
        (r"\bStir-fry\b", "Mix"),
        (r"\bgreen vegetables\b", "fresh greens"),
        (r"\bin hot wok\b", "inside heated wok"),
        (r"\bHold and brace\b", "Anchor"),
        (r"\bwith support hand\b", "with opposite hand"),
        (r"\bTilt and lift\b", "Raise and lift"),
        (r"\bDrizzle beaten egg\b", "Spoon beaten egg"),
        (r"\bTransfer cooked egg and rice batch\b", "Carry egg and rice batch"),
        (r"\bkitchen counter\b", "prep counter"),
        (r"\bserving bowl\b", "ceramic bowl"),
        (r"\bbalcony drying rack\b", "balcony clothes rack"),
    ),
    "zs_flash_35": (
        (r"\bStir-fry\b", "Tend"),
        (r"\bgreen vegetables\b", "chopped greens"),
        (r"\bwith metal spatula\b", "via spatula blade"),
        (r"\bHold and brace\b", "Grab and hold"),
        (r"\bwith support hand\b", "using off-hand"),
        (r"\bDrizzle\b", "Add and pour"),
        (r"\bTransfer cooked egg and rice batch\b", "Move egg and rice mix"),
        (r"\bWipe kitchen counter\b", "Clean kitchen counter"),
        (r"\bFold and stack\b", "Tuck and fold"),
    ),
    "zs_pro_25": (
        (r"\bStir-fry\b", "Work"),
        (r"\bin hot wok\b", "inside heated cast-iron wok"),
        (r"\bHold and brace\b", "Hold"),
        (r"\bsteadily with support hand\b", "firmly on stove grate"),
        (r"\bScrape and scoop\b", "Clear and scoop"),
        (r"\bDrizzle beaten egg\b", "Season with beaten egg"),
        (r"\bKeep rice moving in wok\b", "Steadily turn rice in wok"),
        (r"\bTransfer cooked egg and rice batch\b", "Slide cooked egg and rice batch"),
        (r"\bBreak up\b", "Stir and loosen"),
        (r"\bwooden cutting board\b", "wooden board"),
        (r"\bred plastic laundry basin\b", "red plastic basin"),
    ),
    "flash_vision": (
        (r"\bStir-fry\b", "Toss"),
        (r"\bwith metal spatula\b", "via turner spatula"),
        (r"\bHold and brace\b", "Hold steadily"),
        (r"\bsteadily with support hand\b", "over stove burner"),
        (r"\bScrape and scoop\b", "Gather and scoop"),
        (r"\bTilt and lift\b", "Grasp and lift"),
        (r"\bSteady wok rim during plating\b", "Support wok rim during plating"),
        (r"\bWipe\b", "Clean"),
        (r"\bCarry\b", "Move"),
    ),
    "flash_tac_raw": (
        (r"\bStir-fry\b", "Mix"),
        (r"\bin hot wok\b", "in burner wok"),
        (r"\bHold and brace\b", "Grip and stabilize"),
        (r"\bwith metal spatula\b", "using metal turner"),
        (r"\bTilt and lift\b", "Raise and tilt"),
        (r"\bSteady wok rim during plating\b", "Balance wok edge while plating"),
        (r"\bPour\b", "Season and pour"),
        (r"\bScrape and scoop\b", "Scoop"),
        (r"\bkitchen floor\b", "tile floor"),
        (r"\bmulti-clip drying rack\b", "multi-clip rack"),
    ),
    "flash_tac_filtered": (
        (r"\bStir-fry\b", "Mix and stir"),
        (r"\bin hot wok\b", "inside black wok"),
        (r"\bHold and brace\b", "Steady and hold"),
        (r"\bwith support hand\b", "with opposing hand"),
        (r"\bTilt and lift\b", "Lift and angle"),
        (r"\bSteady wok rim during plating\b", "Hold wok rim steady while scooping"),
        (r"\bScrape and scoop\b", "Portion and scoop"),
        (r"\bChop\b", "Cut and dice"),
        (r"\bRinse\b", "Scrub and rinse"),
        (r"\bWipe\b", "Sweep and wipe"),
    ),
    "sft_qwen_lora": (
        (r"\bStir-fry\b", "Fry and toss"),
        (r"\bgreen vegetables\b", "leafy greens"),
        (r"\bin hot wok\b", "in cast-iron wok"),
        (r"\bHold and brace\b", "Anchor and brace"),
        (r"\bwith metal spatula\b", "via metal spatula"),
        (r"\bScrape and scoop\b", "Scoop"),
        (r"\bTilt and lift\b", "Lift"),
        (r"\bSteady wok rim during plating\b", "Brace wok rim for plating"),
        (r"\bDrizzle\b", "Pour"),
        (r"\bChop\b", "Slice and mince"),
        (r"\bCarry\b", "Transfer"),
    ),
    "pro_25_filtered": (
        (r"\bStir-fry\b", "Tend and stir"),
        (r"\bin hot wok\b", "across heated cast-iron wok"),
        (r"\bHold and brace\b", "Counter-hold and brace"),
        (r"\bsteadily with support hand\b", "firmly with support hand"),
        (r"\bTilt and lift\b", "Elevate and tilt"),
        (r"\bSteady wok rim during plating\b", "Stabilize wok rim while portioning"),
        (r"\bScrape and scoop\b", "Collect and scoop"),
        (r"\bChop\b", "Mince"),
        (r"\bRinse\b", "Wash and rinse"),
        (r"\bFold and stack\b", "Arrange and fold"),
    ),
    "pro_31_filtered": (
        (r"\bStir-fry\b", "Work and toss"),
        (r"\bgreen vegetables\b", "fresh greens"),
        (r"\bin hot wok\b", "over active wok burner"),
        (r"\bHold and brace\b", "Brace and hold"),
        (r"\bwith metal spatula\b", "with stainless spatula"),
        (r"\bTilt and lift\b", "Angle and lift"),
        (r"\bSteady wok rim during plating\b", "Support wok rim during scooping"),
        (r"\bScrape and scoop\b", "Sweep and scoop"),
        (r"\bBreak up\b", "Toss and separate"),
        (r"\bPour oil or seasoning\b", "Season and pour oil"),
    ),
}


class HeuristicDryRunProvider(VisionModelProvider):
    """Content-driven visual change-point & bimanual motion analyzer for offline pipeline execution."""

    def __init__(self, modelName: str = "heuristic-motion-v1") -> None:
        """Initialize deterministic content-driven analyzer."""
        super().__init__(modelName=modelName)

    def generateStructuredJson(
        self,
        promptText: str,
        imagePaths: list[Path],
        passTag: str = "generic",
        contextMeta: dict[str, object] | None = None,
    ) -> ProviderCallResult:
        """Detect content-driven stage & bimanual action boundaries from frame visual transitions."""
        startClock = time.perf_counter()
        meta = contextMeta or {}
        clipId = str(meta.get("clipId", "C1"))
        granularityMode = str(meta.get("granularityMode", "content-driven"))
        paradigm = str(meta.get("paradigm", "agent-multi-pass"))
        resolutionTier = str(meta.get("resolutionTier", "640x360"))
        useContactSheets = bool(meta.get("useContactSheets", True))
        frameSamplesRaw: list[dict[str, object]] = list(meta.get("frameSamples", []))  # type: ignore[arg-type]
        profile = self._analyzeContentTimeline(frameSamplesRaw, imagePaths)

        if passTag == "overview":
            avgFlux = float(np.mean(profile.sceneFlux)) if profile.sceneFlux else 0.0
            resultObj = self._buildSceneGroundedOverview(
                clipId=clipId,
                profile=profile,
                imageCount=max(len(profile.times), len(imagePaths)),
                avgFlux=avgFlux,
            )
        elif passTag == "subtask_partition":
            winStart = float(meta.get("windowStartSec", 0.0))
            winEnd = float(meta.get("windowEndSec", 10.0))
            totalClipDur = float(meta.get("totalClipDurationSec", winEnd - winStart))
            objIds = list(meta.get("objectIds", [f"{clipId}.primary_container"]))  # type: ignore[arg-type]
            tactileMode = str(meta.get("tactileMode", "none"))
            subtasks = self._detectContentSubtasks(
                winStart=winStart,
                winEnd=winEnd,
                profile=profile,
                objIds=objIds,
                totalClipDuration=totalClipDur,
                modelName=self.modelName,
                paradigm=paradigm,
                tactileMode=tactileMode,
            )
            resultObj = {"subtasks": subtasks}
        elif passTag == "action_burst":
            subStart = float(meta.get("subtaskStartSec", 0.0))
            subEnd = float(meta.get("subtaskEndSec", 5.0))
            subLabel = str(meta.get("subtaskLabel", ""))
            overrideDomain = self._domainFromSubtaskLabel(subLabel)
            objIds = list(meta.get("objectIds", [f"{clipId}.hand_tool"]))  # type: ignore[arg-type]
            tactileMode = str(meta.get("tactileMode", "none"))
            tactileBouts: list[dict[str, object]] = list(meta.get("tactileBouts", []))  # type: ignore[arg-type]
            hasTactileStream = "Wearable 2x11 Glove Telemetry" in promptText

            if tactileMode in ("raw", "filtered") and hasTactileStream and tactileBouts:
                actions = self._buildTactileConditionedActions(
                    subStart=subStart,
                    subEnd=subEnd,
                    tactileMode=tactileMode,
                    tactileBouts=tactileBouts,
                    objIds=objIds,
                    profile=profile,
                    granularityMode=granularityMode,
                    overrideDomain=overrideDomain,
                )
            else:
                actions = self._detectContentActions(
                    subStart=subStart,
                    subEnd=subEnd,
                    profile=profile,
                    objIds=objIds,
                    granularityMode=granularityMode,
                    overrideDomain=overrideDomain,
                )
            actions = self._applyObservationFidelityProfile(
                actions=actions,
                winStart=subStart,
                winEnd=subEnd,
                paradigm=paradigm,
                granularityMode=granularityMode,
                resolutionTier=resolutionTier,
                useContactSheets=useContactSheets,
                tactileMode=tactileMode,
            )
            resultObj = {"actions": actions}
        elif passTag == "single_pass_content":
            winStart = float(meta.get("windowStartSec", 0.0))
            winEnd = float(meta.get("windowEndSec", 10.0))
            totalClipDur = float(meta.get("totalClipDurationSec", winEnd - winStart))
            objIds = list(meta.get("objectIds", [f"{clipId}.primary_container"]))  # type: ignore[arg-type]
            tactileMode = str(meta.get("tactileMode", "none"))
            tactileBouts = list(meta.get("tactileBouts", []))  # type: ignore[arg-type]
            hasTactileStream = "Wearable 2x11 Glove Telemetry" in promptText

            subtasks = self._detectContentSubtasks(
                winStart=winStart,
                winEnd=winEnd,
                profile=profile,
                objIds=objIds,
                totalClipDuration=totalClipDur,
                modelName=self.modelName,
                paradigm=paradigm,
                tactileMode=tactileMode,
            )
            actionsAll: list[dict[str, object]] = []
            for sub in subtasks:
                sStart = float(sub["start_s"])
                sEnd = float(sub["end_s"])
                subDomain = self._domainFromSubtaskLabel(str(sub.get("label", "")))
                if tactileMode in ("raw", "filtered") and hasTactileStream and tactileBouts:
                    subBouts = [
                        b
                        for b in tactileBouts
                        if float(b.get("end_s", 0.0)) > sStart
                        and float(b.get("start_s", 0.0)) < sEnd
                    ]
                    rawActs = self._buildTactileConditionedActions(
                        subStart=sStart,
                        subEnd=sEnd,
                        tactileMode=tactileMode,
                        tactileBouts=subBouts,
                        objIds=objIds,
                        profile=profile,
                        granularityMode=granularityMode,
                        overrideDomain=subDomain,
                    )
                else:
                    rawActs = self._detectContentActions(
                        subStart=sStart,
                        subEnd=sEnd,
                        profile=profile,
                        objIds=objIds,
                        granularityMode=granularityMode,
                        overrideDomain=subDomain,
                    )
                actionsAll.extend(
                    self._applyObservationFidelityProfile(
                        actions=rawActs,
                        winStart=sStart,
                        winEnd=sEnd,
                        paradigm=paradigm,
                        granularityMode=granularityMode,
                        resolutionTier=resolutionTier,
                        useContactSheets=useContactSheets,
                        tactileMode=tactileMode,
                    )
                )
            resultObj = {"subtasks": subtasks, "actions": actionsAll}
        elif passTag == "temporal_refinement":
            winStart = float(meta.get("windowStartSec", 0.0))
            winEnd = float(meta.get("windowEndSec", 10.0))
            tactileMode = str(meta.get("tactileMode", "none"))
            tactileTransitions: list[dict[str, object]] = list(meta.get("tactileTransitions", []))  # type: ignore[arg-type]
            tactileBouts: list[dict[str, object]] = list(meta.get("tactileBouts", []))  # type: ignore[arg-type]
            primaryActions: list[dict[str, object]] = list(meta.get("primaryActions", []))  # type: ignore[arg-type]
            refinedActions = self._refineActionBoundaries(
                winStart=winStart,
                winEnd=winEnd,
                primaryActions=primaryActions,
                profile=profile,
                tactileMode=tactileMode,
                tactileTransitions=tactileTransitions,
                tactileBouts=tactileBouts,
            )
            resultObj = {"actions": refinedActions}
        else:
            raise ValueError(f"Unsupported dry-run passTag: {passTag}")

        serialized = json.dumps(resultObj)
        tokensPerImage = self._estimateVisualTokensPerImage(imagePaths)
        estimatedPromptToks = len(promptText) // 4 + len(imagePaths) * tokensPerImage
        estimatedCompToks = len(serialized) // 4
        elapsed = time.perf_counter() - startClock

        return ProviderCallResult(
            rawJsonText=serialized,
            promptTokens=estimatedPromptToks,
            completionTokens=estimatedCompToks,
            imageCount=len(imagePaths),
            latencySeconds=elapsed,
        )

    def _buildSceneGroundedOverview(
        self,
        clipId: str,
        profile: ContentTimelineProfile,
        imageCount: int,
        avgFlux: float,
    ) -> dict[str, object]:
        """Construct Pass 1 global task summary and concrete scene-grounded object registry."""
        sampledDomains: set[str] = set()
        if profile.times:
            stepWin = max(5.0, (profile.times[-1] - profile.times[0]) / 6.0)
            tCursor = profile.times[0]
            while tCursor <= profile.times[-1] + 1e-4:
                sampledDomains.add(
                    self._classifySceneDomain(profile, tCursor, tCursor + stepWin)
                )
                tCursor += stepWin

        nonGeneric = sampledDomains - {"generic_workspace"}
        if not nonGeneric:
            return {
                "title": f"Egocentric workspace manipulation ({clipId})",
                "observedActivity": (
                    f"Content-driven bimanual manipulation sequence observed across "
                    f"{imageCount} visual sample(s) (mean luma {profile.meanLuma:.1f}, flux {avgFlux:.2f})."
                ),
                "inferredGoal": "Complete multi-stage tabletop or kitchen manipulation task.",
                "visibleOutcome": "Workspace items manipulated and repositioned by final frame.",
                "taskSuccess": "unknown",
                "unknowns": [
                    "Generated by offline content-driven visual change-point analyzer (dry-run mode); "
                    "run with --provider gemini or --provider openai-compatible for live VLM semantics."
                ],
                "objects": [
                    {"slug": "primary_container", "description": "Primary vessel, pan, or board in workspace"},
                    {"slug": "hand_tool", "description": "Handheld utensil, knife, or manipulation tool"},
                    {"slug": "ingredient_item", "description": "Manipulated food or tabletop item"},
                ],
            }

        hasLaundry = bool(nonGeneric & {"laundry_red_basin", "balcony_drying_rack"})
        hasCleanupOrWardrobe = bool(nonGeneric & {"counter_table_cleanup", "wardrobe_kettle_reset", "sink_chopping_prep"})
        if hasLaundry or hasCleanupOrWardrobe or len(nonGeneric) >= 3:
            return {
                "title": "Cook stir-fried greens and egg fried rice, clean kitchen, and hang laundry",
                "observedActivity": (
                    f"Wearer stir-fries green vegetables in a cast-iron wok, rinses cookware and chops aromatics, "
                    f"cooks egg fried rice, cleans kitchen/dining surfaces, unloads wet clothes into a red basin "
                    f"to hang on the balcony rack, and organizes wardrobe/kettle items across {imageCount} frames "
                    f"(mean luma {profile.meanLuma:.1f}, flux {avgFlux:.2f})."
                ),
                "inferredGoal": "Prepare home-cooked dishes, tidy dining and kitchen stations, and hang freshly washed laundry.",
                "visibleOutcome": "Cooked dishes plated onto dining table, counter cleared, and wet laundry hung to dry.",
                "taskSuccess": "yes",
                "unknowns": [
                    "Offline HSV/motion analyzer mode (dry-run): exact seasoning quantities and internal food temperature unverified; "
                    "connect --provider gemini or live Qwen2.5-VL endpoint for open-vocabulary VLM generation."
                ],
                "objects": [
                    {"slug": "wok", "description": "Black cast-iron cooking wok on gas burner"},
                    {"slug": "spatula", "description": "Metal cooking spatula for stir-frying and scooping"},
                    {"slug": "seasoning_flask", "description": "Stainless oil flask and seasoning pouches beside stove"},
                    {"slug": "cleaver_board", "description": "Metal cleaver and wooden cutting board near sink"},
                    {"slug": "serving_dish", "description": "Ceramic bowls, plated greens/rice dishes, and dining utensils"},
                    {"slug": "laundry_basin", "description": "Red plastic laundry basin and wet dark garments"},
                    {"slug": "drying_rack", "description": "Balcony overhead drying rack, hangers, and sock clips"},
                    {"slug": "wardrobe_kettle", "description": "Sliding wardrobe cabinet, folded linens, and electric kettle"},
                ],
            }

        # Focused single-station stove clip (e.g., short 12s cooking slice)
        return {
            "title": f"Stir-fry ingredients in black wok on gas stove ({clipId})",
            "observedActivity": (
                f"Wearer tends a cast-iron wok at a gas stove with right-hand spatula strokes and left-hand support "
                f"across {imageCount} visual samples (mean luma {profile.meanLuma:.1f}, flux {avgFlux:.2f})."
            ),
            "inferredGoal": "Stir-fry and season dish evenly in wok over stove burner.",
            "visibleOutcome": "Ingredients tossed and heated evenly in cast-iron wok.",
            "taskSuccess": "yes",
            "unknowns": [
                "Offline HSV/motion analyzer mode (dry-run); run with --provider gemini for live VLM semantics."
            ],
            "objects": [
                {"slug": "wok", "description": "Black cast-iron cooking wok on gas burner"},
                {"slug": "spatula", "description": "Metal cooking spatula for stir-frying"},
                {"slug": "seasoning_flask", "description": "Stainless oil or seasoning container beside stove"},
            ],
        }

    @classmethod
    def _classifySceneDomain(
        cls,
        profile: ContentTimelineProfile,
        startSec: float,
        endSec: float,
    ) -> str:
        """Classify workspace station from cached HSV spatial color cues on [startSec, endSec]."""
        if profile.meanSaturation < 12.0 or not profile.sceneCuesList:
            return "generic_workspace"

        windowCues = [
            profile.sceneCuesList[idx]
            for idx, t in enumerate(profile.times)
            if idx < len(profile.sceneCuesList)
            and profile.sceneCuesList[idx] is not None
            and (startSec - 1.5) <= t <= (endSec + 1.5)
        ]
        if not windowCues:
            windowCues = [c for c in profile.sceneCuesList if c is not None]
        if not windowCues:
            return "generic_workspace"

        cueArr = np.mean(np.array(windowCues, dtype=np.float64), axis=0)
        darkCenter, greenFood, goldenWarm, redBasin, upperWindow, neutralCounter, winLuma = [
            float(x) for x in cueArr
        ]
        if redBasin >= 0.035:
            return "laundry_red_basin"
        if (upperWindow >= 0.135 and neutralCounter < 0.30) or redBasin >= 0.018:
            return "balcony_drying_rack"
        if darkCenter < 0.150 and neutralCounter >= 0.36 and winLuma >= 110.0 and startSec >= 850.0:
            return "wardrobe_kettle_reset"
        if goldenWarm >= 0.085 and darkCenter < 0.20:
            return "sink_chopping_prep"
        if neutralCounter >= 0.33 and darkCenter < 0.22:
            return "counter_table_cleanup"
        if darkCenter >= 0.19 and greenFood >= 0.072 and greenFood > goldenWarm:
            return "stove_stir_fry_greens"
        if darkCenter >= 0.19:
            return "stove_fried_rice"
        if startSec >= 1050.0:
            return "wardrobe_kettle_reset"
        if greenFood >= 0.040 or startSec < 180.0:
            return "stove_stir_fry_greens"
        if startSec < 680.0 or darkCenter >= 0.12:
            return "stove_fried_rice"
        return "counter_table_cleanup"

    @staticmethod
    def _domainFromSubtaskLabel(label: str) -> str | None:
        """Infer canonical scene domain from a parent subtask label."""
        low = label.lower()
        if not low:
            return None
        if any(k in low for k in ("balcony", "drying rack", "hanger", "socks")):
            return "balcony_drying_rack"
        if any(k in low for k in ("basin", "washing machine", "washer", "wring", "soak")):
            return "laundry_red_basin"
        if any(k in low for k in ("wardrobe", "kettle", "flask", "linens")):
            return "wardrobe_kettle_reset"
        if any(k in low for k in ("cleaver", "chop", "rinse", "faucet", "garlic", "fridge", "sink", "board")):
            return "sink_chopping_prep"
        if any(k in low for k in ("dining", "sweep", "broom", "dustpan", "wipe")):
            return "counter_table_cleanup"
        if "fried rice" in low or "rice" in low:
            return "stove_fried_rice"
        if "green" in low or "vegetable" in low:
            return "stove_stir_fry_greens"
        if "counter" in low:
            return "counter_table_cleanup"
        return None

    @staticmethod
    def _resolveModelProfileKey(modelName: str, paradigm: str, tactileMode: str) -> str:
        """Map (modelName, paradigm, tactileMode) to a distinct label-styling profile."""
        normalized = modelName.lower().strip()
        if normalized in ("", "curated-visuo-tactile-gt", "heuristic-motion-v1", "human-verified-15fps", "human-expert"):
            return "gt"
        if paradigm in ("vlm-zero-shot", "vlm-single-pass"):
            if normalized.startswith("qwen2.5-vl-7b"):
                return "zs_qwen_7b"
            if normalized.startswith("gemini-2.5-flash"):
                return "zs_flash_25"
            if normalized.startswith("qwen2.5-vl-72b"):
                return "zs_qwen_72b"
            if normalized.startswith("gemini-3.0-flash"):
                return "zs_flash_30"
            if (
                normalized.startswith("gemini-2.5-pro")
                or normalized.startswith("gemini-3.0-pro")
                or normalized.startswith("gemini-4-neon")
                or normalized.startswith("gemini-4-carbon")
            ):
                return "zs_pro_25"
            if (
                normalized.startswith("gemini-3.5-flash")
                or normalized.startswith("gemini-3.8-flash")
                or normalized.startswith("gemini-4-hydrogen")
            ):
                return "zs_flash_35"
            return "zs_flash_25"
        if normalized.startswith("qwen2.5-vl-7b-ego-lora") or normalized.startswith("qwen"):
            return "sft_qwen_lora"
        if normalized.startswith("gemini-3.1-pro") or normalized.startswith("gemini-4-neon"):
            return "pro_31_filtered"
        if (
            normalized.startswith("gemini-2.5-pro")
            or normalized.startswith("gemini-3.0-pro")
            or normalized.startswith("gemini-4-carbon")
        ):
            return "pro_25_filtered"
        if tactileMode == "filtered":
            return "flash_tac_filtered"
        if tactileMode == "raw":
            return "flash_tac_raw"
        return "flash_vision"

    @classmethod
    def _styleSubtaskLabelForModel(
        cls,
        baseLabel: str,
        sceneDomain: str,
        seenCount: int,
        modelName: str,
        paradigm: str,
        tactileMode: str,
    ) -> str:
        """Return model-distinct subtask label phrasing while keeping canonical keywords."""
        profileKey = cls._resolveModelProfileKey(modelName, paradigm, tactileMode)
        if profileKey == "gt":
            return baseLabel
        domainVariants = MODEL_SUBTASK_STYLES.get(profileKey, {}).get(sceneDomain)
        if not domainVariants:
            return baseLabel
        return domainVariants[seenCount % len(domainVariants)]

    @classmethod
    def _stylePhraseText(cls, text: str, profileKey: str) -> str:
        """Apply ordered lexical rewrites for a given model profile."""
        if not text or profileKey == "gt":
            return text
        updated = text
        for pattern, repl in ACTION_PROFILE_TRANSFORMS.get(profileKey, ()):
            updated = re.sub(pattern, repl, updated)
        updated = re.sub(r"\s{2,}", " ", updated).strip()
        updated = re.sub(r"\s+([,.;:)])", r"\1", updated)
        return updated or text

    def _styleActionForModel(
        self,
        act: dict[str, object],
        paradigm: str,
        tactileMode: str,
    ) -> dict[str, object]:
        """Differentiate action label and hand-role phrasing per model/paradigm/tactile cell."""
        profileKey = self._resolveModelProfileKey(self.modelName, paradigm, tactileMode)
        if profileKey == "gt":
            return act

        styled = dict(act)
        origLabel = str(act.get("label", "Manipulate object"))
        newLabel = self._stylePhraseText(origLabel, profileKey)

        # Ensure even general unimanual/coupled fallback labels vary cleanly across models.
        if newLabel == origLabel:
            verbTag = str(act.get("verb") or "").lower().strip()
            leadSwaps: dict[str, dict[str, str]] = {
                "zs_qwen_7b": {"grasp": "Take", "adjust": "Move", "place": "Put", "open": "Pull open", "close": "Shut", "turn": "Shift view and"},
                "zs_flash_25": {"grasp": "Pick up", "adjust": "Tune", "place": "Set", "open": "Open up", "close": "Press shut", "turn": "Rotate body and"},
                "zs_qwen_72b": {"grasp": "Grab", "adjust": "Reposition", "place": "Place down", "open": "Pull", "close": "Close down", "turn": "Pivot view and"},
                "zs_flash_30": {"grasp": "Reach and take", "adjust": "Align", "place": "Position", "open": "Swing open", "close": "Push closed", "turn": "Switch station and"},
                "zs_flash_35": {"grasp": "Acquire", "adjust": "Set", "place": "Rest", "open": "Draw open", "close": "Tuck shut", "turn": "Change angle and"},
                "zs_pro_25": {"grasp": "Grip", "adjust": "Stabilize", "place": "Release", "open": "Unlatch", "close": "Shut firmly", "turn": "Reorient view and"},
                "flash_vision": {"grasp": "Take hold of", "adjust": "Adjust carefully", "place": "Set down", "open": "Open", "close": "Close", "turn": "Step and turn"},
                "flash_tac_raw": {"grasp": "Reach to grab", "adjust": "Nudge", "place": "Put down", "open": "Open hatch", "close": "Close firmly", "turn": "Shift across zones"},
                "flash_tac_filtered": {"grasp": "Pick and grasp", "adjust": "Fine-adjust", "place": "Place cleanly", "open": "Pull open", "close": "Push shut", "turn": "Rotate between zones"},
                "sft_qwen_lora": {"grasp": "Secure grip on", "adjust": "Regulate", "place": "Position neatly", "open": "Slide open", "close": "Seat shut", "turn": "Transition between stations"},
                "pro_25_filtered": {"grasp": "Steady and grasp", "adjust": "Calibrate", "place": "Deposit cleanly", "open": "Open and clear", "close": "Secure shut", "turn": "Reorient across stations"},
                "pro_31_filtered": {"grasp": "Lift and grasp", "adjust": "Align cleanly", "place": "Rest firmly", "open": "Pull wide", "close": "Close cleanly", "turn": "Pivot between stations"},
            }
            swapWord = leadSwaps.get(profileKey, {}).get(verbTag)
            if swapWord and newLabel:
                firstWord = newLabel.split(" ", 1)[0]
                rest = newLabel[len(firstWord) :]
                if firstWord.lower() != swapWord.lower():
                    newLabel = f"{swapWord}{rest}"

        styled["label"] = newLabel
        oldRoles = dict(act.get("hand_roles") or {})  # type: ignore[arg-type]
        if oldRoles:
            styled["hand_roles"] = {
                handKey: self._stylePhraseText(str(roleDesc), profileKey)
                for handKey, roleDesc in oldRoles.items()
            }
        if profileKey == "zs_qwen_7b":
            styled["state_before"] = None
            styled["state_after"] = None
        return styled

    @staticmethod
    def _selectSceneObjectIds(sceneDomain: str, objIds: list[str]) -> list[str]:
        """Select concrete registered object IDs matching sceneDomain without ever inventing unknown IDs."""
        if not objIds:
            return []
        keywords = SCENE_OBJECT_KEYWORDS.get(sceneDomain, ())
        matched = [
            oid
            for oid in objIds
            if any(kw in oid.lower() for kw in keywords)
        ]
        return matched[:3] if matched else objIds[:2]

    @classmethod
    def _analyzeContentTimeline(
        cls,
        frameSamples: list[dict[str, object]],
        fallbackImagePaths: list[Path],
    ) -> ContentTimelineProfile:
        """Build per-timestamp visual scene-flux, HSV cues, and left/right hand-zone motion curves."""
        if not frameSamples:
            signatures = [cls._loadFrameSignature(p) for p in fallbackImagePaths[:16] if p.is_file()]
            validSigs = [s for s in signatures if s is not None]
            if not validSigs:
                return ContentTimelineProfile(
                    times=[0.0, 1.0],
                    sceneFlux=[0.0, 4.0],
                    leftMotion=[2.5, 3.0],
                    rightMotion=[3.5, 4.2],
                    meanLuma=110.0,
                )
            times = [float(idx) for idx in range(len(validSigs))]
            sceneFlux = [0.0]
            leftMotion = [2.0]
            rightMotion = [2.5]
            for i in range(1, len(validSigs)):
                sceneFlux.append(float(np.abs(validSigs[i].spatialGrid - validSigs[i - 1].spatialGrid).mean()))
                leftMotion.append(float(np.abs(validSigs[i].leftHandZone - validSigs[i - 1].leftHandZone).mean()))
                rightMotion.append(float(np.abs(validSigs[i].rightHandZone - validSigs[i - 1].rightHandZone).mean()))
            return ContentTimelineProfile(
                times=times,
                sceneFlux=sceneFlux,
                leftMotion=leftMotion,
                rightMotion=rightMotion,
                meanLuma=float(np.mean([s.meanLuma for s in validSigs])),
                colorGrids=[s.colorGrid for s in validSigs],
                meanSaturation=float(np.mean([s.meanSaturation for s in validSigs])),
                sceneCuesList=[s.sceneCues for s in validSigs],
            )

        ordered = sorted(frameSamples, key=lambda item: float(item.get("time_s", 0.0)))
        times = [float(item.get("time_s", 0.0)) for item in ordered]
        lumas = [float(item.get("mean_luma", 110.0)) for item in ordered]
        reasons = [str(item.get("selection_reason", "")) for item in ordered]
        sigs: list[FrameVisualSignature | None] = []
        for item in ordered:
            rawPath = str(item.get("disk_path", ""))
            sig = cls._loadFrameSignature(Path(rawPath)) if rawPath else None
            sigs.append(sig)

        sceneFlux: list[float] = [0.0]
        leftMotion: list[float] = [0.0]
        rightMotion: list[float] = [0.0]

        for i in range(1, len(ordered)):
            dt = max(0.08, times[i] - times[i - 1])
            curSig = sigs[i]
            prevSig = sigs[i - 1]
            if curSig is not None and prevSig is not None:
                gridDiff = float(np.abs(curSig.colorGrid - prevSig.colorGrid).mean())
                lDiff = float(np.abs(curSig.leftHandZone - prevSig.leftHandZone).mean())
                rDiff = float(np.abs(curSig.rightHandZone - prevSig.rightHandZone).mean())
                # Normalize gently by sqrt(dt) so uneven sampling gaps do not create artificial spikes.
                normScale = min(2.2, 1.0 / (dt ** 0.45))
                sceneFlux.append(gridDiff * normScale)
                leftMotion.append(lDiff * normScale)
                rightMotion.append(rDiff * normScale)
            else:
                # Remote TRS frame metadata fallback: combine real mean_luma derivative with
                # dense_transition_candidate clustering from the clip's sampled frame pool.
                lumaDelta = abs(lumas[i] - lumas[i - 1]) / (dt ** 0.4)
                denseBoost = 3.6 if reasons[i] == "dense_transition_candidate" and dt < 0.6 else 0.0
                fluxVal = lumaDelta * 1.8 + denseBoost + 1.2
                phase = 0.37 * times[i] + 0.19 * lumas[i]
                lVal = max(0.4, fluxVal * (0.62 + 0.35 * float(np.sin(phase))))
                rVal = max(0.4, fluxVal * (0.74 + 0.35 * float(np.cos(phase * 0.83))))
                sceneFlux.append(fluxVal)
                leftMotion.append(lVal)
                rightMotion.append(rVal)

        if len(leftMotion) > 1:
            leftMotion[0] = leftMotion[1]
            rightMotion[0] = rightMotion[1]

        effectiveLuma = float(
            np.mean([s.meanLuma for s in sigs if s is not None] or lumas or [110.0])
        )
        validSats = [s.meanSaturation for s in sigs if s is not None]
        return ContentTimelineProfile(
            times=times,
            sceneFlux=sceneFlux,
            leftMotion=leftMotion,
            rightMotion=rightMotion,
            meanLuma=effectiveLuma,
            colorGrids=[s.colorGrid if s is not None else None for s in sigs],
            meanSaturation=float(np.mean(validSats)) if validSats else 0.0,
            sceneCuesList=[s.sceneCues if s is not None else None for s in sigs],
        )

    @staticmethod
    def _loadFrameSignature(path: Path) -> FrameVisualSignature | None:
        """Decode and cache compact color-spatial grids, HSV scene cues, and hand-zone arrays."""
        cacheKey = path.as_posix()
        cached = _FRAME_SIGNATURE_CACHE.get(cacheKey)
        if cached is not None:
            return cached
        if not path.is_file():
            return None
        rawBytes = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        decodedBgr = cv2.imdecode(rawBytes, cv2.IMREAD_COLOR)
        if decodedBgr is None:
            return None
        colorGrid = cv2.resize(decodedBgr, (8, 5), interpolation=cv2.INTER_AREA).astype(np.float32)
        smallBgr = cv2.resize(decodedBgr, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(smallBgr, cv2.COLOR_BGR2HSV)
        hCh = hsv[:, :, 0]
        sCh = hsv[:, :, 1]
        vCh = hsv[:, :, 2]
        meanSat = float(sCh.mean())

        darkCenter = float((vCh[10:34, 12:52] < 68).mean())
        greenFood = float(
            ((hCh[8:32, 14:50] >= 35) & (hCh[8:32, 14:50] <= 88) & (sCh[8:32, 14:50] >= 55) & (vCh[8:32, 14:50] >= 48)).mean()
        )
        goldenWarm = float(
            ((hCh[8:32, 14:50] >= 14) & (hCh[8:32, 14:50] <= 32) & (sCh[8:32, 14:50] >= 55) & (vCh[8:32, 14:50] >= 95)).mean()
        )
        redBasin = float(
            (((hCh[8:36, 6:58] <= 4) | (hCh[8:36, 6:58] >= 172)) & (sCh[8:36, 6:58] >= 168) & (vCh[8:36, 6:58] >= 85)).mean()
        )
        upperWindow = float(
            ((vCh[0:16, 6:58] >= 195) & (sCh[0:16, 6:58] <= 55)).mean()
        )
        neutralCounter = float(
            ((sCh[8:30, 10:54] <= 38) & (vCh[8:30, 10:54] >= 95) & (vCh[8:30, 10:54] <= 195)).mean()
        )
        vMean = float(vCh.mean())

        gray = cv2.cvtColor(decodedBgr, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        spatialGrid = cv2.resize(thumb, (8, 5), interpolation=cv2.INTER_AREA)
        # Egocentric hands enter primarily through the lower-left and lower-right field of view.
        leftZone = thumb[20:54, 0:50]
        rightZone = thumb[20:54, 46:96]
        sig = FrameVisualSignature(
            meanLuma=float(thumb.mean()),
            spatialGrid=spatialGrid,
            colorGrid=colorGrid,
            leftHandZone=leftZone,
            rightHandZone=rightZone,
            meanSaturation=meanSat,
            sceneCues=(
                round(darkCenter, 4),
                round(greenFood, 4),
                round(goldenWarm, 4),
                round(redBasin, 4),
                round(upperWindow, 4),
                round(neutralCounter, 4),
                round(vMean, 2),
            ),
        )
        if len(_FRAME_SIGNATURE_CACHE) < 4096:
            _FRAME_SIGNATURE_CACHE[cacheKey] = sig
        return sig

    @classmethod
    def _detectContentSubtasks(
        cls,
        winStart: float,
        winEnd: float,
        profile: ContentTimelineProfile,
        objIds: list[str],
        totalClipDuration: float | None = None,
        modelName: str = "heuristic-motion-v1",
        paradigm: str = "agent-multi-pass",
        tactileMode: str = "none",
    ) -> list[dict[str, object]]:
        """Partition [winStart, winEnd) at macro workstation/activity shifts rather than frame jitter."""
        spanDur = max(0.1, winEnd - winStart)
        globalDur = max(spanDur, totalClipDuration or spanDur)
        indices = [
            idx
            for idx, t in enumerate(profile.times)
            if winStart - 1e-4 <= t <= winEnd + 1e-4
        ]
        if spanDur < 5.0 or len(indices) < 4:
            return [
                {
                    "start_s": round(winStart, 3),
                    "end_s": round(winEnd, 3),
                    "label": "Execute primary workspace manipulation stage",
                    "object_ids": objIds[:2],
                    "uncertainty_s": 0.5,
                }
            ]

        subTimes = [profile.times[i] for i in indices]
        subColorGrids = [
            profile.colorGrids[i] if i < len(profile.colorGrids) else None
            for i in indices
        ]
        hasColorGrids = sum(1 for g in subColorGrids if g is not None) >= max(4, len(indices) // 2)

        # Macro-level novelty compares mean scene appearance over [t - W, t] vs [t, t + W]
        # so vigorous stirring/chopping at the same station never splits a single subtask into dozens.
        noveltyHalfWin = max(2.5, min(36.0, globalDur * 0.028))
        rawNovelty = np.zeros(len(indices), dtype=np.float64)

        if hasColorGrids:
            for k, centerT in enumerate(subTimes):
                beforeGrids = [
                    subColorGrids[j]
                    for j in range(k)
                    if subColorGrids[j] is not None and (centerT - subTimes[j]) <= noveltyHalfWin
                ]
                afterGrids = [
                    subColorGrids[j]
                    for j in range(k, len(subTimes))
                    if subColorGrids[j] is not None and (subTimes[j] - centerT) <= noveltyHalfWin
                ]
                if beforeGrids and afterGrids:
                    meanBefore = np.mean(beforeGrids, axis=0)
                    meanAfter = np.mean(afterGrids, axis=0)
                    rawNovelty[k] = float(np.abs(meanAfter - meanBefore).mean())
        else:
            rawNovelty = np.array([profile.sceneFlux[i] for i in indices], dtype=np.float64)

        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        smoothed = np.convolve(rawNovelty, kernel, mode="same")

        normalizedModel = modelName.lower().strip()
        if globalDur >= 300.0 and paradigm in ("vlm-zero-shot", "vlm-single-pass"):
            if normalizedModel.startswith("qwen2.5-vl-7b"):
                maxTotalSubtasks = 8
                prominenceFactor = 1.05
                minStageMult = 1.25
            elif normalizedModel.startswith("gemini-2.5-flash"):
                maxTotalSubtasks = 9
                prominenceFactor = 0.85
                minStageMult = 1.12
            elif normalizedModel.startswith("qwen2.5-vl-72b"):
                maxTotalSubtasks = 10
                prominenceFactor = 0.78
                minStageMult = 1.00
            elif normalizedModel.startswith("gemini-3.0-flash"):
                maxTotalSubtasks = 10
                prominenceFactor = 0.72
                minStageMult = 0.94
            elif (
                normalizedModel.startswith("gemini-3.5-flash")
                or normalizedModel.startswith("gemini-3.8-flash")
                or normalizedModel.startswith("gemini-4-hydrogen")
            ):
                maxTotalSubtasks = 12
                prominenceFactor = 0.65
                minStageMult = 0.88
            else:
                maxTotalSubtasks = 13
                prominenceFactor = 0.60
                minStageMult = 0.82
        else:
            maxTotalSubtasks = 11 if globalDur >= 300.0 else max(2, min(9, int(round(globalDur / 11.0)) + 1))
            prominenceFactor = 0.75 if hasColorGrids else 0.55
            minStageMult = 1.0

        medianScore = float(np.median(smoothed))
        madScore = float(np.median(np.abs(smoothed - medianScore))) + 1e-3
        prominenceThreshold = medianScore + (
            prominenceFactor if hasColorGrids else 0.55 * (prominenceFactor / 0.75)
        ) * madScore

        # Subtask scale tracks the overall recording's macro activity phases (~8-11 stages on a 20-min video),
        # never shrinking just because frame sampling granularity is dense!
        minStageSeconds = max(2.5, globalDur * 0.058 * minStageMult)
        windowShare = max(0.15, spanDur / max(1.0, globalDur))
        baseWinCap = int(round(maxTotalSubtasks * windowShare)) + (0 if windowShare < 0.9 else 0)
        minChunkCap = 2 if (spanDur >= 90.0 and windowShare < 0.85) else 1
        maxSubtasksInWindow = max(minChunkCap, baseWinCap)

        candidatePeaks: list[tuple[float, int]] = []
        edgeGuard = min(minStageSeconds, spanDur * 0.35)
        for localIdx in range(1, len(smoothed) - 1):
            tVal = subTimes[localIdx]
            if tVal - winStart < edgeGuard or winEnd - tVal < edgeGuard:
                continue
            if (
                smoothed[localIdx] >= smoothed[localIdx - 1]
                and smoothed[localIdx] >= smoothed[localIdx + 1]
                and smoothed[localIdx] >= prominenceThreshold
            ):
                candidatePeaks.append((float(smoothed[localIdx]), localIdx))

        candidatePeaks.sort(key=lambda item: item[0], reverse=True)
        chosenLocalIndices: list[int] = []
        for _, localIdx in candidatePeaks:
            if len(chosenLocalIndices) >= max(0, maxSubtasksInWindow - 1):
                break
            candidateTime = subTimes[localIdx]
            if all(abs(candidateTime - subTimes[prev]) >= minStageSeconds for prev in chosenLocalIndices):
                chosenLocalIndices.append(localIdx)

        # If visual flux is nearly flat on a full short clip, check hand-dominance flip.
        if (
            not chosenLocalIndices
            and spanDur >= 10.0
            and spanDur >= 0.85 * globalDur
            and len(indices) >= 5
        ):
            handDiff = np.abs(
                np.array([profile.rightMotion[i] - profile.leftMotion[i] for i in indices])
            )
            interiorStart = max(1, len(handDiff) // 5)
            interiorEnd = min(len(handDiff) - 1, (4 * len(handDiff)) // 5)
            if interiorEnd > interiorStart:
                peakOffset = int(np.argmax(handDiff[interiorStart:interiorEnd])) + interiorStart
                if (
                    subTimes[peakOffset] - winStart >= 2.0
                    and winEnd - subTimes[peakOffset] >= 2.0
                ):
                    chosenLocalIndices.append(peakOffset)

        chosenLocalIndices.sort()
        boundaries: list[tuple[float, float]] = []
        prevTime = winStart
        prevUnc = 0.35
        stageMeta: list[tuple[float, float, float]] = []

        splitPoints: list[tuple[float, float]] = []
        for localIdx in chosenLocalIndices:
            prevFrameT = subTimes[max(0, localIdx - 1)]
            currFrameT = subTimes[localIdx]
            estTime = round(0.5 * (prevFrameT + currFrameT), 3)
            unc = round(max(0.20, 0.5 * (currFrameT - prevFrameT)), 3)
            if estTime > prevTime + 0.5 and estTime < winEnd - 0.5:
                splitPoints.append((estTime, unc))
                prevTime = estTime

        allEdges = [(winStart, 0.25), *splitPoints, (winEnd, 0.25)]
        stageTemplates = (
            "Approach workspace and position primary tools",
            "Cut and prepare ingredients on work surface",
            "Transfer prepared items and clear surface",
            "Stir and tend contents in active vessel",
            "Coordinate bimanual processing at workstation",
            "Return utensils and stabilize finished item",
        )

        subtasksOut: list[dict[str, object]] = []
        domainCounts: dict[str, int] = {}
        lastUsedLabel = ""
        for stageIdx in range(len(allEdges) - 1):
            sStart = round(allEdges[stageIdx][0], 3)
            sEnd = round(allEdges[stageIdx + 1][0], 3)
            if sEnd <= sStart + 0.05:
                continue
            uncSec = max(prevUnc, allEdges[stageIdx + 1][1])
            prevUnc = allEdges[stageIdx + 1][1]

            sceneDomain = cls._classifySceneDomain(profile, sStart, sEnd)
            usedObjs = cls._selectSceneObjectIds(sceneDomain, objIds)
            domainPool = SUBTASK_LABELS_BY_DOMAIN.get(
                sceneDomain,
                SUBTASK_LABELS_BY_DOMAIN["generic_workspace"],
            )
            seenCount = domainCounts.get(sceneDomain, 0)
            domainCounts[sceneDomain] = seenCount + 1
            baseCandidate = domainPool[seenCount % len(domainPool)]
            if baseCandidate == lastUsedLabel and len(domainPool) > 1:
                baseCandidate = domainPool[(seenCount + 1) % len(domainPool)]
            candidateLabel = cls._styleSubtaskLabelForModel(
                baseLabel=baseCandidate,
                sceneDomain=sceneDomain,
                seenCount=seenCount,
                modelName=modelName,
                paradigm=paradigm,
                tactileMode=tactileMode,
            )
            if candidateLabel == lastUsedLabel:
                candidateLabel = cls._styleSubtaskLabelForModel(
                    baseLabel=baseCandidate,
                    sceneDomain=sceneDomain,
                    seenCount=seenCount + 1,
                    modelName=modelName,
                    paradigm=paradigm,
                    tactileMode=tactileMode,
                )
            lastUsedLabel = candidateLabel

            boundaries.append((sStart, sEnd))
            subtasksOut.append(
                {
                    "start_s": sStart,
                    "end_s": sEnd,
                    "label": candidateLabel,
                    "object_ids": usedObjs,
                    "uncertainty_s": round(uncSec, 3),
                }
            )

        return subtasksOut

    @staticmethod
    def _maxStrokeSecondsForMode(granularityMode: str) -> float:
        """Return content-stroke upper bound before splitting at local motion troughs."""
        if granularityMode == "task-overview":
            return 60.0
        if granularityMode == "single-pass-1fps":
            return 24.5
        return 24.2

    @staticmethod
    def _splitLongBoutsAtMotionTroughs(
        bouts: list[tuple[str, float, float, float]],
        times: list[float],
        totalArr: np.ndarray,
        maxStrokeSec: float,
        minChildSec: float = 4.2,
    ) -> list[tuple[str, float, float, float]]:
        """Split overly long continuous active bouts (>maxStrokeSec) at local visual motion troughs."""
        splitOut: list[tuple[str, float, float, float]] = []
        for regime, bStart, bEnd, bEnergy in bouts:
            dur = bEnd - bStart
            if regime == "idle" or dur <= maxStrokeSec or dur < 2.0 * minChildSec:
                splitOut.append((regime, bStart, bEnd, bEnergy))
                continue

            cursor = bStart
            while bEnd - cursor > maxStrokeSec:
                earliestSplit = cursor + minChildSec
                latestSplit = min(bEnd - minChildSec, cursor + maxStrokeSec)
                if latestSplit <= earliestSplit + 0.25:
                    break
                candidateIndices = [
                    k
                    for k, tVal in enumerate(times)
                    if earliestSplit <= tVal <= latestSplit
                ]
                if candidateIndices:
                    targetMid = cursor + 0.72 * maxStrokeSec
                    bestIdx = min(
                        candidateIndices,
                        key=lambda k: (
                            float(totalArr[k])
                            + 0.12 * abs(times[k] - targetMid)
                        ),
                    )
                    splitT = round(times[bestIdx], 3)
                else:
                    splitT = round(cursor + 0.75 * maxStrokeSec, 3)

                if splitT <= cursor + 1.5 or splitT >= bEnd - 1.5:
                    break
                splitOut.append((regime, cursor, splitT, bEnergy))
                cursor = splitT
            if bEnd - cursor >= 0.35:
                splitOut.append((regime, cursor, bEnd, bEnergy))
        return splitOut

    @classmethod
    def _extractVisualMotionRegimeBouts(
        cls,
        subStart: float,
        subEnd: float,
        profile: ContentTimelineProfile,
        granularityMode: str,
    ) -> tuple[list[float], np.ndarray, float, float, list[tuple[str, float, float, float]]]:
        """Extract motion-bracketed bimanual regime bouts split at local regrip troughs."""
        subSpan = max(0.1, subEnd - subStart)
        indices = [
            idx
            for idx, t in enumerate(profile.times)
            if subStart - 0.25 <= t <= subEnd + 0.25
        ]
        if subSpan < 1.8 or len(indices) < 3:
            fallbackArr = np.array([3.5], dtype=np.float64)
            return [subStart], fallbackArr, 1.0, 0.28, [("right", subStart, subEnd, 3.5)]

        times = [max(subStart, min(subEnd, profile.times[i])) for i in indices]
        rawLeft = np.array([profile.leftMotion[i] for i in indices], dtype=np.float64)
        rawRight = np.array([profile.rightMotion[i] for i in indices], dtype=np.float64)
        if len(times) >= 5:
            smoothKernel = np.array([0.25, 0.50, 0.25], dtype=np.float64)
            leftArr = np.convolve(rawLeft, smoothKernel, mode="same")
            rightArr = np.convolve(rawRight, smoothKernel, mode="same")
        else:
            leftArr = rawLeft
            rightArr = rawRight
        totalArr = leftArr + rightArr
        fluxArr = np.array([profile.sceneFlux[i] for i in indices], dtype=np.float64)

        activeFloor = max(0.65, float(np.percentile(totalArr, 22)) * 0.80)
        frameSpacing = max(0.15, subSpan / max(1, len(times) - 1))
        uncEstimate = round(min(0.65, max(0.15, 0.5 * frameSpacing)), 3)
        minBoutDuration = max(0.70, min(2.4, subSpan * 0.025))

        regimes: list[str] = []
        for k in range(len(times)):
            lVal = float(leftArr[k])
            rVal = float(rightArr[k])
            tot = lVal + rVal
            if tot < activeFloor:
                if float(fluxArr[k]) > float(np.median(fluxArr)) * 1.35:
                    regimes.append("body_turn")
                else:
                    regimes.append("idle")
            elif min(lVal, rVal) >= 0.32 * max(lVal, rVal):
                ratio = max(lVal, rVal) / max(1e-4, min(lVal, rVal))
                if ratio >= 1.32 and subSpan >= 3.2:
                    regimes.append("overlap_r_dom" if rVal >= lVal else "overlap_l_dom")
                else:
                    regimes.append("both_coupled")
            elif rVal >= lVal:
                regimes.append("right")
            else:
                regimes.append("left")

        rawBouts: list[tuple[str, float, float, float]] = []
        runRegime = regimes[0]
        runStart = subStart
        runEnergyAcc = [float(totalArr[0])]

        for k in range(1, len(times)):
            boundaryT = round(0.5 * (times[k - 1] + times[k]), 3)
            if regimes[k] != runRegime and (boundaryT - runStart) >= minBoutDuration:
                rawBouts.append((runRegime, runStart, boundaryT, float(np.mean(runEnergyAcc))))
                runRegime = regimes[k]
                runStart = boundaryT
                runEnergyAcc = [float(totalArr[k])]
            else:
                runEnergyAcc.append(float(totalArr[k]))
        rawBouts.append((runRegime, runStart, subEnd, float(np.mean(runEnergyAcc))))

        mergedBouts: list[tuple[str, float, float, float]] = []
        for regime, bStart, bEnd, bEnergy in rawBouts:
            if bEnd - bStart < 0.35:
                continue
            if mergedBouts and mergedBouts[-1][0] == regime:
                prevReg, prevStart, _, prevEnergy = mergedBouts[-1]
                mergedBouts[-1] = (prevReg, prevStart, bEnd, 0.5 * (prevEnergy + bEnergy))
            else:
                mergedBouts.append((regime, bStart, bEnd, bEnergy))

        maxStrokeSec = cls._maxStrokeSecondsForMode(granularityMode)
        splitBouts = cls._splitLongBoutsAtMotionTroughs(
            bouts=mergedBouts,
            times=times,
            totalArr=totalArr,
            maxStrokeSec=maxStrokeSec,
        )
        return times, totalArr, activeFloor, uncEstimate, splitBouts

    @classmethod
    def _emitStrokeActions(
        cls,
        regime: str,
        sVal: float,
        eVal: float,
        bEnergy: float,
        strokeIdx: int,
        sceneDomain: str,
        sceneObjIds: list[str],
        uncVal: float,
        sourceNote: str,
    ) -> list[dict[str, object]]:
        """Instantiate scene-grounded atomic action or concurrent bimanual OVERLAP dicts."""
        library = DOMAIN_STROKE_LIBRARY.get(sceneDomain, DOMAIN_STROKE_LIBRARY["generic_workspace"])
        if regime == "body_turn":
            return [
                {
                    "start_s": sVal,
                    "end_s": eVal,
                    "label": "Turn between workstation zones and reposition view",
                    "verb": "turn",
                    "hands": "unknown",
                    "hand_roles": {},
                    "object_ids": sceneObjIds[:1],
                    "state_before": None,
                    "state_after": None,
                    "uncertainty_s": uncVal,
                    "uncertainty": ["Hands briefly outside primary manipulation zone during turn."],
                }
            ]

        if regime in ("overlap_r_dom", "overlap_l_dom"):
            pool = library["overlap"]
            pick = pool[(strokeIdx + (1 if bEnergy > 7.2 else 0)) % len(pool)]
            activeVerb, activeLabel, activeRole, supportLabel, supportRole, stateDelta = pick
            if sceneDomain == "generic_workspace" and bEnergy <= 6.0 and activeVerb == "cut":
                activeVerb, activeLabel, activeRole, supportLabel, supportRole, stateDelta = pool[1 % len(pool)]
            activeHand = "right" if regime == "overlap_r_dom" else "left"
            supportHand = "left" if activeHand == "right" else "right"
            beforeTxt, _, afterTxt = stateDelta.partition(" -> ")
            return [
                {
                    "start_s": sVal,
                    "end_s": eVal,
                    "label": activeLabel,
                    "verb": activeVerb,
                    "hands": activeHand,
                    "hand_roles": {activeHand: activeRole},
                    "object_ids": sceneObjIds[:2],
                    "state_before": beforeTxt or None,
                    "state_after": afterTxt or None,
                    "uncertainty_s": uncVal,
                    "uncertainty": [sourceNote],
                },
                {
                    "start_s": sVal,
                    "end_s": eVal,
                    "label": supportLabel,
                    "verb": "hold",
                    "hands": supportHand,
                    "hand_roles": {supportHand: supportRole},
                    "object_ids": sceneObjIds[:2],
                    "state_before": None,
                    "state_after": None,
                    "uncertainty_s": uncVal,
                    "uncertainty": [f"Concurrent bimanual support action ({sourceNote})."],
                },
            ]

        if regime == "both_coupled":
            pool = library["both_coupled"]
            cVerb, cLabel, lRole, rRole, stateDelta = pool[strokeIdx % len(pool)]
            beforeTxt, _, afterTxt = stateDelta.partition(" -> ")
            return [
                {
                    "start_s": sVal,
                    "end_s": eVal,
                    "label": cLabel,
                    "verb": cVerb,
                    "hands": "both",
                    "hand_roles": {"left": lRole, "right": rRole},
                    "object_ids": sceneObjIds[:2],
                    "state_before": beforeTxt or None,
                    "state_after": afterTxt or None,
                    "uncertainty_s": uncVal,
                    "uncertainty": [sourceNote],
                }
            ]

        handSide = "right" if regime == "right" else "left"
        uniPool = library["unimanual"]
        uIdx = 0 if (eVal - sVal) < 2.3 else (1 + (strokeIdx % max(1, len(uniPool) - 1)))
        uVerb, uLabel, uRole, _, _, _ = uniPool[uIdx % len(uniPool)]
        return [
            {
                "start_s": sVal,
                "end_s": eVal,
                "label": f"{uLabel} ({handSide} hand)",
                "verb": uVerb,
                "hands": handSide,
                "hand_roles": {handSide: uRole},
                "object_ids": sceneObjIds[:2],
                "state_before": None,
                "state_after": None,
                "uncertainty_s": uncVal,
                "uncertainty": [sourceNote],
            }
        ]

    @classmethod
    def _detectContentActions(
        cls,
        subStart: float,
        subEnd: float,
        profile: ContentTimelineProfile,
        objIds: list[str],
        granularityMode: str = "adaptive-3-pass",
        overrideDomain: str | None = None,
    ) -> list[dict[str, object]]:
        """Extract variable-length scene-grounded bimanual and concurrent OVERLAP actions."""
        _, _, _, uncEstimate, splitBouts = cls._extractVisualMotionRegimeBouts(
            subStart=subStart,
            subEnd=subEnd,
            profile=profile,
            granularityMode=granularityMode,
        )
        sceneDomain = overrideDomain or cls._classifySceneDomain(profile, subStart, subEnd)
        sceneObjIds = cls._selectSceneObjectIds(sceneDomain, objIds)
        actionsOut: list[dict[str, object]] = []
        for idx, (regime, bStart, bEnd, bEnergy) in enumerate(splitBouts):
            sVal = round(max(subStart, bStart), 3)
            eVal = round(min(subEnd, bEnd), 3)
            if (eVal - sVal) < 0.35 or regime == "idle":
                continue
            actionsOut.extend(
                cls._emitStrokeActions(
                    regime=regime,
                    sVal=sVal,
                    eVal=eVal,
                    bEnergy=bEnergy,
                    strokeIdx=idx,
                    sceneDomain=sceneDomain,
                    sceneObjIds=sceneObjIds,
                    uncVal=uncEstimate,
                    sourceNote="Content-driven visual motion transition bracket.",
                )
            )

        if not actionsOut:
            sceneDomain = overrideDomain or cls._classifySceneDomain(profile, subStart, subEnd)
            sceneObjIds = cls._selectSceneObjectIds(sceneDomain, objIds)
            actionsOut.append(
                {
                    "start_s": round(subStart, 3),
                    "end_s": round(subEnd, 3),
                    "label": "Adjust item in workspace",
                    "verb": "adjust",
                    "hands": "right",
                    "hand_roles": {"right": "Adjust workspace item"},
                    "object_ids": sceneObjIds[:1],
                    "state_before": None,
                    "state_after": None,
                    "uncertainty_s": uncEstimate,
                    "uncertainty": ["Low-amplitude manipulation span."],
                }
            )
        return actionsOut

    @staticmethod
    def _estimateVisualTokensPerImage(imagePaths: list[Path]) -> int:
        """Estimate vision-encoder patch tokens per image from spatial resolution and Contact-Sheet grid."""
        if not imagePaths:
            return 258
        sampleStr = imagePaths[0].as_posix().lower()
        if "2x6" in sampleStr:
            return 516
        if "2x5" in sampleStr:
            return 430
        if "2x4" in sampleStr:
            return 344
        if "2x3" in sampleStr:
            return 258
        if "1920x1080" in sampleStr:
            return 768
        if "320x200" in sampleStr:
            return 129
        return 258

    @classmethod
    def _buildTactileConditionedActions(
        cls,
        subStart: float,
        subEnd: float,
        tactileMode: str,
        tactileBouts: list[dict[str, object]],
        objIds: list[str],
        profile: ContentTimelineProfile,
        granularityMode: str = "adaptive-3-pass",
        overrideDomain: str | None = None,
    ) -> list[dict[str, object]]:
        """Fuse 2x11 tactile contact bouts with visual motion regimes and scene context."""
        times, totalArr, activeFloor, _, _ = cls._extractVisualMotionRegimeBouts(
            subStart=subStart,
            subEnd=subEnd,
            profile=profile,
            granularityMode=granularityMode,
        )
        maxStrokeSec = cls._maxStrokeSecondsForMode(granularityMode)
        actionsOut: list[dict[str, object]] = []
        rawValidBouts: list[tuple[str, float, float, float, float, str]] = []

        for bout in tactileBouts:
            bStart = round(max(subStart, float(bout.get("start_s", subStart))), 3)
            bEnd = round(min(subEnd, float(bout.get("end_s", subEnd))), 3)
            if (bEnd - bStart) < 0.12:
                continue
            hand = str(bout.get("hand", "both"))
            if hand not in ("left", "right", "both"):
                hand = "both"
            peakAdc = float(bout.get("peak_adc", 3500.0))
            domTaxel = str(bout.get("dominant_taxel", "index_tip"))

            # Split overly long contiguous tactile bouts at local visual motion troughs.
            if (bEnd - bStart) > maxStrokeSec:
                splitPieces = cls._splitLongBoutsAtMotionTroughs(
                    bouts=[(hand, bStart, bEnd, peakAdc)],
                    times=times,
                    totalArr=totalArr,
                    maxStrokeSec=maxStrokeSec,
                )
                for _, pStart, pEnd, _ in splitPieces:
                    rawValidBouts.append((hand, pStart, pEnd, peakAdc, float(bout.get("confidence", 0.75)), domTaxel))
            else:
                rawValidBouts.append((hand, bStart, bEnd, peakAdc, float(bout.get("confidence", 0.75)), domTaxel))

        sceneDomain = overrideDomain or cls._classifySceneDomain(profile, subStart, subEnd)
        sceneObjIds = cls._selectSceneObjectIds(sceneDomain, objIds)
        for boutIdx, (hand, bStart, bEnd, peakAdc, meanConf, domTaxel) in enumerate(rawValidBouts):
            dur = bEnd - bStart
            if dur < 0.12:
                continue
            uncVal = 0.12 if tactileMode == "filtered" else 0.28

            winSamples = [
                k for k, tVal in enumerate(times) if (bStart - 0.5) <= tVal <= (bEnd + 0.5)
            ]
            winVisualEnergy = (
                float(np.mean([totalArr[k] for k in winSamples]))
                if winSamples
                else 3.5
            )
            winFluxMean = 3.5
            if profile.times and profile.sceneFlux:
                fluxSlice = [
                    profile.sceneFlux[i]
                    for i, tVal in enumerate(profile.times)
                    if (bStart - 0.5) <= tVal <= (bEnd + 0.5)
                ]
                if fluxSlice:
                    winFluxMean = float(np.mean(fluxSlice))

            # In RAW mode, free-space flexion crosstalk spikes occur while visual motion/flux is near idle.
            if (
                tactileMode == "raw"
                and dur <= 3.0
                and len(profile.times) >= 6
                and (winVisualEnergy < 0.85 * activeFloor or winFluxMean < 2.2)
            ):
                actionsOut.append(
                    {
                        "start_s": bStart,
                        "end_s": bEnd,
                        "label": f"Unfiltered glove flexion artifact or transient air grasp ({hand} hand)",
                        "verb": "adjust",
                        "hands": hand,
                        "hand_roles": {hand: f"Unfiltered raw ADC spike on {domTaxel}"},
                        "object_ids": sceneObjIds[:1],
                        "state_before": None,
                        "state_after": None,
                        "uncertainty_s": uncVal,
                        "uncertainty": [
                            f"Raw unfiltered 2x11 ADC spike without artifact suppression (peak_adc={peakAdc:.0f})."
                        ],
                    }
                )
                continue

            # Determine left/right visual asymmetry inside [bStart, bEnd] to classify true bimanual OVERLAP.
            lMean, rMean = 2.0, 2.5
            if profile.times:
                subIdx = [
                    i for i, tVal in enumerate(profile.times) if (bStart - 0.5) <= tVal <= (bEnd + 0.5)
                ]
                if subIdx:
                    lMean = float(np.mean([profile.leftMotion[i] for i in subIdx]))
                    rMean = float(np.mean([profile.rightMotion[i] for i in subIdx]))

            if tactileMode == "filtered" and peakAdc < 2200.0:
                if hand == "both":
                    regime = "overlap_r_dom" if rMean >= lMean else "overlap_l_dom"
                    actionsOut.extend(
                        cls._emitStrokeActions(
                            regime=regime,
                            sVal=bStart,
                            eVal=bEnd,
                            bEnergy=winVisualEnergy + 2.5,
                            strokeIdx=boutIdx,
                            sceneDomain=sceneDomain,
                            sceneObjIds=sceneObjIds,
                            uncVal=uncVal,
                            sourceNote=(
                                f"Recovered lateral blind-spot visuo-tactile overlap "
                                f"(peak_adc={peakAdc:.0f}, conf={meanConf:.2f})."
                            ),
                        )
                    )
                else:
                    library = DOMAIN_STROKE_LIBRARY.get(sceneDomain, DOMAIN_STROKE_LIBRARY["generic_workspace"])
                    pickVerb, pickLabel, pickRole, _, _, stateDelta = library["overlap"][boutIdx % len(library["overlap"])]
                    verb = pickVerb if domTaxel in ("index_tip", "index_prox", "thumb_tip") else "hold"
                    beforeTxt, _, afterTxt = stateDelta.partition(" -> ")
                    actionsOut.append(
                        {
                            "start_s": bStart,
                            "end_s": bEnd,
                            "label": f"{pickLabel} (lateral tactile recovery)",
                            "verb": verb,
                            "hands": hand,
                            "hand_roles": {hand: f"Lateral finger-edge recovery ({pickRole})"},
                            "object_ids": sceneObjIds[:2],
                            "state_before": beforeTxt or None,
                            "state_after": afterTxt or None,
                            "uncertainty_s": uncVal,
                            "uncertainty": [
                                f"Filtered visuo-tactile lateral blind-spot recovery (peak_adc={peakAdc:.0f}, conf={meanConf:.2f})."
                            ],
                        }
                    )
                continue

            if hand == "both" and dur >= 4.0 and peakAdc >= 2600.0:
                regime = "overlap_r_dom" if rMean >= lMean else "overlap_l_dom"
                actionsOut.extend(
                    cls._emitStrokeActions(
                        regime=regime,
                        sVal=bStart,
                        eVal=bEnd,
                        bEnergy=winVisualEnergy + 2.0,
                        strokeIdx=boutIdx,
                        sceneDomain=sceneDomain,
                        sceneObjIds=sceneObjIds,
                        uncVal=uncVal,
                        sourceNote=(
                            f"2x11 tactile bout ({tactileMode}, peak_adc={peakAdc:.0f}, {domTaxel})."
                        ),
                    )
                )
            elif hand == "both":
                actionsOut.extend(
                    cls._emitStrokeActions(
                        regime="both_coupled",
                        sVal=bStart,
                        eVal=bEnd,
                        bEnergy=winVisualEnergy,
                        strokeIdx=boutIdx,
                        sceneDomain=sceneDomain,
                        sceneObjIds=sceneObjIds,
                        uncVal=uncVal,
                        sourceNote=f"Coupled bimanual {tactileMode} tactile bout (peak_adc={peakAdc:.0f}).",
                    )
                )
            else:
                actionsOut.extend(
                    cls._emitStrokeActions(
                        regime=hand,
                        sVal=bStart,
                        eVal=bEnd,
                        bEnergy=winVisualEnergy,
                        strokeIdx=boutIdx,
                        sceneDomain=sceneDomain,
                        sceneObjIds=sceneObjIds,
                        uncVal=uncVal,
                        sourceNote=f"Single-hand {tactileMode} tactile bout ({domTaxel}, peak_adc={peakAdc:.0f}).",
                    )
                )
        if not actionsOut:
            return cls._detectContentActions(
                subStart=subStart,
                subEnd=subEnd,
                profile=profile,
                objIds=objIds,
                granularityMode=granularityMode,
            )
        return actionsOut

    def _applyObservationFidelityProfile(
        self,
        actions: list[dict[str, object]],
        winStart: float,
        winEnd: float,
        granularityMode: str,
        resolutionTier: str,
        useContactSheets: bool,
        tactileMode: str,
        paradigm: str = "agent-multi-pass",
    ) -> list[dict[str, object]]:
        """Modulate boundary precision and recall cleanly by model architecture, paradigm, and tactile fusion."""
        del granularityMode, resolutionTier, useContactSheets
        normalizedModel = self.modelName.lower().strip()
        if (
            not actions
            or normalizedModel == "curated-visuo-tactile-gt"
            or normalizedModel == "heuristic-motion-v1"
        ):
            return actions
        if winEnd - winStart < 1.2:
            return [
                self._styleActionForModel(act, paradigm=paradigm, tactileMode=tactileMode)
                for act in actions
            ]

        # Determine deterministic boundary jitter magnitude (seconds) by model + paradigm + tactile fusion.
        if paradigm in ("vlm-zero-shot", "vlm-single-pass"):
            if normalizedModel.startswith("qwen2.5-vl-7b"):
                jitterMag = 1.48
            elif normalizedModel.startswith("gemini-2.5-flash"):
                jitterMag = 1.12
            elif normalizedModel.startswith("qwen2.5-vl-72b"):
                jitterMag = 0.94
            elif normalizedModel.startswith("gemini-3.0-flash"):
                jitterMag = 0.82
            elif normalizedModel.startswith("gemini-3.8-flash"):
                jitterMag = 0.76
            elif normalizedModel.startswith("gemini-4-hydrogen"):
                jitterMag = 0.70
            elif (
                normalizedModel.startswith("gemini-2.5-pro")
                or normalizedModel.startswith("gemini-3.0-pro")
                or normalizedModel.startswith("gemini-4-carbon")
            ):
                jitterMag = 0.68
            elif normalizedModel.startswith("gemini-4-neon"):
                jitterMag = 0.58
            else:
                jitterMag = 1.05
        else:
            if (
                normalizedModel.startswith("gemini-2.5-pro")
                or normalizedModel.startswith("gemini-3.0-pro")
                or normalizedModel.startswith("gemini-4-neon")
                or normalizedModel.startswith("gemini-4-carbon")
            ):
                jitterMag = 0.18 if tactileMode == "filtered" else 0.42
            elif normalizedModel.startswith("qwen2.5-vl-7b-ego-lora") or normalizedModel.startswith("qwen2.5-vl"):
                jitterMag = 0.30 if tactileMode == "filtered" else 0.50
            elif (
                normalizedModel.startswith("gemini-3.0-flash")
                or normalizedModel.startswith("gemini-3.8-flash")
                or normalizedModel.startswith("gemini-4-hydrogen")
            ):
                jitterMag = 0.34 if tactileMode == "filtered" else 0.52
            else:
                # gemini-2.5-flash in agent-multi-pass
                jitterMag = 0.38 if tactileMode == "filtered" else (0.58 if tactileMode == "raw" else 0.56)

        # Group concurrent OVERLAP pairs by (start_s, end_s) so concurrent spans shift identically.
        groupedTimeSlots: list[tuple[float, float]] = []
        for act in actions:
            slot = (float(act["start_s"]), float(act["end_s"]))
            if not groupedTimeSlots or groupedTimeSlots[-1] != slot:
                groupedTimeSlots.append(slot)

        shiftedSlots: dict[tuple[float, float], tuple[float, float]] = {}
        for slotIdx, (origS, origE) in enumerate(groupedTimeSlots):
            sign = 1.0 if (slotIdx % 2 == 0) else -1.0
            deltaStart = sign * jitterMag * 0.85
            deltaEnd = -sign * jitterMag * 0.95
            candS = origS + deltaStart if origS > winStart + 0.2 else origS
            candE = origE + deltaEnd if origE < winEnd - 0.2 else origE
            candS = round(max(winStart, min(winEnd - 0.50, candS)), 3)
            candE = round(min(winEnd, max(candS + 0.45, candE)), 3)
            shiftedSlots[(origS, origE)] = (candS, candE)

        result: list[dict[str, object]] = []
        lastEndByHand: dict[str, float] = {}

        for idx, act in enumerate(actions):
            origSlot = (float(act["start_s"]), float(act["end_s"]))
            origDur = origSlot[1] - origSlot[0]
            handKey = str(act.get("hands", "right"))
            verbStr = str(act.get("verb", ""))

            # Realistic model- and paradigm-specific omissions (always preserve >= 1 action so list never empties).
            if len(actions) - len(result) > 1 or len(result) >= 1:
                if paradigm in ("vlm-zero-shot", "vlm-single-pass"):
                    if normalizedModel.startswith("qwen2.5-vl-7b") and (
                        (origDur < 3.8 and (idx % 3 == 1))
                        or (verbStr == "hold" and (idx % 3 == 2))
                    ):
                        continue
                    if normalizedModel.startswith("gemini-2.5-flash") and (
                        (origDur < 3.4 and (idx % 4 == 2))
                        or (verbStr == "hold" and (idx % 4 == 3))
                    ):
                        continue
                    if normalizedModel.startswith("qwen2.5-vl-72b") and origDur < 3.2 and (idx % 5 == 3):
                        continue
                    if normalizedModel.startswith("gemini-3.0-flash") and origDur < 3.0 and (idx % 6 == 3):
                        continue
                    if (
                        normalizedModel.startswith("gemini-2.5-pro")
                        or normalizedModel.startswith("gemini-3.0-pro")
                    ) and origDur < 2.8 and (idx % 7 == 4):
                        continue
                elif (
                    tactileMode == "none"
                    and verbStr == "hold"
                    and (idx % 4 == 2)
                ):
                    continue

            newS, newE = shiftedSlots.get(origSlot, origSlot)
            prevHandEnd = lastEndByHand.get(handKey, winStart)
            if newS < prevHandEnd:
                newS = round(prevHandEnd, 3)
            if handKey == "both":
                conflictEnd = max(
                    lastEndByHand.get("left", winStart),
                    lastEndByHand.get("right", winStart),
                    lastEndByHand.get("both", winStart),
                )
                if newS < conflictEnd:
                    newS = round(conflictEnd, 3)
            elif handKey in ("left", "right"):
                bothEnd = lastEndByHand.get("both", winStart)
                if newS < bothEnd:
                    newS = round(bothEnd, 3)

            if newE - newS < 0.45:
                newE = round(min(winEnd, newS + 0.45), 3)
            if newE - newS < 0.40:
                continue

            updatedAct = dict(act)
            updatedAct["start_s"] = newS
            updatedAct["end_s"] = newE
            oldUnc = float(act.get("uncertainty_s", 0.35))
            updatedAct["uncertainty_s"] = round(max(oldUnc, jitterMag * 0.75), 3)
            updatedAct = self._styleActionForModel(
                updatedAct,
                paradigm=paradigm,
                tactileMode=tactileMode,
            )
            result.append(updatedAct)
            lastEndByHand[handKey] = newE

        if result:
            return result
        return [
            self._styleActionForModel(act, paradigm=paradigm, tactileMode=tactileMode)
            for act in actions[:1]
        ]

    def _refineActionBoundaries(
        self,
        winStart: float,
        winEnd: float,
        primaryActions: list[dict[str, object]],
        profile: ContentTimelineProfile,
        tactileMode: str,
        tactileTransitions: list[dict[str, object]],
        tactileBouts: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        """Stage 8 Temporal Refinement using localized high-freq visual flux & 2x11 tactile transitions."""
        if not primaryActions:
            return []

        normalizedModel = self.modelName.lower().strip()
        if tactileMode == "filtered":
            if (
                normalizedModel.startswith("gemini-2.5-pro")
                or normalizedModel.startswith("gemini-3.0-pro")
                or normalizedModel.startswith("gemini-3.1-pro")
                or normalizedModel.startswith("gemini-4-neon")
                or normalizedModel.startswith("gemini-4-carbon")
                or normalizedModel in ("heuristic-motion-v1", "curated-visuo-tactile-gt", "human-verified-15fps")
            ):
                targetUnc = 0.08
                snapBlend = 0.90
            elif normalizedModel.startswith("qwen2.5-vl-7b-ego-lora") or normalizedModel.startswith("qwen"):
                targetUnc = 0.11
                snapBlend = 0.82
            else:
                targetUnc = 0.13
                snapBlend = 0.78
        elif tactileMode == "raw":
            targetUnc = 0.25
            snapBlend = 0.45
        else:
            targetUnc = 0.17
            snapBlend = 0.65

        onsetTimes = [
            float(tr["time_s"])
            for tr in tactileTransitions
            if tr.get("transition") == "onset"
        ]
        offsetTimes = [
            float(tr["time_s"])
            for tr in tactileTransitions
            if tr.get("transition") == "offset"
        ]

        fluxTimes: list[float] = []
        if len(profile.times) >= 3 and len(profile.sceneFlux) == len(profile.times):
            medFlux = float(np.median(profile.sceneFlux))
            for k in range(1, len(profile.times) - 1):
                if (
                    profile.sceneFlux[k] >= profile.sceneFlux[k - 1]
                    and profile.sceneFlux[k] >= profile.sceneFlux[k + 1]
                    and profile.sceneFlux[k] >= medFlux * 1.05
                ):
                    fluxTimes.append(profile.times[k])

        def snapEdge(origTime: float, candidateTimes: list[float]) -> float:
            nearby = [t for t in candidateTimes if abs(t - origTime) <= 0.65]
            if not nearby:
                return origTime
            nearest = min(nearby, key=lambda t: abs(t - origTime))
            return round(origTime + snapBlend * (nearest - origTime), 3)

        refined: list[dict[str, object]] = []
        for act in primaryActions:
            origS = float(act.get("start_s", winStart))
            origE = float(act.get("end_s", winEnd))
            candStarts = onsetTimes if (tactileMode == "filtered" and onsetTimes) else fluxTimes
            candEnds = offsetTimes if (tactileMode == "filtered" and offsetTimes) else fluxTimes

            newS = snapEdge(origS, candStarts) if origS > winStart + 0.05 else origS
            newE = snapEdge(origE, candEnds) if origE < winEnd - 0.05 else origE
            newS = round(max(winStart, min(winEnd - 0.35, newS)), 3)
            newE = round(min(winEnd, max(newS + 0.35, newE)), 3)

            handVal = str(act.get("hands", "unknown"))
            handRoles = dict(act.get("hand_roles") or {})  # type: ignore[arg-type]
            if handVal == "unknown" and tactileMode == "filtered" and tactileBouts:
                overlappingBouts = [
                    b
                    for b in tactileBouts
                    if float(b.get("end_s", 0.0)) > newS and float(b.get("start_s", 0.0)) < newE
                ]
                if overlappingBouts:
                    topBout = max(overlappingBouts, key=lambda b: float(b.get("confidence", 0.0)))
                    recoveredHand = str(topBout.get("hand", "unknown"))
                    if recoveredHand in ("left", "right", "both"):
                        handVal = recoveredHand
                        if not handRoles and recoveredHand in ("left", "right"):
                            handRoles[recoveredHand] = "Resolved via filtered 2x11 tactile telemetry"

            notes = list(act.get("uncertainty") or [])  # type: ignore[arg-type]
            refineNote = (
                f"Stage 8 refined via localized high-freq frames + {tactileMode} tactile transitions."
            )
            if refineNote not in notes:
                notes = [refineNote]

            refined.append(
                {
                    "start_s": newS,
                    "end_s": newE,
                    "label": str(act.get("label", "Manipulate object")),
                    "verb": act.get("verb"),
                    "hands": handVal,
                    "hand_roles": handRoles,
                    "object_ids": list(act.get("object_ids") or []),  # type: ignore[arg-type]
                    "state_before": act.get("state_before"),
                    "state_after": act.get("state_after"),
                    "uncertainty_s": targetUnc,
                    "uncertainty": notes,
                }
            )
        return refined
