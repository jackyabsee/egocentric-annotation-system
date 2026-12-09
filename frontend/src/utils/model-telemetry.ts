import type { RunCostTelemetry } from '../types/annotation-schema';

export interface ModelCatalogInfo {
  modelKey: string;
  displayName: string;
  family: string;
  tierLabel: string;
  inputUsdPer1M: number;
  outputUsdPer1M: number;
}

/**
 * Canonical model metadata and USD token pricing ($ per 1M input/output tokens)
 * aligned with backend/app/service/providers.py.
 */
export const MODEL_CATALOG: readonly ModelCatalogInfo[] = [
  {
    modelKey: 'gemini-4-neon',
    displayName: 'Gemini 4 Neon',
    family: 'Gemini 4',
    tierLabel: 'Frontier Agent',
    inputUsdPer1M: 2.0,
    outputUsdPer1M: 12.0,
  },
  {
    modelKey: 'gemini-4-carbon',
    displayName: 'Gemini 4 Carbon',
    family: 'Gemini 4',
    tierLabel: 'Balanced Agent',
    inputUsdPer1M: 1.25,
    outputUsdPer1M: 6.0,
  },
  {
    modelKey: 'gemini-4-hydrogen',
    displayName: 'Gemini 4 Hydrogen',
    family: 'Gemini 4',
    tierLabel: 'Efficient Agent',
    inputUsdPer1M: 0.35,
    outputUsdPer1M: 1.4,
  },
  {
    modelKey: 'gemini-3.8-flash',
    displayName: 'Gemini 3.8 Flash',
    family: 'Gemini 3.8',
    tierLabel: 'Fast VLM',
    inputUsdPer1M: 0.25,
    outputUsdPer1M: 1.0,
  },
  {
    modelKey: 'gemini-3.5-flash',
    displayName: 'Gemini 3.5 Flash',
    family: 'Gemini 3.5',
    tierLabel: 'Fast VLM',
    inputUsdPer1M: 0.2,
    outputUsdPer1M: 0.8,
  },
  {
    modelKey: 'gemini-3.1-pro',
    displayName: 'Gemini 3.1 Pro',
    family: 'Gemini 3.1',
    tierLabel: 'Pro Agent',
    inputUsdPer1M: 1.5,
    outputUsdPer1M: 12.0,
  },
  {
    modelKey: 'gemini-3.0-pro',
    displayName: 'Gemini 3.0 Pro',
    family: 'Gemini 3.0',
    tierLabel: 'Pro VLM',
    inputUsdPer1M: 1.5,
    outputUsdPer1M: 12.0,
  },
  {
    modelKey: 'gemini-3.0-flash',
    displayName: 'Gemini 3.0 Flash',
    family: 'Gemini 3.0',
    tierLabel: 'Fast VLM',
    inputUsdPer1M: 0.2,
    outputUsdPer1M: 0.8,
  },
  {
    modelKey: 'gemini-2.5-pro',
    displayName: 'Gemini 2.5 Pro',
    family: 'Gemini 2.5',
    tierLabel: 'Pro VLM',
    inputUsdPer1M: 1.25,
    outputUsdPer1M: 10.0,
  },
  {
    modelKey: 'gemini-2.5-flash',
    displayName: 'Gemini 2.5 Flash',
    family: 'Gemini 2.5',
    tierLabel: 'Fast VLM',
    inputUsdPer1M: 0.15,
    outputUsdPer1M: 0.6,
  },
  {
    modelKey: 'qwen2.5-vl-7b-ego-lora',
    displayName: 'Qwen2.5-VL-7B LoRA SFT',
    family: 'Qwen2.5-VL',
    tierLabel: 'Local SFT',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'qwen2.5-vl-72b',
    displayName: 'Qwen2.5-VL-72B',
    family: 'Qwen2.5-VL',
    tierLabel: 'Open-Weights VLM',
    inputUsdPer1M: 0.4,
    outputUsdPer1M: 1.2,
  },
  {
    modelKey: 'qwen2.5-vl-7b',
    displayName: 'Qwen2.5-VL-7B',
    family: 'Qwen2.5-VL',
    tierLabel: 'Local VLM',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'human-verified-15fps',
    displayName: 'Human-Verified 15fps GT',
    family: 'Human',
    tierLabel: 'Ground Truth',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'human-expert',
    displayName: 'Human Expert GT',
    family: 'Human',
    tierLabel: 'Ground Truth',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'curated-visuo-tactile-gt',
    displayName: 'Curated Visuo-Tactile GT',
    family: 'Human',
    tierLabel: 'Ground Truth',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
];

export interface ParadigmBadgeSpec {
  code: string;
  shortLabel: string;
  cardTitle: string;
  toneClass: string;
}

const PARADIGM_MAP: Record<string, ParadigmBadgeSpec> = {
  'vlm-single-pass': {
    code: 'vlm-single-pass',
    shortLabel: 'Single-Pass VLM',
    cardTitle: 'Single-Pass VLM Agent (Contact Sheet)',
    toneClass: 'paradigm-single-pass',
  },
  'vlm-zero-shot': {
    code: 'vlm-zero-shot',
    shortLabel: 'Zero-Shot VLM',
    cardTitle: 'Zero-Shot VLM (Contact Sheet)',
    toneClass: 'paradigm-zero-shot',
  },
  'agent-multi-pass': {
    code: 'agent-multi-pass',
    shortLabel: 'Multi-Pass Agent',
    cardTitle: '9-Stage Visuo-Tactile VLM Agent',
    toneClass: 'paradigm-agent',
  },
  'qwen-vl-sft': {
    code: 'qwen-vl-sft',
    shortLabel: 'Qwen-VL LoRA SFT',
    cardTitle: 'Domain-Trained Open-Source (LoRA SFT)',
    toneClass: 'paradigm-sft',
  },
  manual: {
    code: 'manual',
    shortLabel: 'Human GT',
    cardTitle: 'Human-Verified Ground Truth',
    toneClass: 'paradigm-manual',
  },
  'trs-import': {
    code: 'trs-import',
    shortLabel: 'TRS Baseline',
    cardTitle: 'TRS Reference Baseline',
    toneClass: 'paradigm-manual',
  },
};

/**
 * Resolve model catalog metadata and pricing rates by exact ID or prefix.
 */
export function resolveModelInfo(modelName: string): ModelCatalogInfo | null {
  const normalized = (modelName || '').trim().toLowerCase();
  if (!normalized) {
    return null;
  }
  const exact = MODEL_CATALOG.find((item) => item.modelKey === normalized);
  if (exact) {
    return exact;
  }
  return (
    MODEL_CATALOG.find((item) => normalized.startsWith(item.modelKey)) ?? null
  );
}

/**
 * Format paradigm identifier into structured UI badge metadata.
 */
export function getParadigmBadgeSpec(paradigm: string): ParadigmBadgeSpec {
  return (
    PARADIGM_MAP[paradigm] ?? {
      code: paradigm,
      shortLabel: paradigm,
      cardTitle: paradigm,
      toneClass: 'paradigm-agent',
    }
  );
}

export interface ContactSheetDisplaySpec {
  usedContactSheet: boolean;
  gridTag: string | null;
  fpsTag: string | null;
  compactBadge: string;
  detailLabel: string;
}

/**
 * Extract Contact-Sheet grid (e.g. 2x3, 2x4, 2x6, 5x3) and sampling FPS (e.g. 1fps, 2fps, 3fps, 10fps)
 * cleanly from run telemetry and run naming conventions without hardcoded 5x3 overrides.
 */
export function extractContactSheetSpec(
  telemetry: RunCostTelemetry,
  runName = ''
): ContactSheetDisplaySpec {
  if (!telemetry.used_contact_sheet) {
    const rawCombined = `${telemetry.granularity_mode ?? ''} ${runName}`.toLowerCase();
    const frameFpsMatch = rawCombined.match(/(?:^|[^0-9])(\d+(?:\.\d+)?)\s*fps\b/i);
    const fpsTag = frameFpsMatch ? `${Number(frameFpsMatch[1])}fps` : null;
    return {
      usedContactSheet: false,
      gridTag: null,
      fpsTag,
      compactBadge: fpsTag ? `Frames · ${fpsTag}` : 'Frames',
      detailLabel: fpsTag ? `Single Frames (${fpsTag})` : 'Single Frames',
    };
  }

  const rawGridField = (telemetry.contact_sheet_grid ?? '').trim();
  const searchCorpus = `${rawGridField} ${telemetry.granularity_mode ?? ''} ${runName}`;
  const baseFpsCorpus = searchCorpus.replace(
    /\b(?:10|15)\s*fps[-_\s]*(?:refine|refinement|hf|burst)\b/gi,
    ''
  );

  const gridMatch = searchCorpus.match(/\b(\d+)\s*[x×]\s*(\d+)\b/i);
  const gridTag = gridMatch
    ? `${gridMatch[1]}x${gridMatch[2]}`
    : rawGridField
      ? rawGridField
      : '5x3';

  const fpsMatch = baseFpsCorpus.match(/(?:^|[@_\-\s])(\d+(?:\.\d+)?)\s*fps\b/i);
  const fpsTag = fpsMatch ? `${Number(fpsMatch[1])}fps` : null;

  const compactBadge = fpsTag ? `${gridTag} · ${fpsTag}` : `${gridTag} CS`;
  const detailLabel = fpsTag ? `${gridTag} @ ${fpsTag}` : gridTag;

  return {
    usedContactSheet: true,
    gridTag,
    fpsTag,
    compactBadge,
    detailLabel,
  };
}

/**
 * Compute effective USD clip cost and hourly USD rate, falling back to token pricing
 * if an imported agent run populated token counts without pre-multiplied USD fields.
 */
export function resolveRunCostSummary(
  telemetry: RunCostTelemetry,
  clipDurationSeconds = 0
): {
  estimatedCostUsd: number;
  costPerHourUsd: number;
  rateNote: string | null;
} {
  const modelInfo = resolveModelInfo(telemetry.model_name);
  let estimatedCostUsd = telemetry.estimated_cost_usd ?? 0;

  if (
    estimatedCostUsd <= 0 &&
    modelInfo &&
    (modelInfo.inputUsdPer1M > 0 || modelInfo.outputUsdPer1M > 0) &&
    (telemetry.prompt_tokens > 0 || telemetry.completion_tokens > 0)
  ) {
    estimatedCostUsd =
      (telemetry.prompt_tokens / 1_000_000) * modelInfo.inputUsdPer1M +
      (telemetry.completion_tokens / 1_000_000) * modelInfo.outputUsdPer1M;
  }

  let costPerHourUsd =
    telemetry.cost_per_hour_usd && telemetry.cost_per_hour_usd > 0
      ? telemetry.cost_per_hour_usd
      : (telemetry.cost_per_minute_usd ?? 0) * 60;

  if (costPerHourUsd <= 0 && estimatedCostUsd > 0 && clipDurationSeconds > 0) {
    costPerHourUsd = (estimatedCostUsd / (clipDurationSeconds / 3600));
  }

  const rateNote = modelInfo
    ? modelInfo.inputUsdPer1M === 0 && modelInfo.outputUsdPer1M === 0
      ? '$0 local / human'
      : `$${modelInfo.inputUsdPer1M.toFixed(2)} / $${modelInfo.outputUsdPer1M.toFixed(2)} per 1M tok`
    : null;

  return {
    estimatedCostUsd,
    costPerHourUsd,
    rateNote,
  };
}
