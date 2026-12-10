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
    displayName: 'Gemini 4 Neon (Pro)',
    family: 'Gemini 4',
    tierLabel: 'Frontier Agent',
    inputUsdPer1M: 2.0,
    outputUsdPer1M: 12.0,
  },
  {
    modelKey: 'gemini-4-carbon',
    displayName: 'Gemini 4 Carbon (Mid)',
    family: 'Gemini 4',
    tierLabel: 'Balanced Agent',
    inputUsdPer1M: 1.25,
    outputUsdPer1M: 6.0,
  },
  {
    modelKey: 'gemini-4-hydrogen',
    displayName: 'Gemini 4 Hydrogen (Light)',
    family: 'Gemini 4',
    tierLabel: 'Efficient Agent',
    inputUsdPer1M: 0.35,
    outputUsdPer1M: 1.4,
  },
  {
    modelKey: 'gemini-3.8-flash',
    displayName: 'Gemini 3.8 Flash (Fast)',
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
    displayName: 'Qwen 2.5 7B LoRA',
    family: 'Qwen 2.5',
    tierLabel: 'Local SFT',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'qwen2.5-vl-72b',
    displayName: 'Qwen 2.5 72B',
    family: 'Qwen 2.5',
    tierLabel: 'Open-Weights VLM',
    inputUsdPer1M: 0.4,
    outputUsdPer1M: 1.2,
  },
  {
    modelKey: 'qwen2.5-vl-7b',
    displayName: 'Qwen 2.5 7B Base',
    family: 'Qwen 2.5',
    tierLabel: 'Local VLM',
    inputUsdPer1M: 0.0,
    outputUsdPer1M: 0.0,
  },
  {
    modelKey: 'human-verified-15fps',
    displayName: 'Human GT',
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
 * Map internal model_name slug to concise human-readable short label.
 */
export function formatModelShortName(modelName: string): string {
  const info = resolveModelInfo(modelName);
  if (info) {
    return info.displayName;
  }
  const normalized = (modelName || '').trim();
  if (/^qwen.*lora/i.test(normalized)) {
    return 'Qwen 2.5 7B LoRA';
  }
  if (/^qwen/i.test(normalized)) {
    return 'Qwen 2.5 7B Base';
  }
  return normalized || 'Unknown Model';
}

const RUN_DISPLAY_NAME_MAP: Record<string, string> = {
  'ground-truth-visual': 'Ground Truth (Human)',
  'ours-3pass-2x6-10fps-carbon': 'Ours · Vision (3-Pass)',
  'ours-3pass-2x6-10fps-carbon-vocab': 'Ours · Vision + Vocab',
  'ours-3pass-2x6-10fps-carbon-tac-filtered': 'Ours · Tactile (Raw)',
  'ours-3pass-2x6-10fps-carbon-tac-calibrated': 'Ours · Tactile (Calibrated)',
  'ours-3pass-2x6-10fps-carbon-tac-calibrated-vocab': 'Ours · Full (Tactile + Vocab)',
  'ours-3pass-step3-hitl-20pct': 'Ours · HITL (20% Review)',
  'ours-3pass-step3-hitl-30pct': 'Ours · HITL (30% Review)',
  'gemini-4-neon-agent': 'Gemini 4 Neon (Pro)',
  'gemini-4-carbon-agent': 'Gemini 4 Carbon (Mid)',
  'gemini-4-hydrogen-agent': 'Gemini 4 Hydrogen (Light)',
  'gemini-3.8-flash-agent': 'Gemini 3.8 Flash (Fast)',
  'baseline-egohome-raw-1pass': 'Baseline · Raw Frames (1-Pass)',
  'baseline-zeroshot-1pass-carbon': 'Baseline · Grid Only (1-Pass)',
  'qwen2.5-vl-7b-zeroshot-3pass': 'Qwen 2.5 7B · Base (Zero-Shot)',
  'qwen2.5-vl-7b-ego-lora-3pass': 'Qwen 2.5 7B · Fine-Tuned (LoRA)',
};

/**
 * Map internal run_name slug to a clean human-readable display label while preserving raw IDs on hover/export.
 */
export function formatRunDisplayName(runName: string, modelName = ''): string {
  const key = (runName || '').trim();
  const mapped = RUN_DISPLAY_NAME_MAP[key];
  if (mapped) {
    return mapped;
  }

  const eqfpsMatch = key.match(/^eqfps-(1x1|2x6)-(\d+(?:\.\d+)?fps)-3pass-(.+)$/i);
  if (eqfpsMatch) {
    const modeTag = eqfpsMatch[1].toLowerCase() === '1x1' ? 'Raw 1×1' : 'Grid 2×6';
    const fpsTag = eqfpsMatch[2].toLowerCase();
    const modelTag = formatModelShortName(modelName || eqfpsMatch[3]);
    return `${modelTag} · ${modeTag} (${fpsTag})`;
  }

  return key;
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
    const rawCombined = `${telemetry.contact_sheet_grid ?? ''} ${telemetry.granularity_mode ?? ''} ${runName}`.toLowerCase();
    const frameFpsMatch = rawCombined.match(/(?:^|[^0-9])(\d+(?:\.\d+)?)\s*fps\b/i);
    const fpsTag = frameFpsMatch ? `${Number(frameFpsMatch[1])}fps` : null;
    const isOneByOne = /\b1\s*[x×]\s*1\b/i.test(rawCombined);
    return {
      usedContactSheet: false,
      gridTag: isOneByOne ? '1x1' : null,
      fpsTag,
      compactBadge: fpsTag
        ? `${isOneByOne ? 'Raw 1×1' : 'Frames'} · ${fpsTag}`
        : 'Frames',
      detailLabel: fpsTag
        ? `${isOneByOne ? 'Raw 1×1 Frames' : 'Single Frames'} (${fpsTag})`
        : 'Single Frames',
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
