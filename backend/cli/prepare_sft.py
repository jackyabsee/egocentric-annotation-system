"""Standalone CLI exporting scene-disjoint Qwen2.5-VL LoRA SFT datasets and YAML configs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.repository.database import SessionLocal
from app.repository.storage import ClipRepository, TactileRepository
from app.service.sft import QwenSftDatasetService

logger = logging.getLogger("cli.prepare_sft")


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI arguments for Qwen2.5-VL LoRA SFT dataset preparation."""
    parser = argparse.ArgumentParser(
        description=(
            "Export HITL-verified clips, Contact Sheets, and optional 2x11 tactile telemetry "
            "into scene-disjoint Qwen2.5-VL multimodal ChatML JSONL splits + LoRA YAML config."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data" / "sft_qwen2_5_vl",
        help="Target directory for train/val JSONL files, manifest JSON, and LoRA YAML.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.25,
        help="Fraction of distinct clips reserved for scene-disjoint validation (default 0.25).",
    )
    parser.add_argument(
        "--tactile-mode",
        choices=["none", "raw", "filtered"],
        default="filtered",
        help="Tactile conditioning mode embedded into Pass 3 action-burst prompts.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Hugging Face model ID written to the LoRA YAML config.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=BACKEND_ROOT.parent / "data",
        help="Root directory holding cached local frames and Contact Sheets.",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Build scene-disjoint Qwen2.5-VL LoRA SFT splits and log manifest summary."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)

    session = SessionLocal()
    try:
        sftService = QwenSftDatasetService(
            clipRepository=ClipRepository(session),
            tactileRepository=TactileRepository(session),
            artifactsRootDir=args.artifacts_dir,
        )
        manifest = sftService.exportSceneDisjointSftDataset(
            outputDir=args.output_dir,
            valClipRatio=args.val_ratio,
            tactileMode=args.tactile_mode,
            baseModelId=args.base_model,
        )
        logger.info(
            "SFT Dataset Ready | train=%d samples (%s) -> %s | val=%d samples (%s) -> %s | lora_yaml=%s",
            manifest.trainSampleCount,
            ",".join(manifest.trainClipIds),
            manifest.trainJsonlPath,
            manifest.valSampleCount,
            ",".join(manifest.valClipIds),
            manifest.valJsonlPath,
            manifest.loraConfigYamlPath,
        )
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(runCli())
