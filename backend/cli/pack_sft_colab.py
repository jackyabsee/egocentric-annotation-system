"""Package local Qwen-VL SFT JSONL splits and referenced contact sheets into a portable Colab zip."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import zipfile

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_DIR = BACKEND_ROOT.parent / "data" / "sft_qwen2_5_vl"
DEFAULT_OUTPUT_ZIP = BACKEND_ROOT.parent / "data" / "exports" / "dsc4116_sft_colab_bundle.zip"

TRAIN_FILENAME = "qwen2_5_vl_ego_sft_train.jsonl"
VAL_FILENAME = "qwen2_5_vl_ego_sft_val.jsonl"
MANIFEST_FILENAME = "sft_dataset_manifest.json"

logger = logging.getLogger("cli.pack_sft_colab")


def buildDatasetInfo() -> dict[str, object]:
    """Build LLaMA-Factory ShareGPT dataset_info.json for multimodal messages + images."""
    commonColumns = {"messages": "messages", "images": "images"}
    commonTags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    }
    return {
        "dsc4116_ego_train": {
            "file_name": "train.jsonl",
            "formatting": "sharegpt",
            "columns": commonColumns,
            "tags": commonTags,
        },
        "dsc4116_ego_val": {
            "file_name": "val.jsonl",
            "formatting": "sharegpt",
            "columns": commonColumns,
            "tags": commonTags,
        },
    }


def toArchiveImagePath(rawImagePath: str, clipId: str) -> str:
    """Map an absolute or relative local image path to a portable zip-relative images/... path."""
    normalized = rawImagePath.replace("\\", "/")
    marker = "/data/assets/"
    lowerNorm = normalized.lower()
    idx = lowerNorm.find(marker)
    if idx != -1:
        subPath = normalized[idx + len(marker) :].lstrip("/")
        return f"images/{subPath}"
    if normalized.startswith("data/assets/"):
        subPath = normalized[len("data/assets/") :].lstrip("/")
        return f"images/{subPath}"
    filename = Path(normalized).name
    safeClip = clipId.strip() or "unknown_clip"
    return f"images/{safeClip}/{filename}"


def rewriteJsonlSplit(
    jsonlPath: Path,
    imageMap: dict[str, Path],
    missingPaths: list[str],
) -> list[dict[str, object]]:
    """Load a JSONL split, validate all image paths, and rewrite image references to zip paths."""
    rows: list[dict[str, object]] = []
    with jsonlPath.open("r", encoding="utf-8") as handle:
        for lineNum, rawLine in enumerate(handle, start=1):
            stripped = rawLine.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            clipId = str(row.get("clip_id", "unknown_clip"))
            rawImages = row.get("images") or []
            rewrittenImages: list[str] = []
            for rawPath in rawImages:
                rawStr = str(rawPath)
                srcPath = Path(rawStr)
                if not srcPath.is_file():
                    missingPaths.append(f"{jsonlPath.name}:{lineNum} -> {rawStr}")
                    continue
                arcPath = toArchiveImagePath(rawStr, clipId)
                if arcPath in imageMap and imageMap[arcPath].resolve() != srcPath.resolve():
                    raise ValueError(
                        f"Archive path collision for {arcPath}: {imageMap[arcPath]} vs {srcPath}"
                    )
                imageMap[arcPath] = srcPath
                rewrittenImages.append(arcPath)
            row["images"] = rewrittenImages
            rows.append(row)
    return rows


def buildArgumentParser() -> argparse.ArgumentParser:
    """Define CLI options for SFT Colab bundle validation and packaging."""
    parser = argparse.ArgumentParser(
        description="Validate and bundle DSC4116 Qwen-VL SFT splits and images for Google Colab."
    )
    parser.add_argument(
        "--sft-dir",
        type=Path,
        default=DEFAULT_SFT_DIR,
        help="Directory containing qwen2_5_vl_ego_sft_{train,val}.jsonl and sft_dataset_manifest.json.",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Output zip path for the portable Colab bundle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate JSONL rows and verify all referenced images exist without writing the zip.",
    )
    return parser


def runCli(argv: list[str] | None = None) -> int:
    """Validate SFT splits and optionally package them into a ZIP_STORED archive."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = buildArgumentParser().parse_args(argv)
    sftDir = args.sft_dir.resolve()
    trainPath = sftDir / TRAIN_FILENAME
    valPath = sftDir / VAL_FILENAME
    manifestPath = sftDir / MANIFEST_FILENAME

    for requiredPath in (trainPath, valPath, manifestPath):
        if not requiredPath.is_file():
            logger.error("Missing required SFT file: %s", requiredPath)
            return 1

    imageMap: dict[str, Path] = {}
    missingPaths: list[str] = []

    trainRows = rewriteJsonlSplit(trainPath, imageMap, missingPaths)
    valRows = rewriteJsonlSplit(valPath, imageMap, missingPaths)

    totalBytes = sum(src.stat().st_size for src in imageMap.values())
    totalMb = totalBytes / (1024 * 1024)

    print(
        f"SFT Bundle Summary | train={len(trainRows)} | val={len(valRows)} | "
        f"unique_images={len(imageMap)} | total_mb={totalMb:.2f} MB | missing={len(missingPaths)}"
    )

    if missingPaths:
        for miss in missingPaths[:20]:
            logger.error("Missing image: %s", miss)
        if len(missingPaths) > 20:
            logger.error("... and %d more missing images", len(missingPaths) - 20)
        return 1

    if args.dry_run:
        print("Dry-run passed: all referenced images exist and paths are valid.")
        return 0

    outputZip = args.output_zip.resolve()
    outputZip.parent.mkdir(parents=True, exist_ok=True)

    trainText = "\n".join(json.dumps(r, ensure_ascii=False) for r in trainRows) + (
        "\n" if trainRows else ""
    )
    valText = "\n".join(json.dumps(r, ensure_ascii=False) for r in valRows) + (
        "\n" if valRows else ""
    )
    datasetInfoText = json.dumps(buildDatasetInfo(), indent=2, ensure_ascii=False) + "\n"
    manifestText = manifestPath.read_text(encoding="utf-8")

    with zipfile.ZipFile(outputZip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("train.jsonl", trainText.encode("utf-8"))
        zf.writestr("val.jsonl", valText.encode("utf-8"))
        zf.writestr("dataset_info.json", datasetInfoText.encode("utf-8"))
        zf.writestr(MANIFEST_FILENAME, manifestText.encode("utf-8"))
        for arcPath, srcPath in sorted(imageMap.items()):
            zf.write(srcPath, arcname=arcPath)

    zipMb = outputZip.stat().st_size / (1024 * 1024)
    print(f"Wrote Colab SFT bundle to {outputZip} ({zipMb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(runCli())
