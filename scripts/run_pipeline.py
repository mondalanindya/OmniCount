"""Run the paper's OmniCount stages with explicit, reproducible paths.

The stages are intentionally separate because SAN and Marigold are external
submodules.  A full run is:

    python scripts/run_pipeline.py all \
      --images <images> --vocab-manifest <manifest.tsv> \
      --semantic-masks <out>/binary_masks --depth <out>/depth \
      --instance-masks <out>/sam_masks --counts <out>/predictions.json

The manifest is TSV with ``image_filename<TAB>label[,label...]``.  Only labels
listed for an image are queried, matching the paper's formulation.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.paper_config import (
    MARIGOLD_CHECKPOINT,
    MARIGOLD_DENOISING_STEPS,
    MARIGOLD_ENSEMBLE_SIZE,
    REFERENCE_POINT_K,
    REFERENCE_POINT_MIN_DISTANCE,
    REFERENCE_POINT_SIGMA,
)
from visualization.count_masks import count_masks

def _manifest(path: Path) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 2:
                raise ValueError(f"{path}: expected image<TAB>label[,label...]")
            labels = [label.strip() for label in row[1].split(",") if label.strip()]
            if not labels:
                raise ValueError(f"{path}: no labels for {row[0]}")
            rows.append((row[0], labels))
    return rows


def _run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_semantic(args: argparse.Namespace) -> None:
    predictor = ROOT / "scripts" / "project_wrappers" / "san_predict.py"
    for filename, labels in _manifest(args.vocab_manifest):
        image = args.images / filename
        if not image.is_file():
            raise FileNotFoundError(image)
        image_id = image.stem
        output_dir = args.semantic_masks / image_id
        _run([
            sys.executable, str(predictor),
            "--config-file", str(args.san_config),
            "--model-path", str(args.san_checkpoint),
            "--img-path", str(image),
            "--vocab", ",".join(labels),
            "--output-dir", str(output_dir),
        ])


def run_depth(args: argparse.Namespace) -> None:
    _run([
        sys.executable, str(ROOT / "scripts" / "project_wrappers" / "marigold_run.py"),
        "--checkpoint", args.marigold_checkpoint,
        "--input_rgb_dir", str(args.images),
        "--output_dir", str(args.depth),
        "--denoise_steps", str(args.denoise_steps),
        "--ensemble_size", str(args.ensemble_size),
    ])


def run_count(args: argparse.Namespace) -> None:
    if not args.instance_masks or not args.counts:
        raise ValueError("count/all requires --instance-masks and --counts")
    args.counts.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.counts.write_text(
        json.dumps(count_masks(args.instance_masks), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_sam(args: argparse.Namespace) -> None:
    if not args.vocab_manifest or not args.semantic_masks or not args.instance_masks:
        raise ValueError("sam/all requires --vocab-manifest, --semantic-masks and --instance-masks")
    script = ROOT / "scripts" / "project_wrappers" / "sam_segment.py"
    for filename, _ in _manifest(args.vocab_manifest):
        image = args.images / filename
        _run([
            sys.executable, str(script),
            "--image", str(image),
            "--semantic-dir", str((args.refined_masks or args.semantic_masks) / image.stem),
            "--output-dir", str(args.instance_masks / image.stem),
            "--checkpoint", str(args.sam_checkpoint),
            "--model-type", args.sam_model_type,
            "--max-points", str(args.reference_point_k),
            "--min-distance", str(args.reference_point_min_distance),
            "--gaussian-sigma", str(args.reference_point_sigma),
        ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("semantic", "depth", "refine", "sam", "count", "all"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--vocab-manifest", type=Path)
    parser.add_argument("--semantic-masks", type=Path)
    parser.add_argument("--refined-masks", type=Path)
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--san-config", type=Path,
                        default=ROOT / "external" / "SAN" / "configs" / "san_clip_vit_large_res4_coco.yaml")
    parser.add_argument("--san-checkpoint", type=Path,
                        default=ROOT / "external" / "SAN" / "models" / "san_vit_large_14.pth")
    parser.add_argument("--marigold-checkpoint", default=MARIGOLD_CHECKPOINT)
    parser.add_argument("--denoise-steps", type=int, default=MARIGOLD_DENOISING_STEPS)
    parser.add_argument("--ensemble-size", type=int, default=MARIGOLD_ENSEMBLE_SIZE)
    parser.add_argument("--instance-masks", type=Path)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path,
                        default=ROOT / "external" / "sam" / "sam_vit_b_01ec64.pth")
    parser.add_argument("--sam-model-type", default="vit_b")
    parser.add_argument("--reference-point-k", type=int, default=REFERENCE_POINT_K)
    parser.add_argument("--reference-point-min-distance", type=int,
                        default=REFERENCE_POINT_MIN_DISTANCE)
    parser.add_argument("--reference-point-sigma", type=float, default=REFERENCE_POINT_SIGMA)
    args = parser.parse_args()

    if args.stage in {"semantic", "all"}:
        if not args.vocab_manifest or not args.semantic_masks:
            parser.error("semantic/all requires --vocab-manifest and --semantic-masks")
        run_semantic(args)
    if args.stage in {"depth", "all"}:
        if not args.depth:
            parser.error("depth/all requires --depth")
        run_depth(args)
    if args.stage in {"refine", "all"}:
        if not args.semantic_masks or not args.depth or not args.refined_masks:
            parser.error("refine/all requires --semantic-masks, --depth and --refined-masks")
        _run([
            sys.executable, str(ROOT / "preprocessing" / "refine_masks.py"),
            "--semantic-masks", str(args.semantic_masks),
            "--depth", str(args.depth / "depth_npy"),
            "--output", str(args.refined_masks),
        ])
    if args.stage in {"sam", "all"}:
        run_sam(args)
    if args.stage == "count":
        run_count(args)
    if args.stage == "all":
        if not args.counts:
            parser.error("all requires --counts")
        run_count(args)


if __name__ == "__main__":
    main()
