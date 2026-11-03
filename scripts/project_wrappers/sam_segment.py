"""Prompt SAM with semantic-mask reference points and save instance masks."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry


def _points(
    mask: np.ndarray,
    limit: int,
    min_distance: int,
    sigma: float,
) -> np.ndarray:
    """Select semantic local maxima and apply the paper's Gaussian refinement."""
    binary = (mask > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    if sigma > 0:
        distance = cv2.GaussianBlur(distance, (0, 0), sigmaX=sigma, sigmaY=sigma)
    maxima = distance == cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8))
    candidates = np.argwhere(maxima & (binary > 0))
    candidates = sorted(candidates, key=lambda point: distance[tuple(point)], reverse=True)
    chosen: list[tuple[int, int]] = []
    for row, col in candidates:
        if all((row - old_row) ** 2 + (col - old_col) ** 2 >= min_distance ** 2
               for old_row, old_col in chosen):
            chosen.append((row, col))
            if len(chosen) == limit:
                break
    return np.asarray([(col, row) for row, col in chosen], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--semantic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--max-points", type=int, default=16)
    parser.add_argument("--min-distance", type=int, default=4)
    parser.add_argument("--gaussian-sigma", type=float, default=0.4)
    args = parser.parse_args()

    image = np.asarray(Image.open(args.image).convert("RGB"))
    predictor = SamPredictor(sam_model_registry[args.model_type](checkpoint=str(args.checkpoint)))
    predictor.set_image(image)
    for semantic_path in sorted(args.semantic_dir.glob("*.png")):
        semantic = np.asarray(Image.open(semantic_path).convert("L"))
        points = _points(
            semantic, args.max_points, args.min_distance, args.gaussian_sigma
        )
        class_name = semantic_path.stem.removeprefix("output_mask_")
        class_dir = args.output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for index, point in enumerate(points):
            masks, scores, _ = predictor.predict(
                point_coords=point[None, :], point_labels=np.ones(1, dtype=np.int32),
                multimask_output=True,
            )
            Image.fromarray((masks[int(np.argmax(scores))] * 255).astype(np.uint8)).save(
                class_dir / f"instance_{index:04d}.png"
            )


if __name__ == "__main__":
    main()
