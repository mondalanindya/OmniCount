"""Apply the paper's depth-guided semantic-mask refinement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def refine(mask: np.ndarray, others: list[np.ndarray], depth: np.ndarray,
           window: int = 10, threshold: float = 0.3) -> np.ndarray:
    mask = mask > 0
    result = np.zeros(mask.shape, dtype=np.uint8)
    if not mask.any():
        return result
    mean_depth = float(depth[mask].mean())
    rows, cols = np.where(mask)
    for row, col in zip(rows, cols):
        row_slice = slice(max(0, row - window), min(mask.shape[0], row + window))
        col_slice = slice(max(0, col - window), min(mask.shape[1], col + window))
        candidate = np.abs(depth[row_slice, col_slice] - mean_depth) < threshold
        if others:
            occupied = np.logical_or.reduce([other[row_slice, col_slice] > 0 for other in others])
            candidate &= ~occupied
        tile = result[row_slice, col_slice]
        tile[candidate] = 255
        result[row_slice, col_slice] = tile
    structure = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), 5)
    return ndimage.binary_opening(result > 0, structure=structure).astype(np.uint8) * 255


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-masks", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True, help="Marigold depth_npy directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for image_dir in sorted(path for path in args.semantic_masks.iterdir() if path.is_dir()):
        depth_path = args.depth / f"{image_dir.name}_pred.npy"
        if not depth_path.is_file():
            raise FileNotFoundError(depth_path)
        depth = np.load(depth_path).astype(np.float32)
        paths = sorted(image_dir.glob("*.png"))
        masks = [np.asarray(Image.open(path).convert("L")) for path in paths]
        for path, mask in zip(paths, masks):
            refined = refine(mask, [other for other in masks if other is not mask], depth)
            output_dir = args.output / image_dir.name
            output_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(refined).save(output_dir / path.name)


if __name__ == "__main__":
    main()
