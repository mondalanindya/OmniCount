"""Export OmniCount counts from retained SAM instance masks.

The paper's count is the number of retained SAM masks, not the number of
connected components in a semantic mask and not the experimental CLIP rule in
``visualization/count.py``.  The expected layout is:

    <mask-root>/<image-id>/<class-name>/*.png

Every PNG in a class directory represents one retained instance mask.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def count_masks(mask_root: Path) -> dict[str, dict[str, int]]:
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Mask root does not exist: {mask_root}")
    result: dict[str, dict[str, int]] = {}
    for image_dir in sorted(path for path in mask_root.iterdir() if path.is_dir()):
        counts: dict[str, int] = {}
        for class_dir in sorted(path for path in image_dir.iterdir() if path.is_dir()):
            count = sum(
                1 for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            counts[class_dir.name] = count
        result[image_dir.name] = counts
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = count_masks(args.mask_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
