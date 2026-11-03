"""Convert upstream SAN semantic predictions into lossless binary masks."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SAN_ROOT = Path(__file__).resolve().parents[2] / "external" / "SAN"


def _load_san_predictor():
    upstream = SAN_ROOT / "predict.py"
    if not upstream.is_file():
        raise FileNotFoundError(
            f"SAN is not initialized: {upstream}. "
            "Run 'git submodule update --init external/SAN'."
        )
    sys.path.insert(0, str(SAN_ROOT))
    spec = importlib.util.spec_from_file_location("san_upstream_predict", upstream)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load SAN predictor from {upstream}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Predictor


def _safe_label(label: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--img-path", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--output-file")
    args = parser.parse_args()
    if not args.output_dir and not args.output_file:
        parser.error("specify --output-dir or --output-file")

    predictor = _load_san_predictor()(args.config_file, args.model_path)
    result = predictor.predict(args.img_path, args.vocab.split(","), augment_vocabulary=False)
    segmentation = np.asarray(result["sem_seg"])
    vocabulary = result["vocabulary"]
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, label in enumerate(vocabulary):
            Image.fromarray((segmentation == index).astype(np.uint8) * 255).save(
                output_dir / f"output_mask_{_safe_label(label)}.png"
            )
    else:
        Image.fromarray((segmentation == 0).astype(np.uint8) * 255).save(args.output_file)


if __name__ == "__main__":
    main()
