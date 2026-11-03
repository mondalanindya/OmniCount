# OmniCount Project Folder

This folder contains the research code for OmniCount: preprocessing, counting pipelines, metrics, visualization, and helper scripts.

## Key Pieces

- `core/`: counting and refinement pipelines
- `preprocessing/`: depth and mask cleanup, patch extraction
- `metrics/`: evaluation scripts
- `visualization/`: overlays and inspection utilities
- `baselines/`: CLIPSeg baseline experiments
- `scripts/project_wrappers/`: repo-local launch wrappers for external submodules
- `scripts/project_wrappers/san_predict.py`: SAN semantic binary-mask adapter
- `scripts/project_wrappers/sam_segment.py`: SAM reference-point segmentation
- `scripts/project_wrappers/marigold_run.py`: Marigold depth estimation
- `preprocessing/refine_masks.py`: depth-guided semantic-mask refinement
- `visualization/count_masks.py`: retained-instance-mask counting and JSON export
- `scripts/run_pipeline.py`: staged semantic, depth, refinement, SAM, and count
  pipeline launcher

## Setup

Install the outer dependencies and submodule dependencies from the repository root, then run the scripts from that root so relative paths resolve correctly.

## Notes

Some scripts retain historical experiment blocks for traceability. Generated outputs are not committed and are expected to be recreated locally.

## Paper evaluation settings

The paper-aligned configuration is centralized in `core/paper_config.py`:

- SAN uses ViT-Large.
- SAM uses ViT-Base (`vit_b`) with `sam_vit_b_01ec64.pth`.
- SAM reference-point selection uses `K=16`, Gaussian sigma `0.4`, and
  four-pixel minimum spacing.
- Depth-guided refinement uses a 10-pixel search window and depth threshold
  `0.3`.
- The SAM fallback grid uses 32 points per side and a minimum mask region area
  of 25 pixels.
- Marigold uses checkpoint `prs-eth/marigold-depth-v1-0`, 50 denoising steps,
  and ensemble size 10.

The SAN wrappers read an image-to-vocabulary TSV manifest. Each row has the
form `image_filename<TAB>label[,label...]`; only the labels listed for that
image are queried. This is the multi-label behavior used for PASCAL VOC and
OmniCount-191. `scripts/run_pipeline.py` provides the same behavior through
its `semantic` stage.

The published count is the number of retained SAM instance masks. Use
`visualization/count_masks.py` to export per-image/per-class JSON counts;
`visualization/count.py` is an experimental visualization utility, not the
authoritative counting implementation.

`metrics/metric_multi.py` computes mRMSE as the mean of the per-category RMSE
values over all images, matching the category-averaged definition. Missing
labels are treated as zero for both ground truth and prediction.

The OmniCount-191 zero-shot split uses 118 training classes and 73 test
classes, with 26,978 training images and 3,252 test images. The split
manifest is supplied as the input TSV to the multi-label wrappers and
pipeline.

## Running the pipeline

Run stages independently or use `all`:

```text
python scripts/run_pipeline.py all ^
  --images <images> ^
  --vocab-manifest <manifest.tsv> ^
  --semantic-masks <output>/binary_masks ^
  --depth <output>/depth ^
  --refined-masks <output>/refined_masks ^
  --instance-masks <output>/sam_masks ^
  --counts <output>/predictions.json
```

The manifest must contain one image and its requested labels per line,
separated by a tab. The generated count JSON is based on the retained SAM
instance-mask files under the instance-mask output directory.
