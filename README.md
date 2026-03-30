# WingMask — Butterfly Wing Segmentation

SAM2-based pipeline for segmenting butterfly wings from specimen images. Extracts four wing quadrants (upper-left, upper-right, lower-left, lower-right), producing per-wing crops and binary masks.

<p align="center"><img src="https://github.com/peterhpark/WingMask/blob/master/images/demo.JPG" width="800"></p>

## Features

- **SAM2 segmentation** with multi-point prompting and farthest-point sampling
- **Solidity-based quality gate** — detects fragmented SAM masks and falls back to local Otsu thresholding
- **Artifact rejection** — filters color checkers, rulers, labels, and lens reflections via hue entropy, aspect ratio, and white-core scoring
- **Bilateral symmetry validation** — L-R wing pairs must match in color and area
- **Graduated acceptance** — accepts 3/4 wings when the found wings pass quality checks
- **Species-template feedback** — two-pass system that builds per-species color histogram templates from successful results, then retries failures with alternative parameter sets scored against templates
- **Area-based scoring** — template matching penalizes masks whose area deviates from the species mean, catching background leakage and fragmented masks
- **Multi-GPU support** — distributes work across GPUs via `torch.multiprocessing`
- **Configurable genus filter** — not limited to Heliconius; works with any genus

## Install

```bash
git clone https://github.com/peterhpark/WingMask && cd WingMask/

# Create environment
conda create -n wingmask python=3.10
conda activate wingmask

# Install dependencies
pip install torch torchvision  # match your CUDA version
pip install sam2
pip install opencv-python numpy pandas matplotlib

# Download SAM2 checkpoint
wget -P /scratch/park/models/ https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

## Core Components

### `wing_segmentation_v2.py`

The segmentation engine. Key classes:

- **`WingSegmenter`** — main pipeline class. Handles model loading, foreground detection, candidate finding, SAM2 prompting, mask refinement, symmetry validation, and wing recovery.
- **`SpeciesTemplateLibrary`** — builds per-species, per-quadrant color histogram templates for adaptive parameter tuning.
- **`SegmentationResult`** — dataclass containing segmentation output (wings dict, confidence, timing).

### `generate_heliconius_dataset.py`

Full dataset generation pipeline with 7 phases:

1. **Census** — find all images for a genus
2. **Multi-GPU segmentation** — SAM2 + Otsu + quality gates
3. **Template feedback** (Phase 2b) — retry failures using species templates
4. **Global scale factor** — compute 90th-percentile reference for standardization
5. **Standardize & save** — uniform-scale crops and masks
6. **HTML segmentation report** — per-subspecies gallery with overlays
7. **HTML analysis report** — dataset-wide statistics and charts

### `run_heliconius_segmentation.py`

Lightweight single-GPU script for quick segmentation runs without the full dataset pipeline.

## Usage

### Quick single-GPU segmentation

```bash
python run_heliconius_segmentation.py \
    --image-root /path/to/Butterfly_dataset-raw \
    --output-dir /path/to/output \
    --checkpoint /scratch/park/models/sam2.1_hiera_large.pt \
    --genus Heliconius
```

Options:
- `--device cuda:0` — GPU device (default: `cuda:0`)
- `--genus Heliconius` — genus filter (directory name prefix)
- `--skip-existing` — resume a partial run
- `--padding 75` — pixel padding around wing crops

Output:
```
output/
  Heliconius erato/
    12345_CAM001234_d__upper_left.png    # transparent PNG (BGRA)
    12345_CAM001234_d__upper_right.png
    12345_CAM001234_d__lower_left.png
    12345_CAM001234_d__lower_right.png
  segmentation_results.csv
```

### Full dataset pipeline

```bash
python generate_heliconius_dataset.py \
    --image-root /path/to/Butterfly_dataset-raw \
    --checkpoint /scratch/park/models/sam2.1_hiera_large.pt \
    --output-dir /path/to/Heliconius-Segmented \
    --gpu-ids 0
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--image-root` | (required) | Root directory containing species image folders |
| `--checkpoint` | (required) | Path to SAM2 checkpoint (`.pt`) |
| `--output-dir` | (required) | Output directory for the dataset |
| `--genus` | `Heliconius` | Genus to filter (directory name prefix) |
| `--metadata` | None | Path to metadata CSV (optional, see below) |
| `--model-type` | `sam2_hiera_large` | SAM model type |
| `--gpu-ids` | all available | Comma-separated GPU IDs (e.g. `0,1,2,3`) |
| `--canvas-size` | `512` | Canvas size for standardized crops |
| `--margin` | `0.9` | Fraction of canvas the reference wing may fill |
| `--percentile` | `90` | Percentile for scale reference |
| `--padding` | `75` | Pixel padding around wing crops |
| `--gallery-per-subspecies` | `3` | Examples per subspecies in HTML report |
| `--std-workers` | `16` | CPU workers for standardization |
| `--keep-raw` | off | Keep raw (unstandardized) crops directory |
| `--no-template-feedback` | off | Skip the template feedback retry pass |
| `--template-device` | first GPU | GPU for template feedback pass |

Output:
```
output/
  crops/{species_dir}/{quadrant}/{stem}_{part}.png   # standardized crops
  masks/{species_dir}/{quadrant}/{stem}_{part}.png   # binary masks
  heliconius_wings_metadata.csv                       # success-only metadata
  segmentation_results_all.csv                        # all results
  segmentation_report.html                            # per-subspecies gallery
  analysis_report.html                                # dataset statistics
  scale_info.json                                     # scale parameters
```

### Metadata CSV (`--metadata`)

Optional. When provided, the output CSV is enriched with biological annotations from the metadata file. The CSV must have a `filename` column (to join with image filenames) and a `genus` column (to filter for the target genus).

Without `--metadata`:
- genus, species, subspecies are parsed from directory names (e.g. `Heliconius_erato_ssp._cyrbia`)

With `--metadata`:
- Adds: Sex, hybrid_stat, mimic_group, Locality, Collected_by, Date, Brood, Cross_Type, Stage, CAMID, Sample_accession, and other columns present in the CSV

### Python API

```python
from wing_segmentation_v2 import WingSegmenter, SpeciesTemplateLibrary

# Basic segmentation
segmenter = WingSegmenter(
    checkpoint="/scratch/park/models/sam2.1_hiera_large.pt",
    model_type="sam2_hiera_large",
    device="cuda:0",
)
result = segmenter.segment_image("/path/to/image.jpg")
print(f"{result.n_wings_found}/4 wings, confidence={result.confidence:.2f}")

for quadrant, wing in result.wings.items():
    if wing is not None:
        # wing.crop — BGR image of the wing crop
        # wing.mask — boolean mask within the crop
        # wing.bbox — (x1, y1, x2, y2) in original image coordinates
        pass

# Template feedback (batch)
results = [segmenter.segment_image(p) for p in image_paths]
improved, templates = segmenter.segment_with_template_feedback(
    results,
    min_template_corr=0.3,
    retry_below_wings=4,
)
```

### Diagnostic tools

The test notebooks include a diagnostic cell for inspecting pipeline stages on individual images:

```python
# In wing_segmentation_v3_diverse-test.ipynb, Cell "8b. Mask Diagnostic"
diag_result = next(r for r in results if "hecale" in r.path.lower())
DIAG_QUADRANT = "upper_right"
info = segmenter._debug_segment_quadrant(diag_result.path, quadrant=DIAG_QUADRANT)
```

This produces a 2x3 grid showing: input image, foreground mask, raw SAM2 mask (with solidity score), local Otsu threshold (with IoU), edge band / code path, and final mask (with clip box).

## Test Notebooks

- **`wing_segmentation_v3_diverse-test.ipynb`** — tests the pipeline across diverse species with SAM2. Includes success/failure analysis, diagnostic cell, and standardized gallery.
- **`wing_segmentation_v3_template_feedback_test.ipynb`** — tests the species-template feedback system. Samples multiple images per species, shows before/after comparison, template coverage, intra-species consistency, and parameter grid analysis. Supports `GENUS_FILTER` to restrict to a specific genus (e.g. `"Heliconius"`).

## Pipeline Parameters

Key tunable parameters in `WingSegmenter._params`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `clip_expand` | `2.0` | Spatial clip box expansion factor |
| `clip_expand_high_iou` | `1.5` | Tighter clip for high-IoU (> 0.5) path |
| `iou_high` | `0.5` | IoU threshold for loose fusion path |
| `iou_low` | `0.3` | IoU threshold for SAM-primary path |
| `edge_dilate_k` | `11` | Edge band dilation kernel size |
| `edge_erode_k` | `5` | Edge band erosion kernel size |
| `solidity_thresh` | `0.4` | SAM mask fragmentation threshold (below = fragmented) |

## Acknowledgements

This project was inspired by [WingSeg](https://github.com/agporto/WingSeg) by Arthur Porto. The codebase has been completely rewritten to use SAM2 with adaptive species-template feedback.
