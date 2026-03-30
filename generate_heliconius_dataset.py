#!/usr/bin/env python3
"""generate_heliconius_dataset.py — Build a butterfly wing training dataset.

Multi-GPU pipeline that segments butterfly images for a given genus,
applies species-template feedback to improve results, standardises wing
crops to a common scale (90th-percentile reference), and produces:

  - Organised crop folders:  {output}/crops/{species_dir}/{part}/{stem}_{part}.png
  - Binary mask folders:     {output}/masks/{species_dir}/{part}/{stem}_{part}.png
  - Metadata CSV with biological columns first
  - HTML segmentation report (per-subspecies examples)
  - HTML dataset analysis report (distributions, charts)

Usage
-----
    # Heliconius (default genus) — uses all available GPUs automatically
    python generate_heliconius_dataset.py \\
        --image-root  /path/to/Butterfly_dataset-raw \\
        --checkpoint  /scratch/park/models/sam2.1_hiera_large.pt \\
        --output-dir  /path/to/Heliconius-Segmented

    # Single GPU only
    python generate_heliconius_dataset.py \\
        --image-root  /path/to/Butterfly_dataset-raw \\
        --checkpoint  /scratch/park/models/sam2.1_hiera_large.pt \\
        --output-dir  /path/to/Heliconius-Segmented \\
        --gpu-ids 0

    # Different genus, with metadata CSV
    python generate_heliconius_dataset.py \\
        --image-root  /path/to/images \\
        --metadata    dorsal_img_master_clean.csv \\
        --checkpoint  /scratch/park/models/sam2.1_hiera_large.pt \\
        --output-dir  /path/to/output \\
        --genus Ithomiinae

Pipeline phases:
  1.  Census — find all images for the genus
  2.  Multi-GPU segmentation (SAM2 + Otsu + solidity checks)
  2b. Template feedback — retry failures using per-species color templates
  3.  Compute global scale factor
  4.  Standardise & save crops
  5.  Metadata CSV
  6.  HTML segmentation report
  7.  HTML analysis report

The script automatically distributes work across N GPUs using
torch.multiprocessing (spawn) and parallelises the CPU-bound standardisation
pass with concurrent.futures.  The --metadata flag is optional; biological
columns are parsed from directory names when no CSV is provided.
"""

import argparse
import base64
import json
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.multiprocessing as mp

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# ── Local imports ────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from wing_segmentation_v2 import (
    WingSegmenter, QUADRANT_NAMES, SpeciesTemplateLibrary,
)

# ── Constants ────────────────────────────────────────────────────────────
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORM_LONG_SIDE = 1024
PART_SUFFIX = {
    "upper_left": "upper-left",
    "upper_right": "upper-right",
    "lower_left": "lower-left",
    "lower_right": "lower-right",
}
OVERLAY_COLOURS = {
    "upper_left": (0, 200, 0),
    "upper_right": (0, 0, 220),
    "lower_left": (200, 130, 0),
    "lower_right": (150, 0, 180),
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("heliconius_dataset")

# Silence SAM2's verbose per-image logging
logging.getLogger("sam2").setLevel(logging.WARNING)
logging.getLogger("sam2.sam2_image_predictor").setLevel(logging.WARNING)

# Ensure unbuffered stdout for conda run / piped environments
sys.stdout.reconfigure(line_buffering=True)


# ═════════════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════════════

def parse_species_dir(species_dir: str) -> Dict[str, str]:
    """Parse a species directory name into genus, species, subspecies.

    Examples
    --------
    >>> parse_species_dir("Heliconius_erato_ssp._cyrbia")
    {'genus': 'Heliconius', 'species': 'Heliconius erato', 'subspecies': 'cyrbia',
     'Taxonomic_Name': 'Heliconius erato ssp. cyrbia'}
    >>> parse_species_dir("Heliconius_erato_cross_hybrid")
    {'genus': 'Heliconius', 'species': 'Heliconius erato', 'subspecies': 'cross hybrid',
     'Taxonomic_Name': 'Heliconius erato cross hybrid'}
    >>> parse_species_dir("Heliconius_sp.")
    {'genus': 'Heliconius', 'species': 'Heliconius sp.', 'subspecies': 'unknown',
     'Taxonomic_Name': 'Heliconius sp.'}
    """
    parts = species_dir.split("_")
    genus = parts[0] if parts else "unknown"

    # Find the subspecies marker
    ssp_idx = None
    cross_idx = None
    for i, p in enumerate(parts):
        if p == "ssp.":
            ssp_idx = i
            break
        if p == "cross":
            cross_idx = i
            break

    if ssp_idx is not None:
        species_epithet = "_".join(parts[1:ssp_idx])
        subspecies = "_".join(parts[ssp_idx + 1:]).lstrip("_")
        species = f"{genus} {species_epithet}"
        taxon = f"{species} ssp. {subspecies.replace('_', ' ')}"
    elif cross_idx is not None:
        species_epithet = "_".join(parts[1:cross_idx])
        subspecies = "_".join(parts[cross_idx:]).replace("_", " ")
        species = f"{genus} {species_epithet}"
        taxon = f"{species} {subspecies}"
    else:
        species_epithet = "_".join(parts[1:])
        species = f"{genus} {species_epithet.replace('_', ' ')}".rstrip()
        subspecies = "unknown"
        taxon = species

    return {
        "genus": genus,
        "species": species or f"{genus} sp.",
        "subspecies": subspecies or "unknown",
        "Taxonomic_Name": taxon,
    }


def _fill_from_species_dir(merged: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN biological columns using parsed species_dir names."""
    missing = merged["species"].isna()
    if not missing.any():
        return merged
    parsed = merged.loc[missing, "species_dir"].apply(parse_species_dir)
    parsed_df = pd.DataFrame(parsed.tolist(), index=parsed.index)
    for col in ["genus", "species", "subspecies", "Taxonomic_Name"]:
        if col in merged.columns:
            merged.loc[missing, col] = parsed_df[col]
    n = int(missing.sum())
    log.info(f"Filled {n} rows with biological info parsed from species_dir")
    return merged


def detect_condition(filename: str) -> str:
    fn = filename.lower()
    if "_whitestandard" in fn:
        return "whitestandard"
    if "_hwd" in fn:
        return "hwd"
    if "_fwd" in fn:
        return "fwd"
    if "_cs" in fn or fn.startswith("cs"):
        return "cs"
    return "d"


def place_on_canvas(arr, scale, canvas_h, canvas_w, is_mask=False):
    """Scale *arr* and centre on a black canvas (matches wing_segmentation_v2)."""
    if is_mask:
        src = arr.astype(np.uint8) * 255
        interp = cv2.INTER_NEAREST
    else:
        src = arr
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    new_h = int(round(src.shape[0] * scale))
    new_w = int(round(src.shape[1] * scale))
    if new_h < 1 or new_w < 1:
        if is_mask:
            return np.zeros((canvas_h, canvas_w), dtype=bool)
        return np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    resized = cv2.resize(src, (new_w, new_h), interpolation=interp)

    if is_mask:
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    else:
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    y_off = (canvas_h - new_h) // 2
    x_off = (canvas_w - new_w) // 2
    src_y1, src_x1 = max(0, -y_off), max(0, -x_off)
    src_y2 = min(new_h, canvas_h - y_off)
    src_x2 = min(new_w, canvas_w - x_off)
    dst_y1, dst_x1 = max(0, y_off), max(0, x_off)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]

    if is_mask:
        return canvas > 127
    return canvas


def split_list(items, n):
    """Split *items* into *n* roughly-equal chunks."""
    k, m = divmod(len(items), n)
    return [items[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]


def _fmt_duration(seconds: float) -> str:
    """Format seconds as a human-readable string (e.g. '2h 15m 03s')."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


class PhaseTimer:
    """Track per-phase timing and estimate remaining pipeline time.

    Usage::

        timer = PhaseTimer(["Phase 1", "Phase 2", "Phase 3"])
        timer.start("Phase 1")
        ...
        timer.end("Phase 1")
        # logs elapsed + ETA for remaining phases
    """

    # Rough weight estimates for each phase (relative to Phase 2).
    # These are used for the initial ETA before any phase has completed;
    # once a phase finishes its actual time replaces the estimate.
    _DEFAULT_WEIGHTS = {
        "Phase 1: Census": 0.01,
        "Phase 2: Segmentation": 1.0,
        "Phase 2b: Template feedback": 0.15,
        "Phase 3: Scale factor": 0.01,
        "Phase 4: Standardise": 0.10,
        "Phase 5: Metadata CSV": 0.01,
        "Phase 6: HTML report": 0.02,
        "Phase 7: Analysis report": 0.02,
    }

    def __init__(self, phases: List[str], n_images: int = 0):
        self.phases = phases
        self.n_images = n_images
        self._start_times: Dict[str, float] = {}
        self._durations: Dict[str, float] = {}
        self._pipeline_start = time.time()

    def start(self, phase: str) -> None:
        self._start_times[phase] = time.time()
        elapsed_total = time.time() - self._pipeline_start
        eta = self._estimate_remaining(phase)
        eta_str = f"  ETA remaining: ~{_fmt_duration(eta)}" if eta > 0 else ""
        log.info("=" * 60)
        log.info(f"{phase}  [pipeline elapsed: {_fmt_duration(elapsed_total)}]{eta_str}")
        log.info("=" * 60)

    def end(self, phase: str, extra: str = "") -> None:
        t = time.time() - self._start_times.get(phase, time.time())
        self._durations[phase] = t
        msg = f"{phase} done in {_fmt_duration(t)}"
        if extra:
            msg += f"  ({extra})"
        log.info(msg)

    def _estimate_remaining(self, current_phase: str) -> float:
        """Estimate time remaining after *current_phase* starts."""
        # If we have no completed phases yet, use weight-based estimate
        idx = self.phases.index(current_phase) if current_phase in self.phases else 0
        remaining_phases = self.phases[idx:]  # includes current

        # If we have Phase 2 actual time, scale remaining weights from it
        completed_actual = sum(self._durations.values())
        completed_weight = sum(
            self._DEFAULT_WEIGHTS.get(p, 0.02)
            for p in self.phases
            if p in self._durations
        )
        remaining_weight = sum(
            self._DEFAULT_WEIGHTS.get(p, 0.02)
            for p in remaining_phases
        )

        if completed_weight > 0 and completed_actual > 0:
            # Scale: remaining_time ≈ (remaining_weight / completed_weight) * completed_actual
            return (remaining_weight / completed_weight) * completed_actual
        return 0.0

    def summary(self) -> None:
        """Print a timing summary for all completed phases."""
        total = time.time() - self._pipeline_start
        log.info("-" * 60)
        log.info("Phase timing summary:")
        for phase in self.phases:
            if phase in self._durations:
                d = self._durations[phase]
                pct = 100 * d / total if total > 0 else 0
                log.info(f"  {phase:40s} {_fmt_duration(d):>10s}  ({pct:4.1f}%)")
        log.info(f"  {'TOTAL':40s} {_fmt_duration(total):>10s}")
        if self.n_images > 0:
            log.info(f"  {'':40s} {total/self.n_images:.2f}s/image")


def fig_to_base64(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def img_to_base64_jpg(img_bgr, max_width=300, quality=80):
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        img_bgr = cv2.resize(img_bgr, (max_width, int(h * scale)),
                              interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def img_to_base64_png(img_bgr, max_width=128):
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        img_bgr = cv2.resize(img_bgr, (max_width, int(h * scale)),
                              interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ═════════════════════════════════════════════════════════════════════════
#  Phase 1 — Census
# ═════════════════════════════════════════════════════════════════════════

def build_census(
    image_root: str,
    metadata_csv: Optional[str] = None,
    genus: str = "Heliconius",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Return (census_df, meta_df_filtered) for all images of *genus* on disk.

    If *metadata_csv* is None, meta is returned as None and downstream
    phases that need it will gracefully degrade (biological columns filled
    from directory names instead).
    """
    genus_lower = genus.lower()
    records = []
    for entry in sorted(os.scandir(image_root), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        dirname = entry.name
        if not dirname.lower().startswith(genus_lower):
            continue
        for fname in sorted(os.listdir(entry.path)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                continue
            records.append({
                "full_path": os.path.join(entry.path, fname),
                "species_dir": dirname,
                "filename": fname,
                "condition": detect_condition(fname),
            })

    census_df = pd.DataFrame(records)
    log.info(f"Filesystem census: {len(census_df)} {genus} images in "
             f"{census_df.species_dir.nunique()} folders")

    # Load metadata (optional)
    meta_filtered = None
    if metadata_csv is not None and os.path.isfile(metadata_csv):
        meta_df = pd.read_csv(metadata_csv, low_memory=False)
        if "genus" in meta_df.columns:
            meta_filtered = meta_df[
                meta_df["genus"].astype(str).str.lower().str.strip() == genus_lower
            ].copy()
            log.info(f"Metadata: {len(meta_filtered)} {genus} rows")
        else:
            log.warning("Metadata CSV has no 'genus' column — skipping metadata join")

    return census_df, meta_filtered


# ═════════════════════════════════════════════════════════════════════════
#  Phase 2 — GPU worker
# ═════════════════════════════════════════════════════════════════════════

def _gpu_worker(
    gpu_id: int,
    paths_file: str,
    raw_dir: str,
    measurement_file: str,
    result_file: str,
    gallery_file: str,
    checkpoint: str,
    model_type: str,
    padding: int,
    bar_position: int = 0,
):
    """Segment images on one GPU; save raw crops + measurements to disk."""
    device = f"cuda:{gpu_id}"
    segmenter = WingSegmenter(
        checkpoint=checkpoint, model_type=model_type,
        device=device, padding=padding,
    )

    with open(paths_file) as f:
        paths = [line.strip() for line in f if line.strip()]
    with open(gallery_file) as f:
        gallery_set = set(json.load(f))

    measurements = []
    results_meta = []
    total = len(paths)
    t0 = time.time()
    n_ok = 0

    # Set up progress bar (tqdm if available + interactive terminal)
    use_tqdm = TQDM_AVAILABLE and sys.stdout.isatty()
    pbar = None
    if use_tqdm:
        pbar = tqdm(
            total=total,
            desc=f"GPU {gpu_id}",
            position=bar_position,
            leave=True,
            bar_format=(
                "{l_bar}{bar}| {n_fmt}/{total_fmt} "
                "[{elapsed}<{remaining}, {rate_fmt}, "
                "success={postfix[0]}/{postfix[1]}]"
            ),
            postfix=[0, 0],  # [n_success, n_processed]
        )

    for idx, path in enumerate(paths):
        result = segmenter.segment_image(path)

        species_dir = os.path.basename(os.path.dirname(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        cond = detect_condition(os.path.basename(path))

        meta = {
            "path": path,
            "species_dir": species_dir,
            "filename": os.path.basename(path),
            "stem": stem,
            "n_wings": result.n_wings_found,
            "elapsed_ms": round(result.elapsed_ms, 1),
            "error": result.error,
            "image_h": int(result.image_shape[0]),
            "image_w": int(result.image_shape[1]),
            "success": result.n_wings_found >= 3 and result.error is None,
            "complete": result.n_wings_found == 4 and result.error is None,
            "confidence": result.confidence,
            "condition": cond,
        }

        if meta["success"]:
            img_h, img_w = result.image_shape[:2]
            norm = NORM_LONG_SIDE / max(img_h, img_w)

            for qname in QUADRANT_NAMES:
                wing = result.wings[qname]
                if wing is None:
                    continue
                suffix = PART_SUFFIX[qname]
                part_raw_dir = os.path.join(raw_dir, species_dir, qname)
                os.makedirs(part_raw_dir, exist_ok=True)

                crop_fname = f"{stem}_{suffix}.png"
                mask_fname = f"{stem}_{suffix}_mask.png"
                cv2.imwrite(os.path.join(part_raw_dir, crop_fname), wing.crop)
                cv2.imwrite(
                    os.path.join(part_raw_dir, mask_fname),
                    wing.mask.astype(np.uint8) * 255,
                )

                ys, xs = np.where(wing.mask)
                if len(ys) > 0:
                    bh = (int(ys.max()) - int(ys.min()) + 1) * norm
                    bw = (int(xs.max()) - int(xs.min()) + 1) * norm
                    measurements.append({
                        "norm_h": round(float(bh), 2),
                        "norm_w": round(float(bw), 2),
                        "condition": cond,
                    })

        # Gallery: save overlay + original thumbnail
        if path in gallery_set and meta["success"]:
            img_bgr = cv2.imread(path)
            if img_bgr is not None:
                h, w = img_bgr.shape[:2]
                overlay = img_bgr.copy()
                for qname in QUADRANT_NAMES:
                    wing = result.wings[qname]
                    if wing is None:
                        continue
                    col = OVERLAY_COLOURS[qname]
                    x1, y1, x2, y2 = wing.bbox
                    full_mask = np.zeros((h, w), dtype=bool)
                    full_mask[y1:y2, x1:x2] = wing.mask
                    overlay[full_mask] = (
                        overlay[full_mask].astype(float) * 0.6
                        + np.array(col, dtype=float) * 0.4
                    ).astype(np.uint8)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 3)

                gallery_dir = os.path.join(raw_dir, "_gallery")
                os.makedirs(gallery_dir, exist_ok=True)
                # Resize to reasonable thumbnail
                thumb_w = 600
                thumb_h = int(h * thumb_w / w)
                cv2.imwrite(
                    os.path.join(gallery_dir, f"{stem}_overlay.jpg"),
                    cv2.resize(overlay, (thumb_w, thumb_h)),
                    [cv2.IMWRITE_JPEG_QUALITY, 88],
                )
                cv2.imwrite(
                    os.path.join(gallery_dir, f"{stem}_original.jpg"),
                    cv2.resize(img_bgr, (thumb_w, thumb_h)),
                    [cv2.IMWRITE_JPEG_QUALITY, 88],
                )

        results_meta.append(meta)
        if meta["success"]:
            n_ok += 1

        # Update progress
        if pbar is not None:
            pbar.postfix[0] = n_ok
            pbar.postfix[1] = idx + 1
            pbar.update(1)
        elif (idx + 1) % 100 == 0 or idx == total - 1:
            elapsed = time.time() - t0
            rate = (idx + 1) / elapsed
            eta = (total - idx - 1) / rate if rate > 0 else 0
            print(
                f"[GPU {gpu_id}] {idx + 1:5d}/{total} "
                f"({100 * (idx + 1) / total:.0f}%) "
                f"success={n_ok} "
                f"rate={rate:.1f} img/s "
                f"ETA {eta:.0f}s",
                flush=True,
            )

    if pbar is not None:
        pbar.close()

    with open(measurement_file, "w") as f:
        for m in measurements:
            f.write(json.dumps(m) + "\n")
    with open(result_file, "w") as f:
        for r in results_meta:
            f.write(json.dumps(r) + "\n")

    print(
        f"[GPU {gpu_id}] DONE: {total} images, {n_ok} successes "
        f"({100 * n_ok / max(total, 1):.1f}%) in {time.time() - t0:.0f}s",
        flush=True,
    )


# ═════════════════════════════════════════════════════════════════════════
#  Phase 2b — Template feedback (single-GPU retry pass)
# ═════════════════════════════════════════════════════════════════════════

def _reconstruct_result(rmeta: dict, raw_dir: str) -> "SegmentationResult":
    """Rebuild a SegmentationResult from saved JSONL metadata + crop files.

    This avoids re-running segmentation just to get the mask arrays —
    the GPU workers already saved crop PNGs and mask PNGs to disk.
    """
    from wing_segmentation_v2 import WingResult, SegmentationResult

    path = rmeta["path"]
    species_dir = rmeta["species_dir"]
    stem = rmeta["stem"]
    img_h, img_w = rmeta["image_h"], rmeta["image_w"]

    wings: Dict[str, Optional["WingResult"]] = {}
    for qname in QUADRANT_NAMES:
        suffix = PART_SUFFIX[qname]
        crop_path = os.path.join(raw_dir, species_dir, qname,
                                 f"{stem}_{suffix}.png")
        mask_path = os.path.join(raw_dir, species_dir, qname,
                                 f"{stem}_{suffix}_mask.png")
        if not os.path.isfile(crop_path) or not os.path.isfile(mask_path):
            wings[qname] = None
            continue
        crop = cv2.imread(crop_path)
        mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if crop is None or mask_raw is None:
            wings[qname] = None
            continue
        mask = mask_raw > 127
        ys, xs = np.where(mask)
        if len(ys) == 0:
            wings[qname] = None
            continue
        bbox = (int(xs.min()), int(ys.min()),
                int(xs.max()) + 1, int(ys.max()) + 1)
        cx, cy = float(xs.mean()), float(ys.mean())
        wings[qname] = WingResult(
            name=qname, crop=crop, mask=mask,
            bbox=bbox, centroid=(cx, cy), area=int(mask.sum()),
        )

    n_found = sum(1 for w in wings.values() if w is not None)
    return SegmentationResult(
        path=path,
        image_shape=(img_h, img_w),
        wings=wings,
        n_wings_found=n_found,
        elapsed_ms=rmeta.get("elapsed_ms", 0.0),
        error=rmeta.get("error"),
        confidence=rmeta.get("confidence", n_found / 4.0),
    )


def run_template_feedback(
    result_files: List[str],
    raw_dir: str,
    checkpoint: str,
    model_type: str,
    device: str,
    padding: int,
) -> int:
    """Run the species-template feedback pass over initial results.

    Reconstructs SegmentationResult objects from saved crop/mask files
    (no re-segmentation needed), then retries only failures and outliers.

    Returns the number of images improved.
    """
    # Load all initial results metadata
    all_results_meta: List[dict] = []
    file_indices: List[int] = []  # which result_file each came from
    for fi, rf in enumerate(result_files):
        with open(rf) as f:
            for line in f:
                all_results_meta.append(json.loads(line))
                file_indices.append(fi)

    log.info(f"Template feedback: {len(all_results_meta)} images from "
             f"{len(result_files)} GPU workers")

    # Reconstruct SegmentationResult objects from saved crops + masks
    # (fast — just reads PNGs from disk, no GPU work)
    t0 = time.time()
    pass1_results = []
    for idx, rmeta in enumerate(all_results_meta):
        result = _reconstruct_result(rmeta, raw_dir)
        pass1_results.append(result)
    log.info(f"Reconstructed {len(pass1_results)} results from disk "
             f"in {time.time() - t0:.1f}s")

    # Init segmenter for the retry pass only
    segmenter = WingSegmenter(
        checkpoint=checkpoint, model_type=model_type,
        device=device, padding=padding,
    )

    # Run template feedback (only re-segments failures + outliers)
    pass2_results, template_lib = segmenter.segment_with_template_feedback(
        pass1_results,
        min_template_corr=0.3,
        retry_below_wings=4,
        verbose=True,
    )

    # Find improved results and re-save crops + update metadata
    n_improved = 0
    for idx, (r1, r2) in enumerate(zip(pass1_results, pass2_results)):
        if r2 is r1:
            continue  # not improved
        n_improved += 1
        rmeta = all_results_meta[idx]
        species_dir = rmeta["species_dir"]
        stem = rmeta["stem"]

        # Update metadata
        rmeta["n_wings"] = r2.n_wings_found
        rmeta["success"] = r2.n_wings_found >= 3 and r2.error is None
        rmeta["complete"] = r2.n_wings_found == 4 and r2.error is None
        rmeta["confidence"] = r2.confidence
        rmeta["error"] = r2.error
        rmeta["template_improved"] = True

        # Re-save crops
        if rmeta["success"]:
            for qname in QUADRANT_NAMES:
                wing = r2.wings[qname]
                if wing is None:
                    continue
                suffix = PART_SUFFIX[qname]
                part_raw_dir = os.path.join(raw_dir, species_dir, qname)
                os.makedirs(part_raw_dir, exist_ok=True)

                crop_fname = f"{stem}_{suffix}.png"
                mask_fname = f"{stem}_{suffix}_mask.png"
                cv2.imwrite(os.path.join(part_raw_dir, crop_fname), wing.crop)
                cv2.imwrite(
                    os.path.join(part_raw_dir, mask_fname),
                    wing.mask.astype(np.uint8) * 255,
                )

    # Rewrite result files with updated metadata
    per_file: Dict[int, List[dict]] = defaultdict(list)
    for idx, rmeta in enumerate(all_results_meta):
        per_file[file_indices[idx]].append(rmeta)

    for fi, rf in enumerate(result_files):
        with open(rf, "w") as f:
            for rmeta in per_file[fi]:
                f.write(json.dumps(rmeta) + "\n")

    n_success = sum(1 for r in all_results_meta if r["success"])
    log.info(f"Template feedback: {n_improved} images improved, "
             f"{n_success}/{len(all_results_meta)} total successes")
    return n_improved


# ═════════════════════════════════════════════════════════════════════════
#  Phase 3 — Compute global scale factor
# ═════════════════════════════════════════════════════════════════════════

def compute_global_scale(
    measurement_files: List[str],
    canvas_size: Tuple[int, int],
    margin: float,
    percentile: float,
) -> float:
    """90th-percentile scale from dorsal Heliconius wing bboxes."""
    all_h, all_w = [], []
    for mf in measurement_files:
        with open(mf) as f:
            for line in f:
                m = json.loads(line)
                if m.get("condition", "d") == "d":
                    all_h.append(m["norm_h"])
                    all_w.append(m["norm_w"])

    if not all_h:
        log.warning("No dorsal measurements — using all conditions")
        for mf in measurement_files:
            with open(mf) as f:
                for line in f:
                    m = json.loads(line)
                    all_h.append(m["norm_h"])
                    all_w.append(m["norm_w"])

    if not all_h:
        log.error("No measurements at all — returning scale=1.0")
        return 1.0

    canvas_w, canvas_h = canvas_size
    ref_h = float(np.percentile(all_h, percentile))
    ref_w = float(np.percentile(all_w, percentile))
    usable_w = canvas_w * margin
    usable_h = canvas_h * margin
    global_scale = min(usable_w / ref_w, usable_h / ref_h)

    log.info(
        f"Scale: {len(all_h)} dorsal wings, "
        f"P{percentile:.0f} bbox={ref_h:.1f}×{ref_w:.1f}, "
        f"global_scale={global_scale:.4f}"
    )
    return global_scale


# ═════════════════════════════════════════════════════════════════════════
#  Phase 4 — Standardise & save
# ═════════════════════════════════════════════════════════════════════════

def _standardise_one(args):
    """Load raw crop + mask, standardise, save. (ProcessPool target.)"""
    (crop_path, mask_path, img_h, img_w, global_scale,
     canvas_w, canvas_h, out_crop_path, out_mask_path) = args

    crop = cv2.imread(crop_path)
    mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if crop is None or mask_raw is None:
        return False

    mask = mask_raw > 127
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return False

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    tight_crop = crop[y1:y2, x1:x2]
    tight_mask = mask[y1:y2, x1:x2]

    norm = NORM_LONG_SIDE / max(img_h, img_w)
    px_scale = global_scale * norm

    std_crop = place_on_canvas(tight_crop, px_scale, canvas_h, canvas_w, is_mask=False)
    std_mask = place_on_canvas(tight_mask, px_scale, canvas_h, canvas_w, is_mask=True)

    os.makedirs(os.path.dirname(out_crop_path), exist_ok=True)
    os.makedirs(os.path.dirname(out_mask_path), exist_ok=True)
    cv2.imwrite(out_crop_path, std_crop)
    cv2.imwrite(out_mask_path, std_mask.astype(np.uint8) * 255)
    return True


def standardise_all(
    raw_dir: str,
    output_dir: str,
    result_files: List[str],
    global_scale: float,
    canvas_size: Tuple[int, int],
    num_workers: int = 16,
) -> int:
    canvas_w, canvas_h = canvas_size
    tasks = []

    for rf in result_files:
        with open(rf) as f:
            for line in f:
                r = json.loads(line)
                if not r["success"]:
                    continue
                species_dir = r["species_dir"]
                stem = r["stem"]
                img_h, img_w = r["image_h"], r["image_w"]

                for qname in QUADRANT_NAMES:
                    suffix = PART_SUFFIX[qname]
                    crop_fname = f"{stem}_{suffix}.png"
                    mask_fname = f"{stem}_{suffix}_mask.png"

                    raw_crop = os.path.join(raw_dir, species_dir, qname, crop_fname)
                    raw_mask = os.path.join(raw_dir, species_dir, qname, mask_fname)
                    out_crop = os.path.join(output_dir, "crops", species_dir, qname, crop_fname)
                    out_mask = os.path.join(output_dir, "masks", species_dir, qname, crop_fname)

                    if not os.path.isfile(raw_crop) or not os.path.isfile(raw_mask):
                        continue

                    tasks.append((
                        raw_crop, raw_mask, img_h, img_w, global_scale,
                        canvas_w, canvas_h, out_crop, out_mask,
                    ))

    log.info(f"Standardising {len(tasks)} wing crops with {num_workers} workers …")
    t0 = time.time()
    n_ok = 0
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        for ok in pool.map(_standardise_one, tasks, chunksize=64):
            if ok:
                n_ok += 1
    log.info(f"Standardised {n_ok}/{len(tasks)} crops in {time.time() - t0:.1f}s")
    return n_ok


# ═════════════════════════════════════════════════════════════════════════
#  Phase 5 — Metadata CSV
# ═════════════════════════════════════════════════════════════════════════

def generate_metadata_csv(
    result_files: List[str],
    census_df: pd.DataFrame,
    meta_hel: Optional[pd.DataFrame],
    output_dir: str,
    global_scale: float,
    canvas_size: Tuple[int, int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produce heliconius_wings_metadata.csv (successes) and
    segmentation_results_all.csv (everything)."""

    all_results = []
    for rf in result_files:
        with open(rf) as f:
            for line in f:
                all_results.append(json.loads(line))
    results_df = pd.DataFrame(all_results)

    # Join results ← metadata on filename (if metadata available)
    if meta_hel is not None:
        merged = results_df.merge(
            meta_hel,
            left_on="filename",
            right_on="filename",
            how="left",
            suffixes=("", "_meta"),
        )
    else:
        merged = results_df.copy()

    # Fill missing biological columns from species_dir
    merged = _fill_from_species_dir(merged)

    # ── Biological columns first ──
    bio_cols = [
        "Taxonomic_Name", "species", "subspecies", "genus",
        "Sex", "hybrid_stat", "mimic_group",
        "Locality", "Collected_by", "Date",
        "Brood", "Cross_Type", "Stage",
    ]
    seg_cols = [
        "success", "complete", "n_wings", "confidence",
        "elapsed_ms", "condition", "image_h", "image_w",
    ]
    file_cols = [
        "filename", "species_dir", "path", "stem",
    ]
    # Crop relative paths
    for qname in QUADRANT_NAMES:
        suffix = PART_SUFFIX[qname]
        col = f"crop_{qname}"
        merged[col] = merged.apply(
            lambda row, s=suffix, q=qname: os.path.join(
                "crops", row["species_dir"], q, f"{row['stem']}_{s}.png",
            ) if row["success"] else "",
            axis=1,
        )
    crop_cols = [f"crop_{q}" for q in QUADRANT_NAMES]

    extra_meta = [
        "CAMID", "X", "Image_name", "View",
        "Sample_accession", "Other_ID", "record_number",
        "file_url", "md5", "CAM_dupe",
    ]

    # Build ordered column list
    available = set(merged.columns)
    ordered = []
    for c in bio_cols + seg_cols + file_cols + crop_cols + extra_meta:
        if c in available and c not in ordered:
            ordered.append(c)
    # Remaining
    skip = set(ordered) | {"wing_bboxes", "error", "filepath",
                           "zenodo_name", "zenodo_link", "Sequence_meta",
                           "Dataset", "Store", "Unit_Type", "file_type"}
    for c in merged.columns:
        if c not in ordered and c not in skip:
            ordered.append(c)

    # Write success-only dataset CSV
    success_df = merged[merged["success"]].copy()
    dataset_csv = os.path.join(output_dir, "heliconius_wings_metadata.csv")
    success_df[[c for c in ordered if c in success_df.columns]].to_csv(
        dataset_csv, index=False,
    )
    log.info(f"Dataset CSV: {len(success_df)} rows → {dataset_csv}")

    # Write full results CSV
    full_csv = os.path.join(output_dir, "segmentation_results_all.csv")
    results_df.to_csv(full_csv, index=False)
    log.info(f"Full results CSV: {len(results_df)} rows → {full_csv}")

    return success_df, results_df


# ═════════════════════════════════════════════════════════════════════════
#  Phase 6 — HTML segmentation report
# ═════════════════════════════════════════════════════════════════════════

_CSS = """
body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 20px 40px;
       background: #fafafa; color: #222; }
h1 { border-bottom: 3px solid #2563eb; padding-bottom: 8px; }
h2 { color: #1e40af; margin-top: 40px; }
h3 { color: #374151; margin-top: 24px; }
.stats { display: flex; gap: 20px; flex-wrap: wrap; margin: 16px 0; }
.stat-card { background: white; border: 1px solid #e5e7eb; border-radius: 8px;
             padding: 16px 24px; text-align: center; min-width: 140px;
             box-shadow: 0 1px 2px rgba(0,0,0,0.05); }
.stat-card .num { font-size: 28px; font-weight: 700; color: #2563eb; }
.stat-card .label { font-size: 12px; color: #6b7280; margin-top: 4px; }
table { border-collapse: collapse; margin: 12px 0; }
th, td { padding: 6px 12px; border: 1px solid #d1d5db; text-align: left;
         font-size: 13px; }
th { background: #f3f4f6; font-weight: 600; }
.gallery-row { display: flex; align-items: center; gap: 10px; margin: 8px 0;
               background: white; border: 1px solid #e5e7eb; border-radius: 8px;
               padding: 10px; }
.gallery-row img { border-radius: 4px; }
.gallery-label { min-width: 200px; font-size: 12px; line-height: 1.4; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 10px;
         font-size: 11px; font-weight: 600; }
.badge-ok { background: #d1fae5; color: #065f46; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.chart-img { max-width: 100%; border-radius: 8px; margin: 12px 0;
             box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
.toc { columns: 3; column-gap: 24px; font-size: 13px; margin: 12px 0; }
.toc a { text-decoration: none; color: #2563eb; }
.toc a:hover { text-decoration: underline; }
.footer { margin-top: 40px; padding-top: 12px; border-top: 1px solid #e5e7eb;
          font-size: 11px; color: #9ca3af; }
"""


def generate_segmentation_html(
    result_files: List[str],
    raw_dir: str,
    output_dir: str,
    meta_hel: Optional[pd.DataFrame],
    census_df: pd.DataFrame,
    gallery_per_subspecies: int = 3,
):
    """HTML report showing segmentation examples per subspecies."""
    # Load results
    all_results = []
    for rf in result_files:
        with open(rf) as f:
            for line in f:
                all_results.append(json.loads(line))
    results_df = pd.DataFrame(all_results)

    # Merge with metadata to get subspecies (if available)
    if meta_hel is not None:
        meta_cols = [c for c in ["filename", "species", "subspecies",
                                  "Taxonomic_Name", "Sex"]
                     if c in meta_hel.columns]
        merged = results_df.merge(
            meta_hel[meta_cols], on="filename", how="left",
        )
    else:
        merged = results_df.copy()
    merged = _fill_from_species_dir(merged)
    merged["subspecies"] = merged["subspecies"].fillna("unknown")
    # Full taxon label for grouping: species + subspecies
    merged["taxon"] = merged["species"] + " ssp. " + merged["subspecies"]

    n_total = len(merged)
    n_success = int(merged["success"].sum())
    n_species = merged["species"].nunique()

    # Group by taxon
    gallery_dir = os.path.join(raw_dir, "_gallery")
    crop_dir = os.path.join(output_dir, "crops")

    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Wing Segmentation Report — Heliconius</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Wing Segmentation Report — Heliconius</h1>",
        f"<p>Generated {time.strftime('%Y-%m-%d %H:%M')}</p>",
        # Summary cards
        '<div class="stats">',
        f'<div class="stat-card"><div class="num">{n_total:,}</div><div class="label">Images Processed</div></div>',
        f'<div class="stat-card"><div class="num">{n_success:,}</div><div class="label">4/4 Successes</div></div>',
        f'<div class="stat-card"><div class="num">{100*n_success/max(n_total,1):.1f}%</div><div class="label">Success Rate</div></div>',
        f'<div class="stat-card"><div class="num">{n_species}</div><div class="label">Species</div></div>',
        '</div>',
    ]

    # Table of contents
    taxon_groups = sorted(merged.groupby("taxon"), key=lambda g: g[0])
    html_parts.append("<h2>Contents</h2><div class='toc'>")
    for taxon, grp in taxon_groups:
        safe_id = taxon.replace(" ", "_").replace(".", "")
        n = len(grp)
        n_ok = int(grp["success"].sum())
        html_parts.append(
            f'<div><a href="#{safe_id}">{taxon}</a> '
            f'<span class="badge {"badge-ok" if n_ok > 0 else "badge-fail"}">'
            f'{n_ok}/{n}</span></div>'
        )
    html_parts.append("</div>")

    # Per-taxon sections
    for taxon, grp in taxon_groups:
        safe_id = taxon.replace(" ", "_").replace(".", "")
        n = len(grp)
        n_ok = int(grp["success"].sum())
        html_parts.append(f'<h3 id="{safe_id}">{taxon} '
                          f'<span class="badge {"badge-ok" if n_ok>0 else "badge-fail"}">'
                          f'{n_ok}/{n} success</span></h3>')

        # Pick gallery examples (prefer successes)
        successes = grp[grp["success"]].head(gallery_per_subspecies)
        failures = grp[~grp["success"]].head(max(1, gallery_per_subspecies - len(successes)))
        examples = pd.concat([successes, failures]).head(gallery_per_subspecies)

        for _, row in examples.iterrows():
            stem = row["stem"]
            species_dir = row["species_dir"]
            is_ok = row["success"]

            # Try to load overlay thumbnail
            overlay_path = os.path.join(gallery_dir, f"{stem}_overlay.jpg")
            original_path = os.path.join(gallery_dir, f"{stem}_original.jpg")

            html_parts.append('<div class="gallery-row">')

            # Label
            sex = row.get("Sex", "")
            sex_str = f" | {sex}" if pd.notna(sex) and sex else ""
            badge = "badge-ok" if is_ok else "badge-fail"
            label = (
                f'{row["n_wings"]}/4 wings'
                f'{sex_str} | {row["condition"]}'
                f' | {row["elapsed_ms"]:.0f}ms'
            )
            html_parts.append(
                f'<div class="gallery-label">'
                f'<b>{row["filename"]}</b><br>'
                f'<span class="badge {badge}">{label}</span>'
                f'</div>'
            )

            # Original thumbnail
            if os.path.isfile(original_path):
                img = cv2.imread(original_path)
                if img is not None:
                    b64 = img_to_base64_jpg(img, max_width=200, quality=75)
                    html_parts.append(
                        f'<img src="data:image/jpeg;base64,{b64}" '
                        f'title="Original" style="height:100px;">'
                    )

            # Overlay thumbnail
            if os.path.isfile(overlay_path):
                img = cv2.imread(overlay_path)
                if img is not None:
                    b64 = img_to_base64_jpg(img, max_width=200, quality=75)
                    html_parts.append(
                        f'<img src="data:image/jpeg;base64,{b64}" '
                        f'title="Overlay" style="height:100px;">'
                    )

            # Standardised crops
            if is_ok:
                for qname in QUADRANT_NAMES:
                    suffix = PART_SUFFIX[qname]
                    crop_path = os.path.join(
                        crop_dir, species_dir, qname,
                        f"{stem}_{suffix}.png",
                    )
                    if os.path.isfile(crop_path):
                        img = cv2.imread(crop_path)
                        if img is not None:
                            b64 = img_to_base64_png(img, max_width=90)
                            html_parts.append(
                                f'<img src="data:image/png;base64,{b64}" '
                                f'title="{qname}" style="height:90px;">'
                            )

            html_parts.append("</div>")  # .gallery-row

    html_parts.append(
        '<div class="footer">Generated by generate_heliconius_dataset.py</div>'
        "</body></html>"
    )

    out_path = os.path.join(output_dir, "wing_segmentation_report.html")
    with open(out_path, "w") as f:
        f.write("\n".join(html_parts))
    log.info(f"Segmentation HTML report → {out_path}")


# ═════════════════════════════════════════════════════════════════════════
#  Phase 7 — HTML dataset analysis report
# ═════════════════════════════════════════════════════════════════════════

def generate_analysis_html(
    result_files: List[str],
    census_df: pd.DataFrame,
    meta_hel: Optional[pd.DataFrame],
    output_dir: str,
    global_scale: float,
    canvas_size: Tuple[int, int],
):
    """HTML report with dataset-wide statistics and biological analysis."""
    all_results = []
    for rf in result_files:
        with open(rf) as f:
            for line in f:
                all_results.append(json.loads(line))
    results_df = pd.DataFrame(all_results)

    # Merge with metadata (if available)
    if meta_hel is not None:
        meta_cols = [c for c in ["filename", "species", "subspecies", "genus",
                                  "Sex", "hybrid_stat", "mimic_group", "Locality"]
                     if c in meta_hel.columns]
        merged = results_df.merge(
            meta_hel[meta_cols], on="filename", how="left",
        )
    else:
        merged = results_df.copy()
    merged = _fill_from_species_dir(merged)
    merged["subspecies"] = merged["subspecies"].fillna("unknown")

    n_total = len(merged)
    n_success = int(merged["success"].sum())
    n_fail = n_total - n_success
    n_species = merged["species"].nunique()
    n_subspecies = merged["subspecies"].nunique()
    n_datasets_imgs = int(merged["success"].sum()) * 4  # 4 crops each

    # ── Charts ──

    def _bar_chart(series, title, xlabel, ylabel, top_n=None, figsize=(10, 5),
                   color="#3b82f6", horizontal=False):
        vc = series.value_counts()
        if top_n:
            vc = vc.head(top_n)
        fig, ax = plt.subplots(figsize=figsize)
        if horizontal:
            vc.sort_values().plot.barh(ax=ax, color=color, edgecolor="white")
            ax.set_xlabel(ylabel)
            ax.set_ylabel(xlabel)
        else:
            vc.plot.bar(ax=ax, color=color, edgecolor="white")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.tight_layout()
        return fig_to_base64(fig)

    charts = {}

    # 1. Species distribution
    charts["species_dist"] = _bar_chart(
        merged["species"], "Images per Species (all attempts)",
        "Species", "Count", top_n=20, horizontal=True,
        figsize=(10, 7),
    )

    # 2. Subspecies distribution (top 30)
    charts["subsp_dist"] = _bar_chart(
        merged["subspecies"], "Images per Subspecies (top 30)",
        "Subspecies", "Count", top_n=30, horizontal=True,
        figsize=(10, 8),
    )

    # 3. Success rate by species
    sp_stats = merged.groupby("species").agg(
        n=("success", "size"), ok=("success", "sum"),
    ).assign(rate=lambda d: 100 * d["ok"] / d["n"]).sort_values("rate")
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(sp_stats))))
    colors = ["#22c55e" if r >= 80 else "#f59e0b" if r >= 50 else "#ef4444"
              for r in sp_stats["rate"]]
    ax.barh(sp_stats.index, sp_stats["rate"], color=colors, edgecolor="white")
    for i, (idx, row) in enumerate(sp_stats.iterrows()):
        ax.text(row["rate"] + 0.5, i, f'{int(row["ok"])}/{int(row["n"])}',
                va="center", fontsize=8)
    ax.set_xlabel("Success Rate (%)")
    ax.set_xlim(0, 110)
    ax.set_title("Segmentation Success Rate by Species", fontweight="bold")
    plt.tight_layout()
    charts["success_by_species"] = fig_to_base64(fig)

    # 4. Success rate by condition
    cond_stats = merged.groupby("condition").agg(
        n=("success", "size"), ok=("success", "sum"),
    ).assign(rate=lambda d: 100 * d["ok"] / d["n"]).sort_values("rate")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    colors = ["#22c55e" if r >= 80 else "#f59e0b" if r >= 50 else "#ef4444"
              for r in cond_stats["rate"]]
    bars = ax.barh(cond_stats.index, cond_stats["rate"], color=colors)
    for bar, (_, row) in zip(bars, cond_stats.iterrows()):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{int(row["ok"])}/{int(row["n"])} ({row["rate"]:.0f}%)',
                va="center", fontsize=9)
    ax.set_xlabel("Success Rate (%)")
    ax.set_xlim(0, 115)
    ax.set_title("Success Rate by Imaging Condition", fontweight="bold")
    plt.tight_layout()
    charts["success_by_cond"] = fig_to_base64(fig)

    # 5. Processing time distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(merged["elapsed_ms"], bins=50, color="#3b82f6", edgecolor="white",
            alpha=0.85)
    mean_t = merged["elapsed_ms"].mean()
    med_t = merged["elapsed_ms"].median()
    ax.axvline(mean_t, color="red", ls="--", label=f"Mean: {mean_t:.0f} ms")
    ax.axvline(med_t, color="orange", ls="--", label=f"Median: {med_t:.0f} ms")
    ax.set_xlabel("Processing Time (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Processing Time Distribution", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    charts["timing"] = fig_to_base64(fig)

    # 6. Sex distribution
    sex_col = merged["Sex"].fillna("Unknown").str.strip()
    charts["sex_dist"] = _bar_chart(
        sex_col, "Sex Distribution",
        "Sex", "Count", figsize=(6, 4), color="#8b5cf6",
    )

    # 7. Hybrid status
    hybrid_col = merged["hybrid_stat"].fillna("Unknown").str.strip()
    charts["hybrid_dist"] = _bar_chart(
        hybrid_col, "Hybrid Status Distribution",
        "Hybrid Status", "Count", figsize=(6, 4), color="#06b6d4",
    )

    # 8. Mimic group
    mimic_col = merged["mimic_group"].fillna("Unknown").str.strip()
    charts["mimic_dist"] = _bar_chart(
        mimic_col, "Mimic Group Distribution",
        "Mimic Group", "Count", figsize=(8, 5), color="#f97316",
    )

    # 9. Wings found distribution (all attempts)
    fig, ax = plt.subplots(figsize=(6, 4))
    vc = merged["n_wings"].value_counts().sort_index()
    colors_map = {0: "#ef4444", 1: "#f97316", 2: "#f59e0b",
                  3: "#3b82f6", 4: "#22c55e"}
    ax.bar(vc.index, vc.values,
           color=[colors_map.get(x, "#6b7280") for x in vc.index],
           edgecolor="white")
    for x, y in zip(vc.index, vc.values):
        ax.text(x, y + n_total * 0.005, str(y), ha="center", fontsize=9)
    ax.set_xlabel("Wings Found")
    ax.set_ylabel("Count")
    ax.set_title("Wings Detected per Image", fontweight="bold")
    ax.set_xticks(range(5))
    plt.tight_layout()
    charts["wings_dist"] = fig_to_base64(fig)

    # 10. Top localities
    loc_col = merged["Locality"].fillna("Unknown").str.strip()
    charts["locality"] = _bar_chart(
        loc_col, "Top Localities (top 20)",
        "Locality", "Count", top_n=20, horizontal=True,
        figsize=(10, 7), color="#10b981",
    )

    # ── Failure table ──
    fail_df = merged[~merged["success"]].copy()
    fail_table_rows = []
    for _, row in fail_df.head(200).iterrows():
        err = str(row.get("error", ""))[:60]
        fail_table_rows.append(
            f'<tr><td>{row["filename"]}</td>'
            f'<td>{row["species"]}</td>'
            f'<td>{row["condition"]}</td>'
            f'<td>{row["n_wings"]}</td>'
            f'<td>{err}</td></tr>'
        )

    # ── Build HTML ──
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Dataset Analysis — Heliconius Wings</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Dataset Analysis — Heliconius Wings</h1>",
        f"<p>Generated {time.strftime('%Y-%m-%d %H:%M')}</p>",

        # Summary cards
        '<div class="stats">',
        f'<div class="stat-card"><div class="num">{n_total:,}</div><div class="label">Total Images</div></div>',
        f'<div class="stat-card"><div class="num">{n_success:,}</div><div class="label">Segmented (4/4)</div></div>',
        f'<div class="stat-card"><div class="num">{100*n_success/max(n_total,1):.1f}%</div><div class="label">Success Rate</div></div>',
        f'<div class="stat-card"><div class="num">{n_datasets_imgs:,}</div><div class="label">Wing Crops</div></div>',
        f'<div class="stat-card"><div class="num">{n_species}</div><div class="label">Species</div></div>',
        f'<div class="stat-card"><div class="num">{n_subspecies}</div><div class="label">Subspecies</div></div>',
        f'<div class="stat-card"><div class="num">{global_scale:.3f}</div><div class="label">Global Scale</div></div>',
        f'<div class="stat-card"><div class="num">{canvas_size[0]}×{canvas_size[1]}</div><div class="label">Canvas Size</div></div>',
        '</div>',

        "<h2>Species Distribution</h2>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["species_dist"]}">',

        "<h2>Subspecies Distribution</h2>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["subsp_dist"]}">',

        "<h2>Segmentation Success</h2>",
        "<h3>By Species</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["success_by_species"]}">',
        "<h3>By Imaging Condition</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["success_by_cond"]}">',
        "<h3>Wings Detected per Image</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["wings_dist"]}">',

        "<h2>Processing Time</h2>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["timing"]}">',

        "<h2>Biological Analysis</h2>",
        "<h3>Sex Distribution</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["sex_dist"]}">',
        "<h3>Hybrid Status</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["hybrid_dist"]}">',
        "<h3>Mimic Groups</h3>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["mimic_dist"]}">',

        "<h2>Geographic Distribution</h2>",
        f'<img class="chart-img" src="data:image/png;base64,{charts["locality"]}">',

        f"<h2>Failures ({n_fail:,} images)</h2>",
    ]

    if fail_table_rows:
        html_parts.append(
            "<table><tr><th>Filename</th><th>Species</th>"
            "<th>Condition</th><th>Wings</th><th>Error</th></tr>"
        )
        html_parts.extend(fail_table_rows)
        html_parts.append("</table>")
    else:
        html_parts.append("<p>No failures!</p>")

    # Dataset summary table
    html_parts.append("<h2>Dataset Summary by Species</h2>")
    sp_summary = merged.groupby("species").agg(
        total=("success", "size"),
        success=("success", "sum"),
        rate=("success", "mean"),
        mean_ms=("elapsed_ms", "mean"),
    ).sort_values("total", ascending=False)
    sp_summary["rate"] = (sp_summary["rate"] * 100).round(1)
    sp_summary["mean_ms"] = sp_summary["mean_ms"].round(0)
    html_parts.append(
        "<table><tr><th>Species</th><th>Total</th><th>Success</th>"
        "<th>Rate %</th><th>Mean ms</th></tr>"
    )
    for sp, row in sp_summary.iterrows():
        html_parts.append(
            f'<tr><td>{sp}</td><td>{int(row["total"])}</td>'
            f'<td>{int(row["success"])}</td><td>{row["rate"]}</td>'
            f'<td>{int(row["mean_ms"])}</td></tr>'
        )
    html_parts.append("</table>")

    html_parts.append(
        '<div class="footer">Generated by generate_heliconius_dataset.py</div>'
        "</body></html>"
    )

    out_path = os.path.join(output_dir, "dataset_analysis.html")
    with open(out_path, "w") as f:
        f.write("\n".join(html_parts))
    log.info(f"Analysis HTML report → {out_path}")


# ═════════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build the Heliconius_Wings training dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image-root", required=True,
                        help="Root directory containing species image folders")
    parser.add_argument("--metadata", default=None,
                        help="Path to dorsal_img_master_clean.csv (optional — "
                             "biological columns will be parsed from directory "
                             "names if not provided)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to SAM/SAM2 checkpoint (.pth/.pt)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for the dataset")
    parser.add_argument("--model-type", default="sam2_hiera_large",
                        help="SAM model type: sam2_hiera_large (recommended), "
                             "sam2_hiera_base_plus, or legacy vit_b/vit_l/vit_h")
    parser.add_argument("--genus", default="Heliconius",
                        help="Genus to filter for (directory name prefix)")
    parser.add_argument("--gpu-ids", type=str, default=None,
                        help="Comma-separated GPU device IDs (e.g. --gpu-ids 0,1,2,3). "
                             "Defaults to all available GPUs.")
    parser.add_argument("--canvas-size", type=int, default=512,
                        help="Canvas width & height for standardised crops")
    parser.add_argument("--margin", type=float, default=0.9,
                        help="Fraction of canvas the reference wing may fill")
    parser.add_argument("--percentile", type=float, default=90,
                        help="Percentile for scale reference (e.g. 90)")
    parser.add_argument("--padding", type=int, default=75,
                        help="Pixel padding around wing crops")
    parser.add_argument("--gallery-per-subspecies", type=int, default=3,
                        help="Examples per subspecies in HTML report")
    parser.add_argument("--std-workers", type=int, default=16,
                        help="CPU workers for the standardisation pass")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Keep the raw (unstandardised) crops directory")
    parser.add_argument("--no-template-feedback", action="store_true",
                        help="Skip the template feedback retry pass")
    parser.add_argument("--template-device", default=None,
                        help="GPU device for template feedback pass "
                             "(default: first GPU from --gpu-ids)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume a partial run — skip images already in "
                             "_tmp/results_gpu*.jsonl from a previous Phase 2")
    parser.add_argument("--workers-per-gpu", type=int, default=4,
                        help="Number of parallel worker processes per GPU. "
                             "SAM2 uses ~2.6 GB VRAM; set to 4-6 on 24 GB GPUs "
                             "to overlap CPU post-processing with GPU inference.")
    args = parser.parse_args()

    canvas_size = (args.canvas_size, args.canvas_size)
    output_dir = args.output_dir
    raw_dir = os.path.join(output_dir, "_raw")
    tmp_dir = os.path.join(output_dir, "_tmp")

    # Resolve GPU IDs
    if args.gpu_ids is not None:
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))
    if not gpu_ids:
        log.error("No GPUs available. Pass --gpu-ids explicitly or ensure CUDA is set up.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    # ── Set up phase timer ──────────────────────────────────────────────
    phase_names = [
        "Phase 1: Census",
        "Phase 2: Segmentation",
    ]
    if not args.no_template_feedback:
        phase_names.append("Phase 2b: Template feedback")
    phase_names += [
        "Phase 3: Scale factor",
        "Phase 4: Standardise",
        "Phase 5: Metadata CSV",
        "Phase 6: HTML report",
        "Phase 7: Analysis report",
    ]

    # ── Phase 1: Census ──────────────────────────────────────────────────
    # (timer created after census so we know n_images)
    census_t0 = time.time()
    log.info("=" * 60)
    log.info("Phase 1: Census")
    log.info("=" * 60)
    census_df, meta_hel = build_census(
        args.image_root, args.metadata, genus=args.genus,
    )
    all_paths = census_df["full_path"].tolist()
    log.info(f"Total {args.genus} images to process: {len(all_paths)}")

    timer = PhaseTimer(phase_names, n_images=len(all_paths))
    timer._pipeline_start = census_t0  # include census time
    timer._start_times["Phase 1: Census"] = census_t0
    timer.end("Phase 1: Census", extra=f"{len(all_paths)} images found")

    # ── Pre-select gallery candidates ────────────────────────────────────
    # Sample up to gallery_per_subspecies images per subspecies-folder
    if meta_hel is not None and "subspecies" in meta_hel.columns:
        merged_for_gallery = census_df.merge(
            meta_hel[["filename", "subspecies"]],
            on="filename", how="left",
        )
        merged_for_gallery["subspecies"] = merged_for_gallery["subspecies"].fillna("unknown")
    else:
        merged_for_gallery = census_df.copy()
        merged_for_gallery["subspecies"] = "unknown"
    merged_for_gallery["taxon"] = (
        merged_for_gallery["species_dir"] + "|" + merged_for_gallery["subspecies"]
    )
    gallery_paths = set()
    for _, grp in merged_for_gallery.groupby("taxon"):
        sample = grp.sample(
            n=min(args.gallery_per_subspecies, len(grp)),
            random_state=42,
        )
        gallery_paths.update(sample["full_path"].tolist())
    log.info(f"Gallery candidates: {len(gallery_paths)}")

    # ── Phase 2: Multi-GPU segmentation ──────────────────────────────────
    timer.start("Phase 2: Segmentation")

    # --resume: collect already-processed paths from previous result files
    prev_result_files = []   # result JSONL files from a prior run
    prev_measurement_files = []
    done_paths: set = set()
    if args.resume:
        import glob as _glob
        # Support both old (results_gpu*.jsonl) and new (results_w*.jsonl) naming
        prev_rf_paths = sorted(
            _glob.glob(os.path.join(tmp_dir, "results_gpu*.jsonl"))
            + _glob.glob(os.path.join(tmp_dir, "results_w*.jsonl"))
        )
        for rf in prev_rf_paths:
            try:
                with open(rf) as f:
                    for line in f:
                        r = json.loads(line)
                        done_paths.add(r["path"])
                prev_result_files.append(rf)
            except Exception as e:
                log.warning(f"Ignoring corrupt result file {rf}: {e}")
        prev_measurement_files = sorted(
            _glob.glob(os.path.join(tmp_dir, "measurements_gpu*.jsonl"))
            + _glob.glob(os.path.join(tmp_dir, "measurements_w*.jsonl"))
        )
        if done_paths:
            log.info(f"--resume: found {len(done_paths)} already-processed images "
                      f"in {len(prev_result_files)} result files — skipping them")

    remaining_paths = [p for p in all_paths if p not in done_paths]

    if not remaining_paths:
        log.info("All images already processed — skipping Phase 2 GPU work")
        # Reuse existing files
        result_files = prev_result_files
        measurement_files = prev_measurement_files
    else:
        n_gpus = min(len(gpu_ids), len(remaining_paths))
        active_gpu_ids = gpu_ids[:n_gpus]
        wpg = args.workers_per_gpu  # workers per GPU
        n_workers = n_gpus * wpg
        # Split images across ALL workers (not just GPUs)
        chunks = split_list(remaining_paths, n_workers)

        # Use a new file index offset so we don't overwrite previous results
        idx_offset = len(prev_result_files) if args.resume else 0

        # Write paths + gallery files for each worker
        paths_files = []
        gallery_files = []
        new_measurement_files = []
        new_result_files = []
        worker_gpu_map = []  # which GPU each worker uses
        for i in range(n_workers):
            fi = i + idx_offset
            gpu_idx = i // wpg  # round-robin: workers 0..wpg-1 → GPU 0, etc.
            worker_gpu_map.append(active_gpu_ids[gpu_idx])

            pf = os.path.join(tmp_dir, f"paths_w{fi}.txt")
            with open(pf, "w") as f:
                f.write("\n".join(chunks[i]))
            paths_files.append(pf)

            gf = os.path.join(tmp_dir, f"gallery_w{fi}.json")
            worker_gallery = [p for p in chunks[i] if p in gallery_paths]
            with open(gf, "w") as f:
                json.dump(worker_gallery, f)
            gallery_files.append(gf)

            new_measurement_files.append(os.path.join(tmp_dir, f"measurements_w{fi}.jsonl"))
            new_result_files.append(os.path.join(tmp_dir, f"results_w{fi}.jsonl"))

        mp.set_start_method("spawn", force=True)
        t_seg_start = time.time()

        if wpg > 1:
            log.info(f"Launching {n_workers} workers ({wpg} per GPU × {n_gpus} GPUs)")

        processes = []
        for i in range(n_workers):
            fi = i + idx_offset
            p = mp.Process(
                target=_gpu_worker,
                args=(
                    worker_gpu_map[i],
                    paths_files[i],
                    raw_dir,
                    new_measurement_files[i],
                    new_result_files[i],
                    gallery_files[i],
                    args.checkpoint,
                    args.model_type,
                    args.padding,
                    i,  # bar_position for tqdm
                ),
            )
            p.start()
            processes.append(p)
            log.info(f"  Worker {fi} → GPU {worker_gpu_map[i]} ({len(chunks[i])} images)")

        for p in processes:
            p.join()

        seg_time = time.time() - t_seg_start
        rate = len(remaining_paths) / seg_time if seg_time > 0 else 0
        log.info(f"New segmentation: {len(remaining_paths)} images at {rate:.1f} img/s")

        # Merge previous + new file lists for downstream phases
        result_files = prev_result_files + new_result_files
        measurement_files = prev_measurement_files + new_measurement_files

    timer.end("Phase 2: Segmentation",
              extra=f"{len(all_paths)} total, {len(remaining_paths)} new")

    # ── Phase 2b: Template feedback ─────────────────────────────────────
    if not args.no_template_feedback:
        timer.start("Phase 2b: Template feedback")
        tf_device = args.template_device or f"cuda:{active_gpu_ids[0]}"
        n_improved = run_template_feedback(
            result_files, raw_dir,
            checkpoint=args.checkpoint,
            model_type=args.model_type,
            device=tf_device,
            padding=args.padding,
        )
        timer.end("Phase 2b: Template feedback",
                   extra=f"{n_improved} images improved")
    else:
        log.info("Skipping template feedback pass (--no-template-feedback)")

    # ── Phase 3: Compute scale factor ────────────────────────────────────
    timer.start("Phase 3: Scale factor")
    global_scale = compute_global_scale(
        measurement_files, canvas_size, args.margin, args.percentile,
    )

    # Save scale metadata
    scale_info = {
        "global_scale": global_scale,
        "canvas_size": list(canvas_size),
        "margin": args.margin,
        "percentile": args.percentile,
        "norm_long_side": NORM_LONG_SIDE,
        "reference_genus": "Heliconius",
    }
    with open(os.path.join(output_dir, "scale_info.json"), "w") as f:
        json.dump(scale_info, f, indent=2)
    timer.end("Phase 3: Scale factor")

    # ── Phase 4: Standardise & save ──────────────────────────────────────
    timer.start("Phase 4: Standardise")
    n_crops = standardise_all(
        raw_dir, output_dir, result_files,
        global_scale, canvas_size, args.std_workers,
    )
    timer.end("Phase 4: Standardise", extra=f"{n_crops} crops")

    # ── Phase 5: Metadata CSV ────────────────────────────────────────────
    timer.start("Phase 5: Metadata CSV")
    success_df, results_df = generate_metadata_csv(
        result_files, census_df, meta_hel,
        output_dir, global_scale, canvas_size,
    )
    timer.end("Phase 5: Metadata CSV", extra=f"{len(success_df)} successes")

    # ── Phase 6: HTML segmentation report ────────────────────────────────
    timer.start("Phase 6: HTML report")
    generate_segmentation_html(
        result_files, raw_dir, output_dir, meta_hel, census_df,
        args.gallery_per_subspecies,
    )
    timer.end("Phase 6: HTML report")

    # ── Phase 7: HTML analysis report ────────────────────────────────────
    timer.start("Phase 7: Analysis report")
    generate_analysis_html(
        result_files, census_df, meta_hel,
        output_dir, global_scale, canvas_size,
    )
    timer.end("Phase 7: Analysis report")

    # ── Cleanup ──────────────────────────────────────────────────────────
    if not args.keep_raw:
        log.info("Cleaning up raw crops directory …")
        import shutil
        # Keep the gallery thumbnails
        gallery_keep = os.path.join(raw_dir, "_gallery")
        if os.path.isdir(gallery_keep):
            gallery_dest = os.path.join(output_dir, "_gallery")
            if os.path.exists(gallery_dest):
                shutil.rmtree(gallery_dest)
            shutil.move(gallery_keep, gallery_dest)
        shutil.rmtree(raw_dir, ignore_errors=True)
        log.info("Raw crops removed (gallery preserved)")
    else:
        log.info(f"Raw crops kept at {raw_dir}")

    # ── Summary ──────────────────────────────────────────────────────────
    n_total = len(results_df)
    n_success = int(results_df["success"].sum())
    log.info("=" * 60)
    log.info("DONE")
    log.info("=" * 60)
    log.info(f"  Images processed:  {n_total:,}")
    log.info(f"  Successful (>=3):  {n_success:,} ({100*n_success/n_total:.1f}%)")
    log.info(f"  Wing crops saved:  {n_crops:,}")
    log.info(f"  Global scale:      {global_scale:.4f}")
    log.info(f"  Canvas size:       {canvas_size[0]}×{canvas_size[1]}")
    log.info(f"  Output directory:  {output_dir}")
    log.info(f"  Files:")
    log.info(f"    crops/           — standardised wing crops")
    log.info(f"    masks/           — binary wing masks")
    log.info(f"    heliconius_wings_metadata.csv")
    log.info(f"    segmentation_results_all.csv")
    log.info(f"    wing_segmentation_report.html")
    log.info(f"    dataset_analysis.html")
    log.info(f"    scale_info.json")
    timer.summary()


if __name__ == "__main__":
    main()
