#!/usr/bin/env python3
"""generate_wing_composites.py — Generate wing composite images for Heliconius species.

For each species in the phylogeny, selects up to 10 specimens and creates:
  1. Individual wing crops (saved as PNG; use --remove-background for transparency)
  2. A composite image stitching the 4 wings together

Output structure:
  <output_dir>/
    Heliconius_erato/
      <stem>_composite.png
      <stem>_upper-left.png
      <stem>_upper-right.png
      <stem>_lower-left.png
      <stem>_lower-right.png
      ...

Usage:
    python generate_wing_composites.py                     # all species, 10 per species
    python generate_wing_composites.py --species erato     # specific species
    python generate_wing_composites.py --resample erato    # resample only erato
    python generate_wing_composites.py -n 5                # 5 per species
    python generate_wing_composites.py --seed 42           # reproducible
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image


# ── Paths ────────────────────────────────────────────────────────────────
CROPS_ROOT = Path("/scratch/park/data/Heliconius_Wings/crops")
CSV_PATH = Path("/g/crocker/Park/code/WingMask/heliconius_wings_metadata_fixed.csv")
DEFAULT_OUTPUT = Path("/scratch/park/data/Heliconius_Wings/composites")

PART_NAMES = ["upper_left", "upper_right", "lower_left", "lower_right"]
PART_SUFFIX = {
    "upper_left": "upper-left",
    "upper_right": "upper-right",
    "lower_left": "lower-left",
    "lower_right": "lower-right",
}

# Species in the phylogeny
PHYLO_SPECIES = [
    "aoede", "doris", "erato", "charithonia", "sara", "demeter",
    "sapho", "eleuchia", "hecuba", "ricini", "antiochus", "xanthodes",
    "wallacei", "burneyi", "xanthocles", "clysonymus", "telesiphe",
    "hierax", "numata", "ethilla", "hecale", "ismenius", "atthis",
    "hecalesia", "elevatus", "melpomene", "cydno", "timareta",
    "heurippa", "pachinus",
]


# ── Background removal ──────────────────────────────────────────────────

def remove_black_bg(img: Image.Image, threshold: int = 15) -> Image.Image:
    """Convert near-black pixels to transparent."""
    img = img.convert("RGBA")
    arr = np.array(img)
    black_mask = (
        (arr[:, :, 0] < threshold)
        & (arr[:, :, 1] < threshold)
        & (arr[:, :, 2] < threshold)
    )
    arr[black_mask] = [0, 0, 0, 0]
    return Image.fromarray(arr)


# ── Composite creation ──────────────────────────────────────────────────

def _content_bbox(img: Image.Image) -> tuple[int, int, int, int]:
    """Return the bounding box of non-transparent content in an RGBA image."""
    alpha = np.array(img)[:, :, 3]
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)
    if not rows.any():
        return (0, 0, img.width, img.height)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    return (int(x0), int(y0), int(x1 + 1), int(y1 + 1))


def make_composite(
    crops: dict[str, Image.Image],
    canvas_size: int = 512,
    gap_lr: int = 0,
    gap_tb: int = 0,
    remove_bg: bool = False,
) -> Image.Image:
    """Stitch 4 wing crops into a composite.

    If *remove_bg* is True, black background is removed and wings are cropped
    to content bounding boxes, producing a transparent-background composite.
    Otherwise, raw crops are placed in a simple 2x2 grid (original background).

    gap_lr: horizontal gap between left and right wings (pixels).
    gap_tb: vertical gap between forewings and hindwings (pixels, default 0).
    """
    if not remove_bg:
        # Simple 2×2 grid: each wing resized to fit its quadrant
        half_w = (canvas_size - gap_lr) // 2
        half_h = (canvas_size - gap_tb) // 2
        canvas = Image.new("RGB", (canvas_size, canvas_size), (0, 0, 0))
        cx, cy = canvas_size // 2, canvas_size // 2
        glr = gap_lr // 2
        gtb = gap_tb // 2

        placements = {
            "upper_left":  (cx - glr - half_w, cy - gtb - half_h),
            "upper_right": (cx + glr, cy - gtb - half_h),
            "lower_left":  (cx - glr - half_w, cy + gtb),
            "lower_right": (cx + glr, cy + gtb),
        }
        for part in PART_NAMES:
            wing = crops[part].convert("RGB")
            wing = wing.resize((half_w, half_h), Image.LANCZOS)
            canvas.paste(wing, placements[part])
        return canvas

    # Background-removed mode: crop to content, tight layout
    half_w = (canvas_size - gap_lr) // 2
    half_h = (canvas_size - gap_tb) // 2

    trimmed = {}
    for part in PART_NAMES:
        wing = remove_black_bg(crops[part])
        bbox = _content_bbox(wing)
        wing = wing.crop(bbox)
        w, h = wing.size
        scale = min(half_w / w, half_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        wing = wing.resize((new_w, new_h), Image.LANCZOS)
        trimmed[part] = wing

    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    cx, cy = canvas_size // 2, canvas_size // 2
    glr = gap_lr // 2
    gtb = gap_tb // 2

    # upper_left: right-align and bottom-align to centre
    w, h = trimmed["upper_left"].size
    canvas.paste(trimmed["upper_left"], (cx - glr - w, cy - gtb - h), trimmed["upper_left"])

    # upper_right: left-align and bottom-align to centre
    w, h = trimmed["upper_right"].size
    canvas.paste(trimmed["upper_right"], (cx + glr, cy - gtb - h), trimmed["upper_right"])

    # lower_left: right-align and top-align to centre
    w, h = trimmed["lower_left"].size
    canvas.paste(trimmed["lower_left"], (cx - glr - w, cy + gtb), trimmed["lower_left"])

    # lower_right: left-align and top-align to centre
    w, h = trimmed["lower_right"].size
    canvas.paste(trimmed["lower_right"], (cx + glr, cy + gtb), trimmed["lower_right"])

    return canvas


def process_specimen(
    row: pd.Series,
    output_dir: Path,
    canvas_size: int = 512,
    gap_lr: int = 0,
    gap_tb: int = 0,
    remove_bg: bool = False,
) -> bool:
    """Process a single specimen: save individual wings and composite.

    Returns True on success, False if any crop is missing.
    """
    species_dir = row["species_dir"]
    stem = row["stem"]
    out_species = output_dir / species_dir
    out_species.mkdir(parents=True, exist_ok=True)

    crops = {}
    for part in PART_NAMES:
        suffix = PART_SUFFIX[part]
        fname = f"{stem}_{suffix}.png"
        fpath = CROPS_ROOT / species_dir / part / fname
        if not fpath.exists():
            return False
        try:
            img = Image.open(fpath)
        except Exception:
            return False
        crops[part] = img

    # Save individual wings
    for part in PART_NAMES:
        suffix = PART_SUFFIX[part]
        if remove_bg:
            wing = remove_black_bg(crops[part])
        else:
            wing = crops[part]
        wing.save(out_species / f"{stem}_{suffix}.png")

    # Save composite
    composite = make_composite(
        crops, canvas_size=canvas_size, gap_lr=gap_lr, gap_tb=gap_tb,
        remove_bg=remove_bg,
    )
    composite.save(out_species / f"{stem}_composite.png")

    return True


# ── Main ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate wing composite images for Heliconius species.",
    )
    parser.add_argument(
        "--species", nargs="+", metavar="SP",
        help="Only process these species (short names, e.g. 'erato melpomene').",
    )
    parser.add_argument(
        "--resample", nargs="+", metavar="SP",
        help="Resample (re-pick random specimens) for these species only.",
    )
    parser.add_argument(
        "--resample-all", action="store_true",
        help="Resample all species.",
    )
    parser.add_argument(
        "-n", "--samples-per-species", type=int, default=10,
        help="Max specimens per species (default: 10).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="RNG seed for reproducible sampling.",
    )
    parser.add_argument(
        "--canvas-size", type=int, default=512,
        help="Composite canvas size in pixels (default: 512).",
    )
    parser.add_argument(
        "--gap-lr", type=int, default=0,
        help="Horizontal gap between left/right wings in pixels (default: 0).",
    )
    parser.add_argument(
        "--gap-tb", type=int, default=0,
        help="Vertical gap between forewings/hindwings in pixels (default: 0).",
    )
    parser.add_argument(
        "--remove-background", action="store_true",
        help="Remove black background (make transparent). Default keeps original background.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help=f"Output directory (default: {DEFAULT_OUTPUT}).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output) if args.output else DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # Load metadata
    df = pd.read_csv(CSV_PATH)
    df = df[df["hybrid_stat"] != "hybrid"]
    df = df[~df["species"].isin(["Heliconius sp.", "Heliconius hybrid"])]
    df = df[df["success"] == True]
    df = df[df["n_wings"] == 4]

    # Determine which species to process
    if args.species:
        target_epithets = {s.lower().strip() for s in args.species}
    else:
        target_epithets = {s.lower() for s in PHYLO_SPECIES}

    # Determine which species to resample
    resample_epithets = set()
    if args.resample_all:
        resample_epithets = target_epithets.copy()
    elif args.resample:
        resample_epithets = {s.lower().strip() for s in args.resample}

    n = args.samples_per_species
    total_ok = 0
    total_fail = 0

    for epithet in sorted(target_epithets):
        full_name = f"Heliconius {epithet}"
        sp_df = df[df["species"] == full_name]
        if len(sp_df) == 0:
            print(f"  skip {full_name}: no data")
            continue

        # Prefer non-duplicates if enough are available
        non_dupe = sp_df[sp_df["CAM_dupe"] == False]
        pool = non_dupe if len(non_dupe) >= 3 else sp_df

        # Select specimens
        should_resample = epithet in resample_epithets
        if should_resample or args.seed is not None:
            # Random sample
            k = min(n, len(pool))
            indices = rng.choice(len(pool), size=k, replace=False)
            selected = pool.iloc[indices]
        else:
            # Deterministic: sort by stem, take first n
            selected = pool.sort_values("stem").head(n)

        ok = 0
        fail = 0
        for _, row in selected.iterrows():
            if process_specimen(row, output_dir, args.canvas_size, args.gap_lr, args.gap_tb, args.remove_background):
                ok += 1
            else:
                fail += 1

        status = f"  {full_name}: {ok} composites"
        if fail:
            status += f" ({fail} failed)"
        if should_resample:
            status += " [resampled]"
        print(status)
        total_ok += ok
        total_fail += fail

    print(f"\nDone: {total_ok} composites saved to {output_dir}")
    if total_fail:
        print(f"  ({total_fail} specimens had missing crops)")


if __name__ == "__main__":
    main()
