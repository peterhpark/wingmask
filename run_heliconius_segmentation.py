"""
Segment all Heliconius dorsal images and save per-wing crops.

Usage:
    python run_heliconius_segmentation.py [--checkpoint PATH] [--device DEVICE]

Output structure:
    OUTPUT_ROOT/
      <species_dir>/
        <image_stem>__upper_left.png
        <image_stem>__upper_right.png
        <image_stem>__lower_left.png
        <image_stem>__lower_right.png
      segmentation_results.csv
"""

import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np

from wing_segmentation_v2 import WingSegmenter, QUADRANT_NAMES

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

IMAGE_ROOT = "/home/park/park_g_crocker/data/data/Crocker/Butterfly_dataset/Butterfly_dataset-raw"
OUTPUT_ROOT = "/home/park/park_g_crocker/data/data/Crocker/Butterfly_dataset/Heliconius-Segmented"
GENUS = "Heliconius"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def find_heliconius_dorsal_images(image_root, genus="Heliconius"):
    """Find all dorsal (*_d.*) images under Heliconius species dirs."""
    images = []
    for species_dir in sorted(os.listdir(image_root)):
        if not species_dir.startswith(genus):
            continue
        species_path = os.path.join(image_root, species_dir)
        if not os.path.isdir(species_path):
            continue
        for fname in sorted(os.listdir(species_path)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in VALID_EXTS:
                continue
            # Dorsal filter: filename ends with _d before extension
            if stem.lower().endswith("_d"):
                images.append(os.path.join(species_path, fname))
    return images


def main():
    parser = argparse.ArgumentParser(
        description="Segment Heliconius dorsal images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image-root", default=IMAGE_ROOT)
    parser.add_argument("--output-dir", default=OUTPUT_ROOT)
    parser.add_argument("--checkpoint",
                        default="/scratch/park/models/sam2.1_hiera_large.pt")
    parser.add_argument("--model-type", default="sam2_hiera_large")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--genus", default=GENUS)
    parser.add_argument("--padding", type=int, default=75,
                        help="Padding around wing crops in pixels")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip images that already have output crops")
    args = parser.parse_args()

    # Discover images
    images = find_heliconius_dorsal_images(args.image_root, args.genus)
    print(f"Found {len(images)} dorsal images across "
          f"{len(set(os.path.basename(os.path.dirname(p)) for p in images))} "
          f"{args.genus} species directories")

    if not images:
        print("No images found. Check --image-root and --genus.")
        return

    # Init segmenter
    segmenter = WingSegmenter(
        checkpoint=args.checkpoint,
        model_type=args.model_type,
        device=args.device,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "segmentation_results.csv")
    csv_cols = [
        "image_path", "species", "filename", "success", "complete",
        "n_wings", "confidence", "elapsed_ms", "condition",
        "image_h", "image_w",
    ]

    # Open CSV in append mode if resuming, else write header
    write_header = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=csv_cols)
    if write_header:
        writer.writeheader()

    n_success = 0
    n_total = 0
    t_start = time.time()

    iterator = enumerate(images, 1)
    pbar = None
    if TQDM_AVAILABLE:
        pbar = tqdm(total=len(images), desc="Segmenting", unit="img",
                    dynamic_ncols=True)

    for idx, img_path in iterator:
        species = os.path.basename(os.path.dirname(img_path))
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]

        # Skip if already processed
        if args.skip_existing:
            out_species_dir = os.path.join(args.output_dir, species)
            expected = os.path.join(out_species_dir, f"{stem}__upper_left.png")
            if os.path.exists(expected):
                if pbar:
                    pbar.update(1)
                continue

        n_total += 1

        result = segmenter.segment_image(img_path)

        if result.error:
            status = f"ERROR: {result.error}"
        else:
            status = f"{result.n_wings_found}/4 wings  {result.elapsed_ms:.0f}ms"

        if pbar:
            pbar.set_postfix_str(
                f"{n_success}/{n_total} ok | {species[:25]} | {status}",
                refresh=False,
            )
            pbar.update(1)
        else:
            elapsed_total = time.time() - t_start
            eta = elapsed_total / n_total * (len(images) - idx)
            print(f"[{idx:4d}/{len(images)}] {species[:35]:35s} | "
                  f"{fname[:40]:40s} {status}  ETA {eta:.0f}s")

        success = result.n_wings_found >= 3
        if success:
            n_success += 1

        # Save wing crops
        if result.n_wings_found > 0:
            out_species_dir = os.path.join(args.output_dir, species)
            os.makedirs(out_species_dir, exist_ok=True)
            for qname in QUADRANT_NAMES:
                wing = result.wings.get(qname)
                if wing is None:
                    continue
                # Save crop with transparent background
                crop_bgr = wing.crop
                mask = wing.mask
                # Create BGRA image with alpha from mask
                h, w = crop_bgr.shape[:2]
                bgra = np.zeros((h, w, 4), dtype=np.uint8)
                bgra[:, :, :3] = crop_bgr
                bgra[:, :, 3] = (mask * 255).astype(np.uint8)
                out_path = os.path.join(
                    out_species_dir, f"{stem}__{qname}.png"
                )
                cv2.imwrite(out_path, bgra)

        # Write CSV row
        writer.writerow({
            "image_path": img_path,
            "species": species,
            "filename": fname,
            "success": success,
            "complete": result.n_wings_found == 4,
            "n_wings": result.n_wings_found,
            "confidence": f"{result.confidence:.3f}",
            "elapsed_ms": f"{result.elapsed_ms:.0f}",
            "condition": "",
            "image_h": result.image_shape[0],
            "image_w": result.image_shape[1],
        })
        csv_file.flush()

    if pbar:
        pbar.close()
    csv_file.close()

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done: {n_success}/{n_total} successful ({100*n_success/max(n_total,1):.1f}%)")
    print(f"Total time: {elapsed:.0f}s ({elapsed/max(n_total,1):.1f}s/image)")
    print(f"Results: {csv_path}")
    print(f"Crops:   {args.output_dir}")


if __name__ == "__main__":
    main()
