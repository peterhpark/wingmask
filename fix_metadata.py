#!/usr/bin/env python3
"""
fix_metadata.py — Apply all fixes from metadata_validation_report.md
to produce a clean, deduplicated dorsal_img_master CSV.

Fixes applied (in order):
  1. Correct filepath folder-name mismatches (Pteronymia, Ithomiinae, Heliconius)
  2. Rename the trailing-space disk folder (Pseudoscada florula ssp. )
  3. Standardize file_type to match actual Image_name extension
  4. Normalize hybrid subspecies naming between Taxonomic_Name and subspecies
  5. Deduplicate rows (same CAMID + same normalized extension → keep canonical name)
  6. Rebuild filename/filepath from canonical Image_name + Taxonomic_Name
  7. Replace spaces with underscores in disk folder names and update filepath column
  8. Write dorsal_img_master_clean.csv

Usage:
    python fix_metadata.py                      # dry-run (no disk changes)
    python fix_metadata.py --apply              # apply disk rename + write clean CSV
    python fix_metadata.py --apply --one-per-id # also keep only one format per CAMID (prefer JPG)
"""

import argparse
import csv
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
CSV_INPUT = SCRIPT_DIR / "dorsal_img_master.csv"
CSV_OUTPUT = SCRIPT_DIR / "dorsal_img_master_clean.csv"
IMG_DIR = Path("/scratch/park/data/butterflies/images")

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_extension(image_name: str) -> str:
    """Return the file extension (lowercase) from an image name."""
    if "." in image_name:
        return image_name.rsplit(".", 1)[-1].lower()
    return ""


def normalize_hybrid_ssp(ssp: str) -> str:
    """Normalize hybrid subspecies to a canonical alphabetical order.

    '(malleti x plesseni) x malleti' → 'malleti x plesseni'
    'plesseni x malleti'             → 'malleti x plesseni'
    """
    if " x " not in ssp:
        return ssp
    clean = ssp.replace("(", "").replace(")", "")
    parts = sorted(set(p.strip() for p in clean.split(" x ")))
    return " x ".join(parts)


def normalize_taxonomic_name_hybrid(tn: str) -> str:
    """Normalize the hybrid portion inside a Taxonomic_Name.

    'Heliconius melpomene ssp. plesseni x malleti'
    → 'Heliconius melpomene ssp. malleti x plesseni'
    """
    if " x " not in tn or "ssp." not in tn:
        return tn
    prefix, ssp_part = tn.split("ssp.", 1)
    normalized = normalize_hybrid_ssp(ssp_part.strip())
    return f"{prefix.rstrip()} ssp. {normalized}"


def is_canonical_name(camid: str, image_name: str) -> bool:
    """Check if image_name follows the canonical {CAMID}_d.{ext} pattern."""
    base = image_name.rsplit(".", 1)[0] if "." in image_name else image_name
    return base == f"{camid}_d"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fix dorsal_img_master.csv metadata")
    parser.add_argument(
        "--apply", action="store_true",
        help="Actually rename the disk folder and write the output CSV. "
             "Without this flag, only a dry-run summary is printed.",
    )
    parser.add_argument(
        "--one-per-id", action="store_true",
        help="Keep only one format per CAMID (prefer JPG > JPEG > CR2 > TIF). "
             "Default is to keep all distinct formats.",
    )
    args = parser.parse_args()

    # ── Read input ────────────────────────────────────────────────────────
    rows = []
    with open(CSV_INPUT, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for r in reader:
            rows.append(r)
    print(f"Read {len(rows)} rows from {CSV_INPUT.name}")

    counters = Counter()

    # ── Fix 1: Correct filepath folder-name mismatches ────────────────────
    folder_replacements = {
        "images/Pteronymia/": "images/Pteronymia sp./",
        "images/Ithomiinae/": "images/Ithomiinae sp./",
        "images/Heliconius/": "images/Heliconius sp./",
    }
    for r in rows:
        fp = r["filepath"]
        for old, new in folder_replacements.items():
            if fp.startswith(old):
                r["filepath"] = fp.replace(old, new, 1)
                counters["fix1_filepath_folder"] += 1
                break

    print(f"Fix 1 — filepath folder corrections: {counters['fix1_filepath_folder']}")

    # ── Fix 2: Rename trailing-space disk folder ──────────────────────────
    bad_folder = IMG_DIR / "Pseudoscada florula ssp. "
    good_folder = IMG_DIR / "Pseudoscada florula ssp."
    if bad_folder.is_dir() and not good_folder.is_dir():
        if args.apply:
            bad_folder.rename(good_folder)
            print("Fix 2 — Renamed disk folder: 'Pseudoscada florula ssp. ' → 'Pseudoscada florula ssp.'")
        else:
            print("Fix 2 — Would rename disk folder: 'Pseudoscada florula ssp. ' → 'Pseudoscada florula ssp.' (dry-run)")
        counters["fix2_folder_rename"] = 1
    else:
        print("Fix 2 — Trailing-space folder already fixed or not found, skipping.")

    # ── Fix 3: Standardize file_type ──────────────────────────────────────
    for r in rows:
        old_ft = r["file_type"]
        new_ft = get_extension(r["Image_name"])
        if new_ft and old_ft != new_ft:
            r["file_type"] = new_ft
            counters["fix3_file_type"] += 1

    print(f"Fix 3 — file_type corrections: {counters['fix3_file_type']}")

    # ── Fix 4: Normalize hybrid subspecies naming ─────────────────────────
    # First, extract the actual disk folder from each row's filepath (after Fix 1).
    # We store this so we can rebuild filepath later without breaking disk paths.
    # Strip trailing spaces so paths match the renamed folder (Fix 2).
    for r in rows:
        fp = r["filepath"]
        if fp.startswith("images/"):
            parts = fp[len("images/"):].split("/", 1)
            r["_disk_folder"] = parts[0].rstrip() if len(parts) >= 1 else ""
        else:
            r["_disk_folder"] = ""

    for r in rows:
        # Normalize subspecies field
        old_ssp = r["subspecies"]
        new_ssp = normalize_hybrid_ssp(old_ssp)
        if old_ssp != new_ssp:
            r["subspecies"] = new_ssp
            counters["fix4_subspecies"] += 1

        # Normalize Taxonomic_Name hybrid portion
        old_tn = r["Taxonomic_Name"]
        new_tn = normalize_taxonomic_name_hybrid(old_tn)
        if old_tn != new_tn:
            r["Taxonomic_Name"] = new_tn
            counters["fix4_taxonomic_name"] += 1

    print(f"Fix 4 — subspecies field normalizations: {counters['fix4_subspecies']}")
    print(f"Fix 4 — Taxonomic_Name hybrid normalizations: {counters['fix4_taxonomic_name']}")

    # ── Fix 5: Deduplicate rows ───────────────────────────────────────────
    # Group by CAMID + normalized extension
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        cam = r["CAMID"].strip()
        ext = get_extension(r["Image_name"])
        groups[(cam, ext)].append(i)

    # Within each group, prefer the row with canonical naming (CAMID_d.ext)
    keep_indices = set()
    for (cam, ext), indices in groups.items():
        if len(indices) == 1:
            keep_indices.add(indices[0])
        else:
            # Pick the best row: prefer canonical CAMID_d.ext naming
            best = None
            for idx in indices:
                if is_canonical_name(cam, rows[idx]["Image_name"].strip()):
                    best = idx
                    break
            if best is None:
                best = indices[0]  # fallback: keep the first row
            keep_indices.add(best)
            counters["fix5_dedup_dropped"] += len(indices) - 1

    rows = [r for i, r in enumerate(rows) if i in keep_indices]
    print(f"Fix 5 — Duplicate rows dropped (same CAMID + extension): {counters['fix5_dedup_dropped']}")
    print(f"         Remaining rows: {len(rows)}")

    # ── Fix 5b (optional): Keep only one format per CAMID ─────────────────
    if args.one_per_id:
        priority = {"jpg": 1, "jpeg": 2, "cr2": 3, "tif": 4}
        rows.sort(key=lambda r: priority.get(get_extension(r["Image_name"]), 99))

        seen = set()
        deduped = []
        for r in rows:
            cam = r["CAMID"].strip()
            if cam not in seen:
                seen.add(cam)
                deduped.append(r)
            else:
                counters["fix5b_format_dedup"] += 1
        rows = deduped
        print(f"Fix 5b — Extra format rows dropped (--one-per-id): {counters['fix5b_format_dedup']}")
        print(f"          Remaining rows: {len(rows)}")

    # ── Fix 6: Rebuild filename and filepath from canonical fields ────────
    # Use the _disk_folder (extracted before hybrid normalization) so that
    # filepath always points to the real folder on disk, even when
    # Taxonomic_Name was reordered for hybrid consistency.
    for r in rows:
        cam = r["CAMID"].strip()
        x = r["X"].strip()
        img = r["Image_name"].strip()
        disk_folder = r.get("_disk_folder", r["Taxonomic_Name"].strip())

        expected_filename = f"{x}_{img}"
        expected_filepath = f"images/{disk_folder}/{expected_filename}"

        if r["filename"] != expected_filename:
            r["filename"] = expected_filename
            counters["fix6_filename"] += 1

        if r["filepath"] != expected_filepath:
            r["filepath"] = expected_filepath
            counters["fix6_filepath"] += 1

    print(f"Fix 6 — filename rebuilt: {counters['fix6_filename']}")
    print(f"Fix 6 — filepath rebuilt: {counters['fix6_filepath']}")

    # Remove internal helper field before writing
    for r in rows:
        r.pop("_disk_folder", None)

    # ── Fix 7: Replace spaces with underscores in disk folder names ───────
    # Collect all unique folder names from the filepath column (the middle
    # segment of  images/<folder>/<filename>).
    old_to_new_folder = {}
    for r in rows:
        fp = r["filepath"]
        if fp.startswith("images/"):
            folder = fp[len("images/"):].split("/", 1)[0]
            if " " in folder:
                old_to_new_folder[folder] = folder.replace(" ", "_")

    # Rename disk folders (idempotent: skip if new name already exists).
    for old_name, new_name in sorted(old_to_new_folder.items()):
        old_path = IMG_DIR / old_name
        new_path = IMG_DIR / new_name
        if old_path.is_dir() and not new_path.is_dir():
            if args.apply:
                old_path.rename(new_path)
            counters["fix7_folders_renamed"] += 1
        elif new_path.is_dir():
            pass  # already renamed
        elif not old_path.is_dir():
            pass  # old path gone; may have been renamed in a previous run

    # Update filepath in every row to use the underscored folder name.
    for r in rows:
        fp = r["filepath"]
        if fp.startswith("images/"):
            rest = fp[len("images/"):]
            folder, sep, tail = rest.partition("/")
            if folder in old_to_new_folder:
                r["filepath"] = f"images/{old_to_new_folder[folder]}{sep}{tail}"
                counters["fix7_filepath_updated"] += 1

    action = "Renamed" if args.apply else "Would rename"
    print(f"Fix 7 — {action} {counters['fix7_folders_renamed']} disk folders (spaces → underscores)")
    print(f"Fix 7 — filepath entries updated: {counters['fix7_filepath_updated']}")

    # ── Validation pass ───────────────────────────────────────────────────
    missing = 0
    for r in rows:
        fp = r["filepath"]
        if fp.startswith("images/"):
            rel = fp[len("images/"):]
        else:
            rel = fp
        full = IMG_DIR / rel
        if not full.is_file():
            missing += 1
            if missing <= 5:
                print(f"  WARN: file not on disk: {full}")
    print(f"\nValidation — CSV rows whose file is missing on disk: {missing}")

    dup_cam = Counter(r["CAMID"].strip() for r in rows)
    multi = sum(1 for v in dup_cam.values() if v > 1)
    print(f"Validation — CAMIDs still with >1 row: {multi}")
    print(f"Validation — Total rows in output: {len(rows)}")

    # ── Write output ──────────────────────────────────────────────────────
    if args.apply:
        with open(CSV_OUTPUT, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {CSV_OUTPUT.name}")
    else:
        print(f"\nDry-run complete. Use --apply to write {CSV_OUTPUT.name} and rename disk folders.")


if __name__ == "__main__":
    main()
