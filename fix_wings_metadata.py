#!/usr/bin/env python3
"""fix_wings_metadata.py — Fill empty biological columns in heliconius_wings_metadata.csv.

Three fallback layers, each with cross-validation:
  1. Recover from the original (unfiltered) dorsal_img_master.csv
     → Cross-validates: species from original CSV must be consistent with species_dir
  2. Parse species_dir directory names for genus/species/subspecies
     → Deterministic from directory structure — no guessing
  3. Default genus='Heliconius', subspecies='unknown'

Usage:
    python fix_wings_metadata.py \\
        --metadata-csv  heliconius_wings_metadata.csv \\
        --original-meta dorsal_img_master.csv \\
        --output        heliconius_wings_metadata_fixed.csv
"""

import argparse
import shutil
from typing import Dict

import pandas as pd


# ── Directory name parser ────────────────────────────────────────────────

def parse_species_dir(species_dir: str) -> Dict[str, str]:
    """Parse a species directory name into genus, species, subspecies, Taxonomic_Name.

    Handles patterns like:
        Heliconius_erato                        → genus=Heliconius, sp=H. erato, subsp=unknown
        Heliconius_erato_ssp._cyrbia            → genus=Heliconius, sp=H. erato, subsp=cyrbia
        Heliconius_erato_cross_hybrid           → genus=Heliconius, sp=H. erato, subsp=cross hybrid
        Heliconius_erato_ssp._notabilis_x_lat.. → genus=Heliconius, sp=H. erato, subsp=notabilis_x_lativitta
        Heliconius_sp.                          → genus=Heliconius, sp=Heliconius sp., subsp=unknown
    """
    parts = species_dir.split("_")
    genus = parts[0] if parts else "unknown"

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


def _species_matches_dir(orig_species: str, species_dir: str) -> bool:
    """Check if species from original metadata is consistent with the disk directory.

    e.g. orig_species='Heliconius aoede', species_dir='Heliconius_aoede' → True
         orig_species='Heliconius erato', species_dir='Heliconius_aoede' → False
    """
    if pd.isna(orig_species) or pd.isna(species_dir):
        return False
    # Normalize: 'Heliconius aoede' → 'heliconius_aoede'
    normalized_species = orig_species.strip().lower().replace(" ", "_")
    normalized_dir = species_dir.strip().lower()
    # The directory may have more detail (ssp., cross_hybrid, etc.)
    # so check if the directory STARTS WITH the species name
    return normalized_dir.startswith(normalized_species)


# ── Main fix logic ───────────────────────────────────────────────────────

def fix_metadata(
    metadata_csv: str,
    original_meta_csv: str,
    output_csv: str,
):
    df = pd.read_csv(metadata_csv, low_memory=False)
    print(f"Loaded {len(df)} rows from {metadata_csv}")

    # Identify rows with empty species (the core problem)
    empty_mask = df["species"].isna()
    n_empty = int(empty_mask.sum())
    print(f"Rows with empty species: {n_empty} / {len(df)}")

    if n_empty == 0:
        print("Nothing to fix. Exiting.")
        return

    # ── Layer 1: Recover from original metadata ─────────────────────────
    bio_cols = [
        "Taxonomic_Name", "species", "subspecies", "genus",
        "Sex", "hybrid_stat", "mimic_group",
        "Locality", "Collected_by", "Date",
        "Brood", "Cross_Type", "Stage",
    ]
    id_cols = [
        "CAMID", "X", "Image_name", "View",
        "Sample_accession", "Other_ID", "record_number",
        "file_url", "md5", "CAM_dupe",
    ]
    fill_cols = bio_cols + id_cols

    orig = pd.read_csv(original_meta_csv, low_memory=False)
    orig_hel = orig[
        orig["genus"].astype(str).str.lower().str.strip() == "heliconius"
    ].copy()
    print(f"Original metadata: {len(orig_hel)} Heliconius rows")

    # Build lookup: filename → row (take first if duplicates)
    orig_lookup = orig_hel.drop_duplicates(subset="filename", keep="first").set_index("filename")

    filled_layer1 = 0
    skipped_mismatch = 0
    mismatches = []
    for idx in df.index[empty_mask]:
        fn = df.at[idx, "filename"]
        if fn not in orig_lookup.index:
            continue

        row = orig_lookup.loc[fn]
        meta_species_dir = df.at[idx, "species_dir"]

        # SAFETY CHECK: verify species from original CSV matches disk directory
        if not _species_matches_dir(row.get("species"), meta_species_dir):
            skipped_mismatch += 1
            mismatches.append({
                "filename": fn,
                "orig_species": row.get("species"),
                "species_dir": meta_species_dir,
            })
            continue

        for col in fill_cols:
            if col in row.index and col in df.columns and pd.notna(row[col]):
                df.at[idx, col] = row[col]
        filled_layer1 += 1

    still_empty = df["species"].isna()
    print(f"Layer 1 (original metadata): filled {filled_layer1} rows, "
          f"{int(still_empty.sum())} still empty")
    if skipped_mismatch:
        print(f"  WARNING: Skipped {skipped_mismatch} rows due to species/directory mismatch!")
        for m in mismatches[:10]:
            print(f"    {m['filename']}: orig='{m['orig_species']}' vs dir='{m['species_dir']}'")

    # ── Layer 2: Parse species_dir ──────────────────────────────────────
    still_empty = df["species"].isna()
    filled_layer2 = 0
    for idx in df.index[still_empty]:
        sp_dir = df.at[idx, "species_dir"]
        if pd.isna(sp_dir):
            continue
        parsed = parse_species_dir(str(sp_dir))
        for col in ["genus", "species", "subspecies", "Taxonomic_Name"]:
            if col in df.columns and pd.isna(df.at[idx, col]):
                df.at[idx, col] = parsed[col]
        filled_layer2 += 1

    still_empty2 = df["species"].isna()
    print(f"Layer 2 (species_dir parsing): filled {filled_layer2} rows, "
          f"{int(still_empty2.sum())} still empty")

    # ── Layer 3: Defaults ───────────────────────────────────────────────
    n_genus_fix = int(df["genus"].isna().sum())
    n_subsp_fix = int(df["subspecies"].isna().sum())
    df["genus"] = df["genus"].fillna("Heliconius")
    df["subspecies"] = df["subspecies"].fillna("unknown")
    print(f"Layer 3 (defaults): genus={n_genus_fix}, subspecies={n_subsp_fix}")

    # ── Validation ──────────────────────────────────────────────────────
    final_empty_species = int(df["species"].isna().sum())
    final_empty_genus = int(df["genus"].isna().sum())
    print()
    print("=== Validation ===")
    print(f"  Empty species remaining: {final_empty_species}")
    print(f"  Empty genus remaining:   {final_empty_genus}")
    if final_empty_species > 0:
        print("  WARNING: Some species values could not be filled!")
        print(df[df["species"].isna()][["filename", "species_dir"]].head(10))

    # ── Save ────────────────────────────────────────────────────────────
    df.to_csv(output_csv, index=False)
    print(f"\nSaved fixed metadata to {output_csv}")

    # Summary
    print(f"\n=== Summary ===")
    print(f"  Total rows:           {len(df)}")
    print(f"  Originally empty:     {n_empty}")
    print(f"  Layer 1 (orig CSV):   {filled_layer1} (full bio + identifiers)")
    print(f"  Layer 1 mismatches:   {skipped_mismatch} (SKIPPED — safety check failed)")
    print(f"  Layer 2 (dir parse):  {filled_layer2} (genus/species/subspecies only)")
    print(f"  Remaining empty:      {final_empty_species}")


def main():
    parser = argparse.ArgumentParser(
        description="Fill empty biological columns in heliconius_wings_metadata.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--metadata-csv", default="heliconius_wings_metadata.csv",
        help="Path to the wings metadata CSV to fix",
    )
    parser.add_argument(
        "--original-meta", default="dorsal_img_master.csv",
        help="Path to the original (unfiltered) metadata CSV",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path. Defaults to overwriting the input (with backup).",
    )
    args = parser.parse_args()

    output = args.output or args.metadata_csv
    if output == args.metadata_csv:
        backup = args.metadata_csv + ".bak"
        shutil.copy2(args.metadata_csv, backup)
        print(f"Backup saved to {backup}")

    fix_metadata(args.metadata_csv, args.original_meta, output)


if __name__ == "__main__":
    main()
