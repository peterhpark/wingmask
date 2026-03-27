# Metadata Validation Report

**CSV File:** `dorsal_img_master.csv`
**Image Directory:** `/scratch/park/data/butterflies/images`
**Date:** 2026-03-05

---

## 1. Summary Statistics

| Metric | Value |
|--------|-------|
| Total CSV rows | 17,748 |
| Total dorsal images on disk (`*_d.*`) | 14,014 |
| Unique CAMIDs in CSV | 11,746 |
| CAMIDs with multiple rows | 4,993 |
| Unique taxa (Taxonomic_Name) in CSV | 357 |
| Total species folders on disk | 357 |

### View Field Distribution

| View Value | Row Count |
|------------|-----------|
| `dorsal` | 17,224 |
| `dorsal and ventral` | 18 |
| `forewing dorsal` | 252 |
| `hindwing dorsal` | 254 |

### File Format Distribution

| `file_type` field | Count | Actual `Image_name` extensions |
|-------------------|-------|-------------------------------|
| `jpg` | 12,745 | `.JPG` (10,150), `.jpg` (1,137), `.jpeg` (241), other (1,217) |
| `raw` | 4,968 | `.CR2` (4,968) |
| `tif` | 35 | `.tif` (35) |

---

## 2. Issues Found

### 2.1 Folder Name vs Filepath Mismatch (46 CSV rows / 47 mismatches)

The CSV `filepath` column references folder names that **differ from the `Taxonomic_Name`** field. This affects 47 rows across three taxa. The CSV encodes the folder path as `images/<FolderName>/...` but the actual folder name on disk uses a different convention from `Taxonomic_Name`:

| Taxonomic_Name (CSV) | Folder in filepath (CSV) | Disk Folder | Files Affected |
|-|-|-|-|
| `Pteronymia sp.` | `Pteronymia` | `Pteronymia sp.` | 5 |
| `Ithomiinae sp.` | `Ithomiinae` | `Ithomiinae sp.` | 40 |
| `Heliconius sp.` | `Heliconius` | `Heliconius sp.` | 2 |

**Root cause:** The `filepath` column records the folder as just the genus/subfamily name (e.g., `Pteronymia`), but the actual disk folder includes `sp.` suffix (e.g., `Pteronymia sp.`). The `Taxonomic_Name` column is correct (matches the disk folder), but `filepath` is wrong.

**Result:** These 46 files are flagged as "CSV files not found on disk" because the filepath points to a non-existent folder. The files **do exist** on disk under the `sp.` folder variant.

### 2.2 CSV Taxonomic_Name Folder Not Found on Disk (1 taxon)

| Taxonomic_Name in CSV | Closest Disk Folder | Issue |
|-|-|-|
| `Pseudoscada florula ssp.` | `Pseudoscada florula ssp. ` (trailing space) | Trailing space in disk folder name |

The disk folder has a **trailing space** character in its name. The CSV does not include this trailing space, so the path lookup fails.

### 2.3 `file_type` vs `Image_name` Extension Inconsistency (7,562 rows)

The `file_type` column does not match the actual file extension in `Image_name`:

| Pattern | Count | Description |
|---------|-------|-------------|
| `file_type=raw`, extension=`.CR2` | 4,968 | `file_type` says `raw` but actual format is Canon CR2 |
| `file_type=jpg`, extension=`.JPG` | 1,186 | Case mismatch: `jpg` vs `.JPG` |
| `file_type=jpg`, extension=`.jpg` | 1,132 | Match (false positive in initial check, actually consistent) |
| `file_type=jpg`, extension=`.jpeg` | 241 | Extension variant: `jpg` vs `.jpeg` |
| `file_type=tif`, extension=`.tif` | 35 | Match when case-insensitive |

**Primary issue:** 4,968 rows have `file_type=raw` but the actual file extension is `.CR2`. The `file_type` field uses a generic label rather than the specific format.

### 2.4 Image_name Naming Convention Inconsistencies (3,734 rows)

The expected naming convention is `{CAMID}_d.{ext}`, but 3,734 rows deviate:

| Pattern | Count | Example |
|---------|-------|---------|
| Legacy short name (no `CAM` prefix, no underscore before `d`) | 3,026 | CAMID=`CAM002991`, Image_name=`2991d.jpg` |
| Uppercase `_D` instead of `_d` | ~10 | `8520_D.jpg`, `8523_D.jpg` |
| Embedded taxonomic info | ~140 | `9156_H_m_plesseni_D.JPG.jpg` |
| Completely non-standard | ~18 | `DSC_0698.jpg`, `hecuba 8550.jpg`, `8624-UP.jpg` |
| Double extension | ~10 | `9156_H_m_plesseni_D.JPG.jpg` |

### 2.5 Duplicate CAMIDs — Multiple Rows per Specimen (4,993 CAMIDs)

Many CAMIDs appear in multiple rows because the same specimen was photographed in multiple formats or with multiple naming conventions:

| Rows per CAMID | Number of CAMIDs |
|----------------|-----------------|
| 2 | 4,131 |
| 3 | 730 |
| 4 | 127 |
| 5 | 2 |
| 6 | 1 |
| 8 | 1 |
| 11 | 1 |

**Common patterns for duplicates:**
- **JPG + CR2 pair** (most 2-row cases): Same image in JPEG and RAW format
- **3 rows**: Typically legacy name (`2991d.jpg`) + standard name (`CAM002991_d.JPG`) + RAW (`CAM002991_d.CR2`)
- **Non-standard entries** mixed with standard ones (e.g., `DSC_0698.jpg` alongside `CAM008523_d.JPG`)

Example:
```
CAM008520 (3 rows):
  9402_CAM008520_d.JPG   (standard)
  25285_8520d.jpg         (legacy short name)
  26055_8520_D.jpg        (uppercase D variant)
```

### 2.6 Hybrid Subspecies Naming Order Mismatch (2,089 rows)

The `Taxonomic_Name` and `subspecies` fields use **different ordering** for hybrid crosses:

| Taxonomic_Name | subspecies field | Issue |
|---|---|---|
| `H. melpomene ssp. plesseni x malleti` | `malleti x plesseni` | Cross order reversed |
| `H. erato ssp. latRo x notabilis` | `(latRo x notabilis) x notabilis` | Backcross notation differs |

While both convey the same biological meaning (hybrid crosses are bidirectional), this inconsistency complicates programmatic matching between these fields.

### 2.7 Disk Folders with Dorsal Images Not Referenced in CSV (1 folder)

| Folder | Issue |
|--------|-------|
| `Ithomiinae sp.` | The CSV references `images/Ithomiinae/...` but the disk folder is `Ithomiinae sp.` — same root cause as Issue 2.1 |

---

## 3. Comparison: CSV vs Disk

### 3.1 CSV Rows Pointing to Non-Existent Disk Files: **46**

All 46 are caused by the folder-name mismatch described in Issue 2.1 (the files exist under the `sp.` variant folder):

- 5 in `Pteronymia` → should be `Pteronymia sp.`
- 39 in `Ithomiinae` → should be `Ithomiinae sp.`
- 2 in `Heliconius` → should be `Heliconius sp.`

### 3.2 Dorsal Images on Disk Missing from CSV: **46**

These are the **exact same 46 files** — they exist on disk under the correct `sp.` folder, but the CSV filepath uses the wrong folder name, so they appear as "missing" from both directions. There are **no truly unaccounted dorsal images on disk**.

### 3.3 Net Assessment

After correcting the folder name mismatch in the 46 `filepath` entries:
- **Every CSV row maps to an existing file on disk** ✓
- **Every dorsal image on disk is accounted for in the CSV** ✓

---

## 4. Suggestions for Fixes

### Fix 1: Correct the 46 `filepath` entries with wrong folder names

Update `filepath` from `images/Pteronymia/...` → `images/Pteronymia sp./...`, `images/Ithomiinae/...` → `images/Ithomiinae sp./...`, and `images/Heliconius/...` → `images/Heliconius sp./...`.

```python
import pandas as pd

df = pd.read_csv("dorsal_img_master.csv")

# Fix folder name in filepath
replacements = {
    "images/Pteronymia/": "images/Pteronymia sp./",
    "images/Ithomiinae/": "images/Ithomiinae sp./",
    "images/Heliconius/": "images/Heliconius sp./",
}
for old, new in replacements.items():
    df["filepath"] = df["filepath"].str.replace(old, new, regex=False)
```

### Fix 2: Rename the `Pseudoscada florula ssp. ` disk folder (trailing space)

```bash
mv "/scratch/park/data/butterflies/images/Pseudoscada florula ssp. " \
   "/scratch/park/data/butterflies/images/Pseudoscada florula ssp."
```

### Fix 3: Standardize `file_type` to match actual file extensions

Replace the generic `raw` with `CR2`, and normalize `jpg` casing:

```python
# Map file_type to actual extension from Image_name
df["file_type"] = df["Image_name"].str.rsplit(".", n=1).str[-1].str.lower()
# Result: cr2, jpg, jpeg, tif
```

### Fix 4: Standardize `Image_name` to canonical `{CAMID}_d.{ext}` format

For the 3,734 rows with non-standard names, rename files on disk and update CSV:

```python
import os

def canonical_image_name(row):
    ext = row["Image_name"].rsplit(".", 1)[-1]
    return f"{row['CAMID']}_d.{ext}"

# Only update rows where the name doesn't match the canonical form
mask = df["Image_name"] != df.apply(canonical_image_name, axis=1)
# For each affected row, rename the file on disk, then update Image_name, filename, filepath
```

> **Caution:** Before renaming files, verify each file exists at the old path to avoid data loss. Back up first.

### Fix 5: Deduplicate multi-format rows into one row per specimen

For the 4,993 CAMIDs with multiple rows, decide on a primary format (e.g., prefer JPG over CR2 for downstream image processing, or keep CR2 for maximum quality):

**Option A — Keep all formats, add a `format` column:**
```python
# Already effectively done via file_type; just ensure one canonical row per CAMID+format combo
df = df.drop_duplicates(subset=["CAMID", "file_type"])
```

**Option B — Keep only one format per CAMID (e.g., JPG preferred):**
```python
format_priority = {"JPG": 1, "jpg": 2, "jpeg": 3, "CR2": 4, "tif": 5}
df["_priority"] = df["Image_name"].str.rsplit(".", n=1).str[-1].map(format_priority).fillna(99)
df = df.sort_values("_priority").drop_duplicates(subset=["CAMID"], keep="first").drop(columns=["_priority"])
```

### Fix 6: Normalize hybrid subspecies naming

Standardize the order in `Taxonomic_Name` to alphabetical (e.g., always `malleti x plesseni`) and ensure `subspecies` field matches:

```python
def normalize_hybrid_ssp(ssp):
    if " x " in ssp:
        # Remove backcross parentheses, sort cross components
        clean = ssp.replace("(", "").replace(")", "")
        parts = sorted(set(p.strip() for p in clean.split(" x ")))
        return " x ".join(parts)
    return ssp
```

### Fix 7: Produce a single clean master CSV

After applying fixes 1–6, save the unified CSV:

```python
# After all fixes
df.to_csv("dorsal_img_master_clean.csv", index=False)
```

**Recommended final column set for the clean CSV:**

| Column | Description |
|--------|-------------|
| `CAMID` | Unique specimen identifier |
| `Image_name` | Canonical filename (`{CAMID}_d.{ext}`) |
| `filename` | Full filename with X prefix (`{X}_{Image_name}`) |
| `filepath` | Relative path (`images/{Taxonomic_Name}/{filename}`) |
| `file_type` | Actual extension (lowercase: `jpg`, `cr2`, `tif`, `jpeg`) |
| `Taxonomic_Name` | Full taxonomic name matching folder name on disk |
| `genus` | Genus |
| `species` | Binomial species name |
| `subspecies` | Subspecies (normalized hybrid notation) |
| `View` | Image view type |
| All other biological/collection columns | Unchanged |

---

## 5. Priority Summary

| Priority | Issue | Affected Rows | Fix Complexity |
|----------|-------|---------------|----------------|
| **HIGH** | Filepath folder mismatch (2.1) — breaks file loading | 46 | Simple string replace |
| **HIGH** | Trailing space in `Pseudoscada` folder (2.2) | ~few | Rename folder on disk |
| **MEDIUM** | `file_type` vs actual extension (2.3) | 7,562 | Derive from `Image_name` |
| **MEDIUM** | Duplicate rows per CAMID (2.5) | 4,993 CAMIDs | Policy decision needed |
| **LOW** | Non-standard `Image_name` patterns (2.4) | 3,734 | Rename files + update CSV |
| **LOW** | Hybrid naming order (2.6) | 2,089 | Normalize subspecies field |
