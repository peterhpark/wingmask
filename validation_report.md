# Validation Report: `dorsal_img_master.csv` vs `/scratch/park/data/butterflies/images`

**Date:** 2026-03-05

---

## Overall Counts

| Metric | Count |
|---|---|
| Total CSV entries | 17,748 |
| Total dorsal files on disk (`_d.*`) | 14,078 |
| CSV entries with no matching file on disk | 46 |
| Dorsal files on disk missing from CSV | 46 |

---

## Issue 1 — `filepath` folder name doesn't match `Taxonomic_Name` (46 rows)

Three taxon groups have a mismatch where the CSV's `filepath` column uses a truncated folder name (missing `" sp."`), but the actual folder on disk has the full name:

| CSV `Taxonomic_Name` | `filepath` says folder | Actual folder on disk | Affected entries |
|---|---|---|---|
| `Ithomiinae sp.` | `Ithomiinae` | `Ithomiinae sp.` | 39 files (multiple CAM IDs) |
| `Heliconius sp.` | `Heliconius` | `Heliconius sp.` | 2 files (CAM040755, CAM040930) |
| `Pteronymia sp.` | `Pteronymia` | `Pteronymia sp.` | 5 files (CAM008116, CAM008123, CAM008124, CAM008282, CAM009155) |

This is the **root cause of all 46 "missing from disk"** and **all 46 "missing from CSV"** entries — the files are all present on disk, just under the correct `sp.` folder name while the CSV `filepath` points to the wrong (truncated) path.

---

## Issue 2 — `View` column is not `"dorsal"` (524 rows)

These entries don't represent standard full-dorsal images:

| View value | Count | Description | Affected CAMIDs (examples) |
|---|---|---|---|
| `"forewing dorsal"` | ~261 | Split forewing images | CAM04xxxx series (e.g., CAM043024–CAM044520) |
| `"hindwing dorsal"` | ~261 | Split hindwing images | CAM04xxxx series (e.g., CAM043024–CAM044520) |
| `"dorsal and ventral"` | 16 | Combined dorsal+ventral shots | CAM008550, CAM050010, JM-14-101 through JM-14-142 |

---

## Issue 3 — `Image_name` missing the `_d.` suffix (3,657 rows)

The standard naming convention is `<CAMID>_d.JPG`. These entries use non-standard names:

- **No underscore before `d`:** e.g., `2991d.jpg`, `8014d.jpg` — older pattern `<number>d.jpg` (CAM002991, CAM008014, etc.)
- **No `d` at all:** e.g., `DSC_0698.jpg`, `melp_14-101.jpg`, `CAM043024_fwd.CR2` — raw camera names or split-wing entries (overlaps with Issue 2)

---

## Issue 4 — Duplicate `CAMID` entries (10,995 rows affected, ~5,497 CAMIDs)

Nearly every CAMID in the newer dataset appears twice. This is because each specimen has two file format entries:

- A `.JPG` file — e.g., `19243_19N0051_d.JPG`
- A `.CR2` raw file — e.g., `19242_19N0051_d.CR2`

Both rows share the same CAMID. This is expected behavior for the Nadeau Sheffield batch, but confirms that **`CAMID` is not a unique key** in this table.

---

## Issue 5 — `Taxonomic_Name` inconsistent with `species` + `subspecies` columns (2,089 rows)

For hybrid specimens, the `subspecies` column stores detailed cross-breed notation while `Taxonomic_Name` uses a simplified form. The two do not round-trip consistently. Main patterns:

| `Taxonomic_Name` | `subspecies` | Problem |
|---|---|---|
| `plesseni x malleti` | `malleti x plesseni` | Parent order reversed |
| `latRo x notabilis` | `(latRo x notabilis) x notabilis` | Backcross parenthesis missing in `Taxonomic_Name` |
| `plesseni x malleti` | `(malleti x plesseni) x malleti` | Backcross detail lost in `Taxonomic_Name` |

---

## Issue 6 — Disk folder `Ithomiinae sp.` has no corresponding CSV entries (39 dorsal files)

The folder `/scratch/park/data/butterflies/images/Ithomiinae sp./` contains 39 dorsal files that the CSV lists under `images/Ithomiinae/` (a non-existent path). These specimens exist in the CSV but are **effectively unreachable** via the `filepath` field — the path is broken for all 39 of them.

Affected files (sample):

```
images/Ithomiinae sp./41102_CAM036013_d.CR2
images/Ithomiinae sp./41103_CAM036013_d.JPG
images/Ithomiinae sp./41110_CAM036039_d.CR2
images/Ithomiinae sp./41111_CAM036039_d.JPG
images/Ithomiinae sp./41118_CAM036041_d.CR2
images/Ithomiinae sp./41119_CAM036041_d.JPG
... (39 files total)
```

---

## Summary of Action Items

| Priority | Issue | Recommended Action |
|---|---|---|
| **Fix** | `filepath` uses `Ithomiinae`, `Heliconius`, `Pteronymia` instead of `...sp.` (46 rows) | Update `filepath` column to append ` sp.` to those folder names |
| **Review** | 524 rows with non-dorsal `View` values (forewing/hindwing/combined) | Separate into a different table or add a filter flag |
| **Confirm** | 10,995 duplicate CAMID rows (`.CR2` + `.JPG` pairs) | Confirm intentional; document that CAMID is not a unique key |
| **Review** | 3,657 rows where `Image_name` lacks `_d.` suffix | Confirm no mislabeled ventral images slipped in (older naming convention) |
| **Review** | 2,089 hybrid rows with `Taxonomic_Name` ↔ `subspecies` inconsistency | Decide on canonical hybrid naming convention and standardize one column |
