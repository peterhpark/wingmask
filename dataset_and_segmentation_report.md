# Butterfly Wing Dataset & Segmentation Report

**Date:** 2026-03-05
**Dataset:** `/scratch/park/data/butterflies/images`
**Segmentation pipeline:** `wing_segmentation_v2.py` (SAM ViT-B)

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Total images | 12,780 |
| Species / subspecies | 356 |
| Genera | 92 |
| Image resolution | 5184 x 3456 px (Canon EOS 700D, 18 MP) |
| Primary format | JPG (12,504 files) |
| Other formats | CR2 raw (4,968), JPEG (241), TIFF (35) |

---

## 2. Imaging Conditions

Images are classified by filename suffix/pattern into five conditions:

| Condition | Count | % of total | Description |
|---|---|---|---|
| `d` (standard dorsal) | 11,324 | 88.6% | Standard pinned specimen, dorsal view |
| `whitestandard` | 823 | 6.4% | White background calibration |
| `cs` (CS-prefix camera) | 380 | 3.0% | Different imaging setup (CS camera IDs) |
| `hwd` (hindwing detail) | 127 | 1.0% | Close-up of hindwing |
| `fwd` (forward-facing) | 126 | 1.0% | Forward-angle photograph |

---

## 3. Species Distribution

### 3.1 Summary Statistics

| Metric | Value |
|---|---|
| Mean images per species | 35.9 |
| Median images per species | 5 |
| Max images per species | 2,159 (Heliconius sp.) |
| Species with 1 image | 70 (19.7%) |
| Species with 2–3 images | 88 (24.7%) |
| Species with 4–10 images | 78 (21.9%) |
| Species with 11–50 images | 87 (24.4%) |
| Species with 51–200 images | 23 (6.5%) |
| Species with 200+ images | 10 (2.8%) |

The distribution is heavily right-skewed: **44.4% of species have 3 or fewer images**, while the top 10 species account for **59.4% of all images**.

### 3.2 Top 20 Species by Image Count

| Rank | Species | Images |
|---|---|---|
| 1 | Heliconius sp. | 2,159 |
| 2 | Heliconius melpomene ssp. plesseni x malleti | 1,325 |
| 3 | Heliconius erato ssp. lativitta | 1,224 |
| 4 | Heliconius melpomene ssp. malleti | 720 |
| 5 | Heliconius erato ssp. cyrbia | 700 |
| 6 | Heliconius erato ssp. notabilis x lativitta | 531 |
| 7 | Heliconius erato ssp. notabilis | 288 |
| 8 | Heliconius melpomene ssp. melpomene | 232 |
| 9 | Heliconius erato | 208 |
| 10 | Heliconius sara | 207 |
| 11 | Heliconius melpomene | 193 |
| 12 | Heliconius melpomene ssp. plesseni | 169 |
| 13 | Heliconius timareta ssp. ssp.nov.P | 167 |
| 14 | Heliconius melpomene cross hybrid | 154 |
| 15 | Heliconius erato ssp. hydara | 140 |
| 16 | Taygetis cleopatra | 123 |
| 17 | Heliconius erato ssp. venus | 119 |
| 18 | Morpho helenor | 118 |
| 19 | Heliconius cydno ssp. chioneus | 118 |
| 20 | Heliconius cydno | 114 |

### 3.3 Top 20 Genera by Image Count

| Genus | Images | Species count |
|---|---|---|
| Heliconius | 10,766 | 126 |
| Taygetis | 168 | 4 |
| Morpho | 150 | 3 |
| Eunica | 148 | 8 |
| Caligo | 104 | 2 |
| Memphis | 101 | 4 |
| Ithomia | 97 | 11 |
| Pyrrhogyra | 70 | 4 |
| Temenis | 69 | 2 |
| Mechanitis | 60 | 10 |
| Greta | 56 | 7 |
| Eueides | 55 | 9 |
| Archaeoprepona | 52 | 2 |
| Hypothyris | 43 | 10 |
| Batesia | 43 | 1 |
| Colobura | 43 | 1 |
| Opsiphanes | 42 | 3 |
| Catoblepia | 42 | 2 |
| Nessaea | 38 | 1 |
| Oleria | 32 | 6 |

**Heliconius dominates** with 84.2% of all images and 126 species/subspecies. The remaining 91 genera share 15.8% of images.

### 3.4 Species Size Strata

| Stratum | # Species | # Images | % of images |
|---|---|---|---|
| Rare (1–3 images) | 158 | 278 | 2.2% |
| Small (4–10 images) | 78 | 517 | 4.0% |
| Medium (11–50 images) | 87 | 1,993 | 15.6% |
| Large (51–200 images) | 23 | 2,398 | 18.8% |
| Huge (200+ images) | 10 | 7,594 | 59.4% |

---

## 4. Segmentation Evaluation (Diverse Sample)

### 4.1 Sampling Strategy

A stratified sample of **120 images** was drawn to maximize diversity:
- **Priority condition sampling** (30 images): 7–8 images each from whitestandard, hwd, fwd, and cs conditions, spread across species
- **Stratified dorsal sampling** (71 images): Species sampled per rarity stratum (rare: 25, small: 20, medium: 15, large: 8, huge: 6), with Heliconius capped at 3 in the huge stratum
- **Genus diversity boost** (19 images): One image from each unrepresented genus

**Final sample coverage:** 109 species, 55 genera, all 5 imaging conditions.

### 4.2 Overall Results

| Metric | Value |
|---|---|
| Total images tested | 120 |
| Full success (4/4 wings) | 80 |
| Partial detection (1–3 wings) | 0 |
| Complete failure (0 wings) | 40 |
| **Success rate** | **66.7%** |
| Mean processing time | 1,122 ms |
| Median processing time | 1,102 ms |

All failures are complete (0 wings detected) — the pipeline's all-or-nothing quality gate means there are never partial results.

### 4.3 Success Rate by Imaging Condition

| Condition | Tested | Succeeded | Success Rate | Mean Time |
|---|---|---|---|---|
| whitestandard | 8 | 8 | **100.0%** | 1,536 ms |
| d (standard dorsal) | 90 | 69 | **76.7%** | 1,209 ms |
| cs (CS-prefix) | 8 | 3 | **37.5%** | 588 ms |
| hwd (hindwing detail) | 7 | 0 | **0.0%** | 659 ms |
| fwd (forward-facing) | 7 | 0 | **0.0%** | 598 ms |

Key findings:
- **White-standard images achieve perfect segmentation** — the clean background makes detection straightforward.
- **Standard dorsal** works well at 76.7% but drops from the 80% seen in the original random test.
- **CS-prefix images** struggle (37.5%) — different camera setup or lighting causes issues.
- **hwd and fwd are completely unsupported** — the pipeline assumes a dorsal pinned specimen layout and cannot handle close-ups or alternative angles.

### 4.4 Success Rate by Species Rarity Stratum

| Stratum | Tested | Succeeded | Success Rate |
|---|---|---|---|
| Rare (1–3 images) | 37 | 24 | 64.9% |
| Small (4–10 images) | 30 | 22 | 73.3% |
| Medium (11–50 images) | 31 | 18 | 58.1% |
| Large (51–200 images) | 14 | 9 | 64.3% |
| Huge (200+ images) | 8 | 7 | 87.5% |

The huge stratum (mostly Heliconius) has the highest success rate, confirming the pipeline was optimized for this genus. Medium-stratum species (11–50 images) show the lowest rate, suggesting these are diverse non-Heliconius species that the pipeline handles less well.

### 4.5 Success Rate by Genus (genera with 2+ test images)

| Genus | Tested | Succeeded | Success Rate |
|---|---|---|---|
| Caligo | 4 | 0 | 0.0% |
| Morpho | 6 | 0 | 0.0% |
| Catoblepia | 5 | 1 | 20.0% |
| Mechanitis | 2 | 1 | 50.0% |
| Eueides | 2 | 1 | 50.0% |
| Actinote | 2 | 1 | 50.0% |
| Oleria | 3 | 2 | 66.7% |
| Hypothyris | 4 | 3 | 75.0% |
| Heliconius | 40 | 33 | 82.5% |
| Pteronymia | 3 | 3 | 100.0% |
| Ithomia | 2 | 2 | 100.0% |
| Memphis | 2 | 2 | 100.0% |
| Greta | 2 | 2 | 100.0% |
| Eunica | 2 | 2 | 100.0% |

Additionally, of 41 singleton genera tested: 27 succeeded, 14 failed.

**Caligo and Morpho completely fail** — these are large-bodied butterflies with broad, differently-shaped wings that likely confuse the quadrant-based detection. Catoblepia (a related genus) also performs poorly.

### 4.6 Wings Captured per Condition

| Condition | 0 wings | 4 wings | Total |
|---|---|---|---|
| cs | 5 | 3 | 8 |
| d | 21 | 69 | 90 |
| fwd | 7 | 0 | 7 |
| hwd | 7 | 0 | 7 |
| whitestandard | 0 | 8 | 8 |
| **Total** | **40** | **80** | **120** |

---

## 5. Key Takeaways

1. **The pipeline is specialized for standard dorsal Heliconius photography.** It achieves 82.5% on Heliconius and 100% on white-standard backgrounds, but struggles with morphologically distinct genera.

2. **fwd and hwd conditions are unsupported.** These 253 images (2% of dataset) cannot be processed by the current pipeline, which assumes a 4-quadrant pinned specimen layout.

3. **CS-prefix images need investigation.** At 37.5% success, the different camera/lighting setup is causing systematic failures that may be addressable with condition-specific tuning.

4. **Large-bodied butterfly genera (Caligo, Morpho, Catoblepia) consistently fail.** Their wing shapes and body proportions differ significantly from Heliconius, likely breaking the quadrant center detection and area filters.

5. **The diverse test reveals lower performance (66.7%) than uniform random sampling (80%).** The original test over-represented well-handled Heliconius images. Stratified sampling provides a more realistic assessment of pipeline generality.

6. **No partial detections occur.** The all-or-nothing quality gate ensures clean output but means any single-quadrant failure causes the entire image to be skipped.
