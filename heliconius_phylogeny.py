#!/usr/bin/env python3
"""heliconius_phylogeny.py — Heliconius phylogeny with composite wing images.

Builds a publication-quality figure showing the consensus Heliconius phylogeny
(based on Beltrán et al. 2007, Kozak et al. 2015, Edelman et al. 2019) with
composite dorsal wing images at each tip.

Each composite is formed by stitching together the four wing crops
(upper-left, upper-right, lower-left, lower-right) for one representative
specimen per species.

Hybrids and "Heliconius sp." / "Heliconius hybrid" are excluded.
"""

import argparse
import os
import sys
from io import StringIO
from pathlib import Path
from typing import Optional, Set

from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
import pandas as pd

from Bio import Phylo


# ── Paths ────────────────────────────────────────────────────────────────
CROPS_ROOT = Path("/scratch/park/data/Heliconius_Wings/crops")
COMPOSITES_ROOT = Path("/scratch/park/data/Heliconius_Wings/composites")
CSV_PATH = Path("/g/crocker/Park/code/WingMask/heliconius_wings_metadata_fixed.csv")
OUTPUT_PATH = Path("/g/crocker/Park/code/WingMask/heliconius_phylogeny.png")

PART_NAMES = ["upper_left", "upper_right", "lower_left", "lower_right"]
PART_SUFFIX = {
    "upper_left": "upper-left",
    "upper_right": "upper-right",
    "lower_left": "lower-left",
    "lower_right": "lower-right",
}


# ── Consensus Heliconius phylogeny (Newick) ─────────────────────────────
# Topology follows the consensus from:
#   - Beltrán et al. 2007, Syst. Biol. 56(2):210–231
#   - Kozak et al. 2015, Syst. Biol. 64(3):505–524
#   - Edelman et al. 2019, Science 366(6465):594–599
#
# Major clades (from basal to derived):
#   1. aoede (basal Heliconius)
#   2. doris (sister to main radiation)
#   3. Main radiation:
#      a. erato-sara clade (erato, charithonia, sara, demeter, sapho,
#         eleuchia, hecuba, ricini, antiochus, xanthodes)
#      b. melpomene-silvaniform clade:
#         - wallacei group (wallacei, burneyi, xanthocles)
#         - clysonymus group (clysonymus, telesiphe, hierax)
#         - silvaniform clade (numata, ethilla, hecale, ismenius, atthis, hecalesia)
#         - melpomene group (elevatus, melpomene, cydno, timareta, heurippa, pachinus)
#
# Species names use underscores for Newick compatibility; we convert for display.

NEWICK = (
    "((H_aoede:6,"
    "(H_doris:5,"
    "((H_erato:3,"
    "((H_charithonia:1,(H_sara:0.5,H_demeter:0.5):0.5):1,"
    "((H_sapho:0.5,H_eleuchia:0.5):1,"
    "(H_hecuba:1,(H_ricini:0.5,(H_antiochus:0.3,H_xanthodes:0.3):0.2):0.5):0.5):0.5):1):1,"
    "((H_wallacei:2,(H_burneyi:1,H_xanthocles:1):1):1,"
    "((H_clysonymus:1,(H_telesiphe:0.5,H_hierax:0.5):0.5):1,"
    "((H_numata:2,(H_ethilla:1.5,(H_hecale:1,(H_ismenius:0.5,"
    "(H_atthis:0.3,H_hecalesia:0.3):0.2):0.5):0.5):0.5):1,"
    "(H_elevatus:2,(H_melpomene:1.5,(H_cydno:1,(H_timareta:0.5,"
    "(H_heurippa:0.3,H_pachinus:0.3):0.2):0.5):0.5):0.5):1):0.5):0.5):1):1):1):1);"
)


# ── Clade definitions for annotation bars ───────────────────────────────
CLADE_DEFS = {
    "erato-sara\nclade": {
        "members": [
            "H_erato", "H_charithonia", "H_sara", "H_demeter",
            "H_sapho", "H_eleuchia", "H_hecuba", "H_ricini",
            "H_antiochus", "H_xanthodes",
        ],
        "color": "#E07B54",
    },
    "melpomene\nclade": {
        "members": [
            "H_elevatus", "H_melpomene", "H_cydno",
            "H_timareta", "H_heurippa", "H_pachinus",
        ],
        "color": "#5B8DBE",
    },
    "silvaniform\nclade": {
        "members": [
            "H_numata", "H_ethilla", "H_hecale",
            "H_ismenius", "H_atthis", "H_hecalesia",
        ],
        "color": "#7AB648",
    },
}


# ── Wing composite ──────────────────────────────────────────────────────

def _species_subdirs(species_name: str) -> list[Path]:
    """Return subdirectories under COMPOSITES_ROOT matching a species name."""
    species_dir_prefix = species_name.replace(" ", "_")
    if not COMPOSITES_ROOT.exists():
        return []
    return sorted(
        d for d in COMPOSITES_ROOT.iterdir()
        if d.is_dir() and d.name.startswith(species_dir_prefix)
    )


def find_pregenerated_composites(species_name: str) -> list[Path]:
    """Find all pre-generated composite PNGs for a species under COMPOSITES_ROOT.

    Searches all subdirectories whose name starts with the species directory
    prefix (e.g. ``Heliconius_erato`` matches ``Heliconius_erato_ssp._cyrbia``).
    """
    composites = []
    for subdir in _species_subdirs(species_name):
        composites.extend(subdir.glob("*_composite.png"))
    return sorted(composites)


def find_pregenerated_wing_parts(species_name: str) -> list[dict[str, Path]]:
    """Find sets of individual wing-part PNGs grouped by specimen stem.

    Returns a list of dicts, each mapping part suffix to its PNG path.
    Only includes specimens where all 4 parts are present.
    """
    from collections import defaultdict
    stems: dict[str, dict[str, Path]] = defaultdict(dict)
    for subdir in _species_subdirs(species_name):
        for f in subdir.glob("*.png"):
            if f.stem.endswith("_composite"):
                continue
            for suffix in PART_SUFFIX.values():
                if f.stem.endswith(f"_{suffix}"):
                    stem_key = f.stem[: -(len(suffix) + 1)]
                    stems[stem_key][suffix] = f
                    break
    # Only keep complete sets (all 4 parts)
    complete = [
        parts for parts in stems.values()
        if len(parts) == 4
    ]
    return sorted(complete, key=lambda d: str(next(iter(d.values()))))


def load_wing_parts(parts: dict[str, Path], part_size: int = None,
                    transparent: bool = False) -> Optional[dict[str, np.ndarray]]:
    """Load 4 individual wing-part PNGs.

    If *part_size* is None, keep original resolution (for SVG / high-quality).
    If *transparent* is True, keep RGBA with transparent background;
    otherwise composite onto white (RGB).
    """
    result = {}
    for suffix, path in parts.items():
        try:
            img = Image.open(path).convert("RGBA")
            if part_size is not None:
                img = img.resize((part_size, part_size), Image.LANCZOS)
            if transparent:
                # Remove near-black pixels (background) -> transparent
                arr = np.array(img)
                black_mask = (
                    (arr[:, :, 0] < 15)
                    & (arr[:, :, 1] < 15)
                    & (arr[:, :, 2] < 15)
                )
                arr[black_mask] = [0, 0, 0, 0]
                result[suffix] = arr
            else:
                w, h = img.size
                canvas = Image.new("RGB", (w, h), (255, 255, 255))
                canvas.paste(img, (0, 0), img)
                result[suffix] = np.array(canvas)
        except Exception:
            return None
    return result


def load_composite_image(path: Path, canvas_size: int = 256) -> Optional[np.ndarray]:
    """Load a pre-generated composite PNG and render onto a white canvas."""
    try:
        img = Image.open(path).convert("RGBA")
        img = img.resize((canvas_size, canvas_size), Image.LANCZOS)
        canvas = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
        canvas.paste(img, (0, 0), img)  # alpha-composite onto white
        return np.array(canvas)
    except Exception:
        return None


def make_wing_composite_from_crops(row: pd.Series, canvas_size: int = 256) -> Optional[np.ndarray]:
    """Fallback: stitch 4 wing crops into a composite (no background removal)."""
    species_dir = row["species_dir"]
    stem = row["stem"]

    crops = {}
    for part in PART_NAMES:
        suffix = PART_SUFFIX[part]
        fname = f"{stem}_{suffix}.png"
        fpath = CROPS_ROOT / species_dir / part / fname
        if not fpath.exists():
            return None
        try:
            img = Image.open(fpath)
        except Exception:
            return None
        crops[part] = img

    half = canvas_size // 2
    canvas = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))

    placements = {
        "upper_left":  (0, 0),
        "upper_right": (half, 0),
        "lower_left":  (0, half),
        "lower_right": (half, half),
    }

    for part, (x0, y0) in placements.items():
        img = crops[part].convert("RGB")
        img = img.resize((half, half), Image.LANCZOS)
        canvas.paste(img, (x0, y0))

    return np.array(canvas)


# ── Biopython tree layout helper ────────────────────────────────────────

def get_y_positions(tree):
    """Assign y positions to all clades. Leaves get integer positions bottom-to-top."""
    terminals = tree.get_terminals()
    y_pos = {}
    for i, leaf in enumerate(terminals):
        y_pos[leaf] = i

    def calc_y(clade):
        if clade.is_terminal():
            return y_pos[clade]
        child_ys = [calc_y(c) for c in clade.clades]
        y = (min(child_ys) + max(child_ys)) / 2.0
        y_pos[clade] = y
        return y

    calc_y(tree.root)
    return y_pos


def get_x_positions(tree):
    """Assign x positions based on cumulative branch length from root."""
    x_pos = {tree.root: 0}

    def calc_x(clade):
        for child in clade.clades:
            x_pos[child] = x_pos[clade] + (child.branch_length or 0)
            calc_x(child)

    calc_x(tree.root)
    return x_pos


def place_wing_parts(ax, parts: dict[str, np.ndarray], center_xy: tuple,
                     zoom: float, species_id: str = ""):
    """Place 4 individual wing-part images as separate AnnotationBbox objects.

    Each wing part becomes its own SVG <image> element, allowing individual
    selection/manipulation in vector editors.  Parts are tiled in a 2×2 grid
    centred on *center_xy* with zero gap, using point-based offsets.
    """
    from matplotlib.offsetbox import AnnotationBbox as AB
    cx, cy = center_xy

    # Scale zoom relative to actual image size — each part occupies ~half
    # the composite footprint.  Reference size is 256 (img_display_size).
    first_arr = next(iter(parts.values()))
    actual_px = first_arr.shape[1]  # width in pixels
    part_zoom = zoom * 0.52 * (256 / actual_px) if actual_px > 0 else zoom * 0.52

    # Half-size of each rendered part in points
    half_pt = actual_px * part_zoom / 2.0

    # Offsets in points: (dx_pt, dy_pt) from centre
    offsets = {
        "upper-left":  (-half_pt,  half_pt),
        "upper-right": ( half_pt,  half_pt),
        "lower-left":  (-half_pt, -half_pt),
        "lower-right": ( half_pt, -half_pt),
    }

    for suffix, (dx_pt, dy_pt) in offsets.items():
        if suffix not in parts:
            continue
        imagebox = OffsetImage(parts[suffix], zoom=part_zoom)
        imagebox.image.axes = ax
        ab = AnnotationBbox(
            imagebox, (cx, cy),
            xybox=(dx_pt, dy_pt),
            xycoords="data",
            boxcoords="offset points",
            frameon=False,
            bboxprops=dict(edgecolor="none", lw=0, facecolor="none"),
            pad=0.0,
        )
        ab.set_clip_on(False)
        gid = f"{species_id}_{suffix}" if species_id else f"wing_{suffix}"
        ab.set_gid(gid)
        ax.add_artist(ab)


def draw_phylo_tree(ax, tree, x_pos, y_pos, horizontal=False):
    """Draw the phylogenetic tree on a matplotlib axis.

    In vertical mode (default): x = branch depth, y = species position.
    In horizontal mode: x = species position, y = branch depth (inverted, root at top).
    """
    for clade in tree.find_clades(order="level"):
        if not clade.clades:
            continue
        if horizontal:
            # x_pos = depth, y_pos = species spread
            # In horizontal mode we map: plot_x = y_pos (spread), plot_y = -x_pos (depth, root at top)
            px = -x_pos[clade]  # depth (negated so root is at top)
            child_xs = [-x_pos[c] for c in clade.clades]
            child_spreads = [y_pos[c] for c in clade.clades]
            # Horizontal line connecting children (at parent depth)
            ax.plot(
                [min(child_spreads), max(child_spreads)], [px, px],
                color="#444444", lw=1.2, solid_capstyle="round", zorder=1,
            )
            # Vertical lines down to children
            for child in clade.clades:
                cx = -x_pos[child]
                cy = y_pos[child]
                ax.plot(
                    [cy, cy], [px, cx],
                    color="#444444", lw=1.2, solid_capstyle="round", zorder=1,
                )
        else:
            x = x_pos[clade]
            y = y_pos[clade]
            child_ys = [y_pos[c] for c in clade.clades]
            # Vertical line connecting children
            ax.plot(
                [x, x], [min(child_ys), max(child_ys)],
                color="#444444", lw=1.2, solid_capstyle="round", zorder=1,
            )
            # Horizontal lines to children
            for child in clade.clades:
                cx = x_pos[child]
                cy = y_pos[child]
                ax.plot(
                    [x, cx], [cy, cy],
                    color="#444444", lw=1.2, solid_capstyle="round", zorder=1,
                )


# ── Main ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Heliconius phylogeny figure with wing images.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--resample-all", action="store_true",
        help="Randomly resample the representative image for every species.",
    )
    group.add_argument(
        "--resample", nargs="+", metavar="SPECIES",
        help=(
            "Randomly resample specific species (short names, e.g. "
            "'erato melpomene cydno').  Names are matched case-insensitively "
            "against the epithet (the part after 'Heliconius')."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="RNG seed for reproducible resampling.",
    )
    parser.add_argument(
        "--horizontal", action="store_true",
        help="Generate a horizontal layout (tree grows downward, species spread left-to-right).",
    )
    parser.add_argument(
        "--no-dashed", action="store_true",
        help="Use solid leader lines from tree tips to images instead of dashed.",
    )
    parser.add_argument(
        "--no-images", action="store_true",
        help="Omit wing images, leaving blank space (tree and labels only).",
    )
    parser.add_argument(
        "--svg", action="store_true",
        help="Save as SVG (vector) in addition to PNG.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help=f"Output path (default: {OUTPUT_PATH}).",
    )
    return parser.parse_args()


def resolve_resample_set(args, leaf_names) -> Set[str]:
    """Return the set of tree-leaf names (e.g. 'H_erato') to resample."""
    if args.resample_all:
        return set(leaf_names)
    if args.resample:
        requested = {s.lower().strip() for s in args.resample}
        matched = set()
        for ln in leaf_names:
            epithet = ln.replace("H_", "").lower()
            if epithet in requested:
                matched.add(ln)
                requested.discard(epithet)
        if requested:
            print(f"  Warning: no match for --resample names: {requested}")
        return matched
    return set()


def main():
    args = parse_args()

    # Parse tree
    tree = Phylo.read(StringIO(NEWICK), "newick")

    # Load metadata
    df = pd.read_csv(CSV_PATH)
    df = df[df["hybrid_stat"] != "hybrid"]
    df = df[~df["species"].isin(["Heliconius sp.", "Heliconius hybrid"])]
    df = df[df["success"] == True]
    df = df[df["n_wings"] == 4]

    # Map tree leaf names to full species names: H_erato -> Heliconius erato
    leaf_names = [t.name for t in tree.get_terminals()]
    name_map = {n: n.replace("H_", "Heliconius ") for n in leaf_names}

    # Determine which species to randomly resample
    resample_set = resolve_resample_set(args, leaf_names)
    if resample_set:
        epithets = sorted(n.replace("H_", "") for n in resample_set)
        print(f"  Resampling: {', '.join(epithets)}")

    # Build composites — prefer pre-generated, fall back to raw crops
    # wing_parts_map stores {tree_name: {suffix: np.ndarray}} for SVG mode
    rng = np.random.default_rng(args.seed)
    composites = {}
    wing_parts_map: dict[str, dict[str, np.ndarray]] = {}
    if not args.no_images:
        for tree_name, full_name in name_map.items():
            pregen = find_pregenerated_composites(full_name)

            if pregen:
                # Pick from pre-generated pool
                if tree_name in resample_set:
                    idx = rng.integers(len(pregen))
                else:
                    idx = 0  # deterministic: first alphabetically
                img = load_composite_image(pregen[idx])
                if img is not None:
                    composites[tree_name] = img
                    src = pregen[idx].stem
                    # Also load individual parts for SVG mode
                    if args.svg:
                        part_sets = find_pregenerated_wing_parts(full_name)
                        # Match the same specimen by stem
                        stem_key = src.replace("_composite", "")
                        for ps in part_sets:
                            first_path = next(iter(ps.values()))
                            if stem_key in first_path.stem:
                                parts = load_wing_parts(ps, transparent=True)
                                if parts:
                                    wing_parts_map[tree_name] = parts
                                break
                    print(f"  + {full_name} (composite: {src})")
                    continue
                # fall through if load failed

            # Fallback: build from raw crops
            sp_df = df[df["species"] == full_name]
            if len(sp_df) == 0:
                print(f"  No data for {full_name}")
                continue
            non_dupe = sp_df[sp_df["CAM_dupe"] == False]
            if len(non_dupe) >= 3:
                sp_df = non_dupe
            if tree_name in resample_set:
                idx = rng.integers(len(sp_df))
                row = sp_df.iloc[idx]
            else:
                sp_df = sp_df.sort_values("stem")
                row = sp_df.iloc[0]

            img = make_wing_composite_from_crops(row)
            if img is not None:
                composites[tree_name] = img
                print(f"  + {full_name} (from crops: {row['stem']})")
            else:
                print(f"  x {full_name}: crops missing")

        # Prune tree to species with composites
        present = set(composites.keys())
        to_remove = [t for t in tree.get_terminals() if t.name not in present]
        for t in to_remove:
            tree.prune(t)
            print(f"  Pruned: {t.name}")

    terminals = tree.get_terminals()
    n_leaves = len(terminals)
    print(f"\nPlotting phylogeny with {n_leaves} species")

    # Compute layout
    y_pos = get_y_positions(tree)
    x_pos = get_x_positions(tree)
    max_x = max(x_pos.values())

    # ── Figure ──────────────────────────────────────────────────────────
    horizontal = args.horizontal
    leader_style = "-" if args.no_dashed else "--"
    img_display_size = 256

    if horizontal:
        fig_width = max(n_leaves * 1.1, 12)
        fig_height = 10
        fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
        ax.set_xlim(-1, n_leaves)
        ax.axis("off")

        # Draw tree (grows downward)
        draw_phylo_tree(ax, tree, x_pos, y_pos, horizontal=True)

        # Place images and labels at tips (below the tree)
        y_img_offset = -(max_x + 0.8)
        y_label_offset = -(max_x + 0.4) if args.no_images else -(max_x + 2.2)

        for leaf in terminals:
            spread = y_pos[leaf]  # x position in horizontal mode
            tn = leaf.name
            depth = -x_pos[leaf]  # y position (negated)

            if not args.no_images:
                # Leader line from leaf tip down to image
                ax.plot(
                    [spread, spread], [depth, y_img_offset + 0.4],
                    color="#cccccc", lw=0.6, linestyle=leader_style, zorder=0,
                )

                if tn in composites:
                    zoom = 0.55 * fig.dpi / img_display_size
                    if args.svg and tn in wing_parts_map:
                        place_wing_parts(ax, wing_parts_map[tn],
                                         (spread, y_img_offset), zoom,
                                         species_id=tn)
                    else:
                        img = composites[tn]
                        pil_small = Image.fromarray(img).resize(
                            (img_display_size, img_display_size), Image.LANCZOS
                        )
                        img_small = np.array(pil_small)
                        imagebox = OffsetImage(img_small, zoom=zoom)
                        imagebox.image.axes = ax
                        ab = AnnotationBbox(
                            imagebox, (spread, y_img_offset),
                            frameon=False,
                            bboxprops=dict(edgecolor="none", lw=0, facecolor="none"),
                            pad=0.05,
                        )
                        ab.set_clip_on(False)
                        ax.add_artist(ab)

            # Species label (rotated, below image)
            display_name = name_map.get(tn, tn).replace("Heliconius ", "H. ")
            ax.text(
                spread, y_label_offset, display_name,
                fontsize=11, fontstyle="italic", va="top", ha="center",
                fontfamily="serif", rotation=45, rotation_mode="anchor",
            )

        # ── Clade annotation bars (horizontal, below labels) ───────────
        y_bar = y_label_offset - 2.0
        leaf_name_set = {t.name for t in terminals}
        for clade_name, cdef in CLADE_DEFS.items():
            members_present = [m for m in cdef["members"] if m in leaf_name_set]
            if len(members_present) < 2:
                continue
            xs = [y_pos[t] for t in terminals if t.name in members_present]
            x_min, x_max = min(xs), max(xs)
            color = cdef["color"]
            ax.plot(
                [x_min - 0.15, x_max + 0.15], [y_bar, y_bar],
                color=color, lw=3.5, solid_capstyle="round",
            )
            ax.text(
                (x_min + x_max) / 2, y_bar - 0.3,
                clade_name.replace("\n", " "),
                fontsize=11, va="top", ha="center", color=color, fontweight="bold",
            )

        ax.set_ylim(y_bar - 1.5, 1.0)

    else:
        fig_height = max(n_leaves * 0.72, 8)
        fig_width = 14
        fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
        ax.set_ylim(-1, n_leaves)
        ax.axis("off")

        # Draw tree
        draw_phylo_tree(ax, tree, x_pos, y_pos)

        # Place images and labels at tips
        x_img_offset = max_x + 0.8
        x_label_offset = max_x + 0.4 if args.no_images else max_x + 2.2

        for leaf in terminals:
            y = y_pos[leaf]
            tn = leaf.name

            if not args.no_images:
                # Leader line from leaf to image position
                lx = x_pos[leaf]
                ax.plot(
                    [lx, x_img_offset - 0.4], [y, y],
                    color="#cccccc", lw=0.6, linestyle=leader_style, zorder=0,
                )

                if tn in composites:
                    zoom = 0.55 * fig.dpi / img_display_size
                    if args.svg and tn in wing_parts_map:
                        place_wing_parts(ax, wing_parts_map[tn],
                                         (x_img_offset, y), zoom,
                                         species_id=tn)
                    else:
                        img = composites[tn]
                        pil_small = Image.fromarray(img).resize(
                            (img_display_size, img_display_size), Image.LANCZOS
                        )
                        img_small = np.array(pil_small)
                        imagebox = OffsetImage(img_small, zoom=zoom)
                        imagebox.image.axes = ax
                        ab = AnnotationBbox(
                            imagebox, (x_img_offset, y),
                            frameon=False,
                            bboxprops=dict(edgecolor="none", lw=0, facecolor="none"),
                            pad=0.05,
                        )
                        ab.set_clip_on(False)
                        ax.add_artist(ab)

            # Species label (italicized)
            display_name = name_map.get(tn, tn).replace("Heliconius ", "H. ")
            ax.text(
                x_label_offset, y, display_name,
                fontsize=12, fontstyle="italic", va="center", ha="left",
                fontfamily="serif",
            )

        # ── Clade annotation bars ───────────────────────────────────────
        x_bar = x_label_offset + 2.5
        leaf_name_set = {t.name for t in terminals}
        for clade_name, cdef in CLADE_DEFS.items():
            members_present = [m for m in cdef["members"] if m in leaf_name_set]
            if len(members_present) < 2:
                continue
            ys = [y_pos[t] for t in terminals if t.name in members_present]
            y_min, y_max = min(ys), max(ys)
            color = cdef["color"]
            ax.plot(
                [x_bar, x_bar], [y_min - 0.15, y_max + 0.15],
                color=color, lw=3.5, solid_capstyle="round",
            )
            ax.text(
                x_bar + 0.2, (y_min + y_max) / 2, clade_name,
                fontsize=11, va="center", ha="left", color=color, fontweight="bold",
            )

        ax.set_xlim(-0.5, x_bar + 3.0)

    # Title
    ax.set_title(
        "Heliconius phylogeny with representative dorsal wing patterns",
        fontsize=16, fontweight="bold", pad=20,
    )
    # Citation
    ax.text(
        0.5, -0.015,
        "Topology based on Beltrán et al. 2007, Kozak et al. 2015, Edelman et al. 2019",
        transform=ax.transAxes, fontsize=9, ha="center", va="top",
        color="#888888", fontstyle="italic",
    )

    plt.tight_layout()
    out = Path(args.output) if args.output else OUTPUT_PATH
    fig.savefig(str(out), dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSaved: {out}")
    if args.svg:
        svg_out = out.with_suffix(".svg")
        # High DPI ensures OffsetImage objects retain full resolution
        fig.savefig(str(svg_out), format="svg", dpi=1500, bbox_inches="tight", facecolor="white")
        print(f"Saved: {svg_out}")
    plt.close()


if __name__ == "__main__":
    main()
