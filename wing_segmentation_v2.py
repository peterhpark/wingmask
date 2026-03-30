"""
wing_segmentation_v2.py - SAM-based butterfly wing segmentation

Pipeline:
1. Adaptive background detection (green vs gray vs white) with per-condition profiles
2. Connected components to find rough wing centroids
3. Artifact pre-filter (reject color checkers, rulers, labels)
4. Detect quadrant center from body/separating lines
5. SAM point prompts at each centroid → fill holes → clip to quadrant
6. Bilateral symmetry validation (always) + recovery
7. Quality gate: reject duplicate masks (mask IoU) + L-R color check
8. Require all 4 wings or skip

Usage:
    from wing_segmentation_v2 import WingSegmenter

    segmenter = WingSegmenter(
        checkpoint="/scratch/park/models/sam_vit_b_01ec64.pth",
        device="cuda:0",
    )
    result = segmenter.segment_image("path/to/image.jpg")
    for name, wing in result.wings.items():
        if wing is not None:
            cv2.imwrite(f"{name}.jpg", wing.crop)
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Silence SAM2's verbose per-image logging
logging.getLogger("sam2").setLevel(logging.WARNING)
logging.getLogger("sam2.sam2_image_predictor").setLevel(logging.WARNING)

import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

SAM2_AVAILABLE = False
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    pass

# SAM 2 model configs (model_type → config file mapping)
# Hydra searches pkg://sam2, so use paths relative to the sam2 package root.
_SAM2_CONFIGS = {
    "sam2_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "sam2_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
}


QUADRANT_NAMES = ("upper_left", "upper_right", "lower_left", "lower_right")

MIRROR_PAIRS = {
    "upper_left": "upper_right",
    "upper_right": "upper_left",
    "lower_left": "lower_right",
    "lower_right": "lower_left",
}

VERTICAL_PAIRS = {
    "upper_left": "lower_left",
    "lower_left": "upper_left",
    "upper_right": "lower_right",
    "lower_right": "upper_right",
}

# Per-condition imaging profiles: controls background mode and fringe cleanup.
_CONDITION_PROFILES = {
    "standard": {
        "bg_mode": "auto",
        "min_wing_area_frac": 0.005,
        "max_wing_area_frac": 0.30,
        "fringe_erode_px": 3,
    },
    "whitestandard": {
        "bg_mode": "white",
        "min_wing_area_frac": 0.003,
        "max_wing_area_frac": 0.30,
        "fringe_erode_px": 3,
    },
    "cs_prefix": {
        "bg_mode": "auto",
        "min_wing_area_frac": 0.003,
        "max_wing_area_frac": 0.30,
        "fringe_erode_px": 3,
    },
}


@dataclass
class WingResult:
    name: str
    crop: np.ndarray
    mask: np.ndarray
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    area: int


@dataclass
class SegmentationResult:
    path: str
    image_shape: Tuple[int, int]
    wings: Dict[str, Optional[WingResult]]
    n_wings_found: int
    elapsed_ms: float
    error: Optional[str] = None
    confidence: float = 1.0


# ── Species template library for adaptive feedback ───────────────────


class SpeciesTemplateLibrary:
    """Accumulates per-species, per-quadrant color histogram templates.

    After a first segmentation pass, successful masks are registered.
    The library then provides a consensus template for each (species, quadrant)
    pair, which can score candidate masks from a retry pass.
    """

    def __init__(self, hist_bins: Tuple[int, int] = (18, 8)):
        self.hist_bins = hist_bins
        # {species: {quadrant: [hist_vector, ...]}}
        self._hists: Dict[str, Dict[str, List[np.ndarray]]] = {}
        # {species: {quadrant: [mask_area, ...]}}
        self._areas: Dict[str, Dict[str, List[float]]] = {}
        # Cached consensus templates: {(species, quadrant): hist_vector}
        self._templates: Dict[Tuple[str, str], np.ndarray] = {}

    @staticmethod
    def species_from_path(path: str) -> str:
        """Extract species directory name from image path."""
        return os.path.basename(os.path.dirname(path))

    def register(
        self,
        result: SegmentationResult,
        image_rgb: Optional[np.ndarray] = None,
    ) -> None:
        """Register color histograms from a successful segmentation."""
        if result.n_wings_found < 3 or result.error is not None:
            return
        species = self.species_from_path(result.path)
        if species not in self._hists:
            self._hists[species] = {q: [] for q in QUADRANT_NAMES}
        if species not in self._areas:
            self._areas[species] = {q: [] for q in QUADRANT_NAMES}

        for qname in QUADRANT_NAMES:
            wing = result.wings.get(qname)
            if wing is None:
                continue
            # Compute histogram from the crop mask
            crop_rgb = cv2.cvtColor(wing.crop, cv2.COLOR_BGR2RGB)
            hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
            mask_u8 = wing.mask.astype(np.uint8)
            hist = cv2.calcHist(
                [hsv], [0, 1], mask_u8,
                list(self.hist_bins), [0, 180, 0, 256],
            )
            cv2.normalize(hist, hist)
            self._hists[species][qname].append(hist.flatten())
            self._areas[species][qname].append(float(mask_u8.sum()))

        # Invalidate cached templates for this species
        for q in QUADRANT_NAMES:
            self._templates.pop((species, q), None)

    def register_batch(self, results: List[SegmentationResult]) -> None:
        """Register all successful results from a batch."""
        for r in results:
            self.register(r)

    def get_template(
        self, species: str, quadrant: str,
    ) -> Optional[np.ndarray]:
        """Return the mean histogram template, or None if < 2 samples."""
        key = (species, quadrant)
        if key in self._templates:
            return self._templates[key]
        hists = self._hists.get(species, {}).get(quadrant, [])
        if len(hists) < 2:
            return None
        template = np.mean(hists, axis=0).astype(np.float32)
        cv2.normalize(template, template)
        self._templates[key] = template
        return template

    def get_fallback_template(
        self, species: str, quadrant: str,
    ) -> Optional[np.ndarray]:
        """Return a genus-level template if species-level is unavailable."""
        genus = species.split()[0] if " " in species else species.split("_")[0]
        # Pool all species in the same genus
        pooled = []
        for sp, qhists in self._hists.items():
            sp_genus = sp.split()[0] if " " in sp else sp.split("_")[0]
            if sp_genus.lower() == genus.lower():
                pooled.extend(qhists.get(quadrant, []))
        if len(pooled) < 3:
            return None
        template = np.mean(pooled, axis=0).astype(np.float32)
        cv2.normalize(template, template)
        return template

    def get_area_stats(
        self, species: str, quadrant: str,
    ) -> Optional[Tuple[float, float]]:
        """Return (mean_area, std_area) for a species+quadrant, or None."""
        areas = self._areas.get(species, {}).get(quadrant, [])
        if len(areas) < 2:
            return None
        return float(np.mean(areas)), float(np.std(areas))

    def score_mask(
        self,
        species: str,
        quadrant: str,
        crop_bgr: np.ndarray,
        mask: np.ndarray,
        area_penalty_weight: float = 0.15,
    ) -> float:
        """Score a mask against the species template.

        Returns a combined score in roughly [-1, 1] range:
        - Color histogram correlation (primary signal)
        - Area deviation penalty (catches background leakage and
          fragmented masks that are too large or too small vs template)
        """
        template = self.get_template(species, quadrant)
        if template is None:
            template = self.get_fallback_template(species, quadrant)
        if template is None:
            return 0.0  # no template available, neutral score
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
        mask_u8 = mask.astype(np.uint8)
        hist = cv2.calcHist(
            [hsv], [0, 1], mask_u8,
            list(self.hist_bins), [0, 180, 0, 256],
        )
        cv2.normalize(hist, hist)
        color_score = float(cv2.compareHist(
            template, hist.flatten().astype(np.float32),
            cv2.HISTCMP_CORREL,
        ))

        # Area penalty: penalize masks whose area deviates significantly
        # from the species template mean.  Uses z-score clamped to [0, 1].
        area_stats = self.get_area_stats(species, quadrant)
        if area_stats is not None:
            mean_area, std_area = area_stats
            mask_area = float(mask_u8.sum())
            if std_area > 0:
                z = abs(mask_area - mean_area) / std_area
            else:
                z = abs(mask_area - mean_area) / max(mean_area, 1.0)
            # Penalty ramps from 0 (z<=1) to 1 (z>=4)
            area_penalty = np.clip((z - 1.0) / 3.0, 0.0, 1.0)
            return color_score - area_penalty_weight * area_penalty

        return color_score

    @property
    def species_counts(self) -> Dict[str, int]:
        """Number of registered specimens per species."""
        return {
            sp: max(len(ql) for ql in qh.values()) if qh else 0
            for sp, qh in self._hists.items()
        }


# ── Helpers for crop standardization ──────────────────────────────────


def _genus_from_path(path: str) -> str:
    """Extract genus from an image path.

    Handles both space-separated (``Heliconius melpomene``) and
    underscore-separated (``Heliconius_melpomene_amaryllis``) folder names.
    """
    if not path:
        return "unknown"
    species_dir = os.path.basename(os.path.dirname(path))
    # Split on the first space or underscore
    return species_dir.replace("_", " ").split()[0] if species_dir else "unknown"


def _place_on_canvas(
    arr: np.ndarray,
    scale: float,
    canvas_h: int,
    canvas_w: int,
    is_mask: bool = False,
) -> np.ndarray:
    """Scale *arr* by *scale* and center it on a black canvas.

    If the scaled image exceeds the canvas, it is center-cropped.
    """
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

    # Create canvas
    if is_mask:
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    else:
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Center placement (crop if larger than canvas)
    y_off = (canvas_h - new_h) // 2
    x_off = (canvas_w - new_w) // 2

    src_y1 = max(0, -y_off)
    src_x1 = max(0, -x_off)
    src_y2 = min(new_h, canvas_h - y_off)
    src_x2 = min(new_w, canvas_w - x_off)

    dst_y1 = max(0, y_off)
    dst_x1 = max(0, x_off)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    dst_x2 = dst_x1 + (src_x2 - src_x1)

    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]

    if is_mask:
        return canvas > 127

    return canvas


class WingSegmenter:

    def __init__(
        self,
        checkpoint: str,
        model_type: str = "vit_b",
        device: str = "cuda:0",
        padding: int = 75,
        min_wing_area_frac: float = 0.005,
        max_wing_area_frac: float = 0.30,
        symmetry_color_thresh: float = 0.15,
        symmetry_area_ratio_range: Tuple[float, float] = (0.3, 3.0),
    ):
        self.checkpoint = checkpoint
        self.model_type = model_type
        self.device = device
        self.padding = padding
        self.min_wing_area_frac = min_wing_area_frac
        self.max_wing_area_frac = max_wing_area_frac
        self.symmetry_color_thresh = symmetry_color_thresh
        self.symmetry_area_ratio_range = symmetry_area_ratio_range

        self.sam: Optional[torch.nn.Module] = None
        self.predictor: Optional[SamPredictor] = None
        self._is_sam2: bool = False

        # Tunable pipeline parameters (overridable for template feedback)
        self._params = {
            "clip_expand": 2.0,        # _clip_to_candidate_box expand factor
            "clip_expand_high_iou": 1.5,  # tighter clip for high-IoU path
            "iou_high": 0.5,           # IoU threshold for loose fusion
            "iou_low": 0.3,            # IoU threshold for SAM-primary path
            "edge_dilate_k": 11,       # Edge band dilation kernel size
            "edge_erode_k": 5,         # Edge band erosion kernel size
            "solidity_thresh": 0.4,    # SAM mask fragmentation threshold
        }

    def _ensure_model_loaded(self):
        if self.predictor is not None:
            return
        if self.model_type in _SAM2_CONFIGS:
            if not SAM2_AVAILABLE:
                raise ImportError(
                    "sam-2 package not installed. pip install sam-2"
                )
            config = _SAM2_CONFIGS[self.model_type]
            self.sam = build_sam2(config, self.checkpoint)
            self.sam.to(device=self.device)
            self.predictor = SAM2ImagePredictor(self.sam)
            self._is_sam2 = True
        else:
            self.sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
            self.sam.to(device=self.device)
            self.predictor = SamPredictor(self.sam)
            self._is_sam2 = False

    @staticmethod
    def _detect_imaging_condition(path: str, img_bgr: np.ndarray = None) -> str:
        """Detect condition from image content, falling back to filename."""
        if img_bgr is not None:
            bg_type = WingSegmenter._classify_background(img_bgr)
            if bg_type == "white":
                return "whitestandard"
            # For green/gray, check filename for cs_prefix hint
            basename = os.path.basename(path)
            if "_CS" in basename or "_cs" in basename:
                return "cs_prefix"
            return "standard"
        # Fallback to filename-only (legacy)
        basename = os.path.basename(path)
        if "_whitestandard" in basename.lower():
            return "whitestandard"
        if "_CS" in basename or "_cs" in basename:
            return "cs_prefix"
        return "standard"

    @staticmethod
    def _is_heliconius(path: str) -> bool:
        parent = os.path.basename(os.path.dirname(path))
        return "heliconius" in parent.lower()

    @staticmethod
    def _classify_background(img_bgr: np.ndarray) -> str:
        """Classify background as 'green', 'gray', or 'white'."""
        h, w = img_bgr.shape[:2]
        margin = int(min(h, w) * 0.05)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:margin, :] = True
        border_mask[-margin:, :] = True
        border_mask[:, :margin] = True
        border_mask[:, -margin:] = True
        border_hsv = hsv[border_mask]
        mean_h = float(border_hsv[:, 0].mean())
        mean_s = float(border_hsv[:, 1].mean())
        mean_v = float(border_hsv[:, 2].mean())
        if mean_s > 50 and 25 < mean_h < 90:
            return "green"
        if mean_v > 200 and mean_s < 30:
            return "white"
        return "gray"

    # ── Stage 1: Background detection ────────────────────────────────────

    def _detect_foreground(self, img_bgr: np.ndarray, mode: str = "auto") -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        if mode == "auto":
            bg_type = self._classify_background(img_bgr)
        else:
            bg_type = mode  # "green", "gray", or "white"

        if bg_type == "green":
            lower = np.array([25, 40, 40])
            upper = np.array([90, 255, 255])
            green_mask = cv2.inRange(hsv, lower, upper)
            fg = cv2.bitwise_not(green_mask)
        elif bg_type == "white":
            # White bg: bright + desaturated pixels are background
            bg_mask = (hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 35)
            fg = (~bg_mask).astype(np.uint8) * 255

            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, otsu_fg = cv2.threshold(
                gray_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            fg = np.maximum(fg, otsu_fg)

            # Saturation-gated adaptive threshold to recover colored wing parts
            adapt_fg = cv2.adaptiveThreshold(
                gray_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 51, 5,
            )
            sat_gate = (hsv[:, :, 1] > 15).astype(np.uint8) * 255
            adapt_fg = cv2.bitwise_and(adapt_fg, sat_gate)
            fg = np.maximum(fg, adapt_fg)
        elif bg_type == "clahe":
            # CLAHE-enhanced foreground for low-contrast / unusual backgrounds
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)

            # Otsu on CLAHE-enhanced image
            _, otsu_fg = cv2.threshold(
                enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )

            # Adaptive threshold on CLAHE-enhanced image
            adapt_fg = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 51, 7,
            )

            # Also include strong saturation pixels (colored wing parts)
            hsv_s = hsv[:, :, 1]
            sat_fg = (hsv_s > 40).astype(np.uint8) * 255

            fg = np.maximum(otsu_fg, np.maximum(adapt_fg, sat_fg))

        else:  # gray
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, fg = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=2)

        return fg.astype(np.uint8)

    def _lens_white_core_score(self, image_rgb: np.ndarray, mask: np.ndarray) -> float:
        ys, xs = np.where(mask)
        if len(ys) < 50:
            return 0.0

        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        bh, bw = y2 - y1, x2 - x1
        if bh < 8 or bw < 8:
            return 0.0

        iy1, iy2 = y1 + bh // 4, y2 - bh // 4
        ix1, ix2 = x1 + bw // 4, x2 - bw // 4
        if iy2 <= iy1 or ix2 <= ix1:
            return 0.0

        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        center = np.zeros_like(mask, dtype=bool)
        center[iy1:iy2, ix1:ix2] = mask[iy1:iy2, ix1:ix2]
        center_n = int(center.sum())
        if center_n < 20:
            return 0.0

        c_sat = hsv[:, :, 1][center]
        c_val = hsv[:, :, 2][center]
        white_core_ratio = float(((c_val > 190) & (c_sat < 45)).sum()) / (center_n + 1e-6)

        rim = mask.copy()
        rim[iy1:iy2, ix1:ix2] = False
        rim_n = int(rim.sum())
        if rim_n < 20:
            return float(np.clip(white_core_ratio, 0.0, 1.0))

        r_sat = hsv[:, :, 1][rim]
        r_val = hsv[:, :, 2][rim]
        rim_dark = float(np.clip((175.0 - np.mean(r_val)) / 90.0, 0.0, 1.0))
        rim_color = float(np.clip((np.mean(r_sat) - 35.0) / 80.0, 0.0, 1.0))

        score = 0.75 * white_core_ratio + 0.15 * rim_dark + 0.10 * rim_color
        return float(np.clip(score, 0.0, 1.0))

    def _pair_color_corr(
        self,
        image_rgb: np.ndarray,
        mask_a: np.ndarray,
        mask_b: np.ndarray,
    ) -> float:
        hist_a = self._compute_color_hist(image_rgb, mask_a)
        hist_b = self._compute_color_hist(image_rgb, mask_b)
        return float(cv2.compareHist(
            hist_a.astype(np.float32),
            hist_b.astype(np.float32),
            cv2.HISTCMP_CORREL,
        ))

    def _score_candidate_branch(
        self,
        candidates: List[dict],
        shape: Tuple[int, int],
        image_rgb: np.ndarray,
    ) -> float:
        if not candidates:
            return -1e9

        h, w = shape
        cx_mid = w / 2.0
        cy_mid = h / 2.0
        quadrants = self._assign_candidates_to_quadrants(candidates, int(cx_mid), int(cy_mid))
        coverage = sum(1 for q in QUADRANT_NAMES if quadrants[q])

        score = coverage * 3.0 + min(len(candidates), 8) * 0.5

        def _best(q: str) -> Optional[dict]:
            if not quadrants[q]:
                return None
            return max(quadrants[q], key=lambda c: c["area"])

        for ql, qr in (("upper_left", "upper_right"), ("lower_left", "lower_right")):
            cl = _best(ql)
            cr = _best(qr)
            if cl is None or cr is None:
                continue
            corr = self._pair_color_corr(image_rgb, cl["mask"], cr["mask"])
            score += max(-0.5, corr)

        return score

    # ── Stage 2: Wing candidate localization ─────────────────────────────

    def _find_wing_candidates(
        self, fg_mask: np.ndarray, shape: Tuple[int, int]
    ) -> List[dict]:
        h, w = shape
        total = h * w
        min_area = self.min_wing_area_frac * total
        max_area = self.max_wing_area_frac * total

        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            fg_mask, connectivity=8
        )

        candidates = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area or area > max_area:
                continue

            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            aspect = max(bw, bh) / (min(bw, bh) + 1e-6)
            if aspect > 5.0:
                continue

            cx, cy = float(centroids[i, 0]), float(centroids[i, 1])

            if cx < w * 0.02 or cx > w * 0.98 or cy < h * 0.02 or cy > h * 0.98:
                continue

            component_mask = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(
                component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            solidity = 0.0
            if contours:
                all_pts = np.concatenate(contours)
                hull = cv2.convexHull(all_pts)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = area / hull_area

            candidates.append({
                "label": i,
                "mask": (labels == i),
                "area": area,
                "area_frac": area / total,
                "centroid": (cx, cy),
                "bbox": (
                    stats[i, cv2.CC_STAT_LEFT],
                    stats[i, cv2.CC_STAT_TOP],
                    bw, bh,
                ),
                "solidity": solidity,
                "aspect": aspect,
            })

        return candidates

    # ── Stage 2b: Artifact rejection ─────────────────────────────────────

    def _is_artifact(self, candidate: dict, image_rgb: np.ndarray) -> bool:
        mask = candidate["mask"]
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        hue_vals = hsv[:, :, 0][mask]
        sat_vals = hsv[:, :, 1][mask]

        # Color checker: many distinct hues + high saturation spread
        # Real color checkers have very uniform hue distribution (high
        # entropy) with 10+ bins, while colorful wings peak in a few hues.
        hue_hist = np.histogram(hue_vals, bins=18, range=(0, 180))[0]
        hue_hist_norm = hue_hist / (hue_hist.sum() + 1e-6)
        n_significant_bins = int((hue_hist_norm > 0.03).sum())
        sat_std = float(np.std(sat_vals))
        if n_significant_bins >= 10 and sat_std > 40:
            return True
        # Hue entropy check — catches partial color checkers where
        # fewer bins are occupied but the entropy is still high
        hue_entropy = -float(np.sum(
            hue_hist_norm * np.log2(hue_hist_norm + 1e-10)
        ))
        if hue_entropy > 3.5 and n_significant_bins >= 8:
            return True

        # Ruler / scale bar: high aspect + regular repeating pattern
        aspect = candidate["aspect"]
        if aspect > 3.0:
            bx, by, bw, bh = candidate["bbox"]
            roi_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            roi = roi_gray[by:by+bh, bx:bx+bw]
            col_means = roi.mean(axis=0) if bw > bh else roi.mean(axis=1)
            if len(col_means) > 10:
                signs = np.sign(np.diff(col_means.astype(float)))
                sign_changes = np.count_nonzero(np.diff(signs))
                oscillation_rate = sign_changes / (len(signs) + 1e-6)
                if oscillation_rate > 0.45:
                    return True

        # Label / text: low saturation, small, uniform
        median_sat = float(np.median(sat_vals))
        if median_sat < 30 and candidate["area_frac"] < 0.04:
            val_vals = hsv[:, :, 2][mask]
            val_std = float(np.std(val_vals))
            if val_std < 45:
                return True

        # Peripheral small object: far from image center + small
        cx, cy = candidate["centroid"]
        img_h, img_w = image_rgb.shape[:2]
        rel_dist = np.hypot(
            (cx - img_w / 2) / img_w, (cy - img_h / 2) / img_h
        )
        if candidate["area_frac"] < 0.02 and rel_dist > 0.35:
            return True

        # Lens / petri-like object: bright white core inside darker rim
        lens_score = self._lens_white_core_score(image_rgb, mask)
        if lens_score > 0.72:
            return True
        # Stronger veto in lower-right where lens is commonly present
        if cx > img_w * 0.55 and cy > img_h * 0.55 and lens_score > 0.58:
            return True

        return False

    # ── Stage 3: Quadrant center detection ───────────────────────────────

    def _detect_quadrant_center(
        self, fg_mask: np.ndarray, shape: Tuple[int, int],
        candidates: List[dict],
    ) -> Tuple[int, int]:
        """Detect the center point that divides the 4 wing quadrants.

        Strategy:
        1. Find the body "bridge" — columns where foreground connects
           the upper and lower halves (the body runs vertically).
        2. Find the body "waist" — the row with narrowest foreground
           in the central strip (gap between upper and lower wings).
        3. Fall back to median of candidate centroids.
        """
        h, w = shape
        fg = fg_mask > 0

        # ── Vertical center (body x-position) ──
        # The body is the narrow vertical strip where foreground connects
        # upper and lower halves.  For each column in the central 60%,
        # check if foreground spans from upper quarter to lower quarter.
        x_start = int(w * 0.2)
        x_end = int(w * 0.8)
        body_x_cols = []
        for x in range(x_start, x_end):
            col = fg[:, x]
            fg_rows = np.where(col)[0]
            if len(fg_rows) < h * 0.2:
                continue
            if fg_rows.min() < h * 0.4 and fg_rows.max() > h * 0.6:
                body_x_cols.append(x)

        if len(body_x_cols) > 5:
            cx = int(np.median(body_x_cols))
        elif len(candidates) >= 3:
            cx = int(np.median([c["centroid"][0] for c in candidates]))
        else:
            cx = w // 2

        # ── Horizontal center (wing root / body midpoint) ──
        # Find the row with the narrowest foreground in the central vertical
        # strip — this is the "waist" between upper and lower wings.
        y_start = int(h * 0.25)
        y_end = int(h * 0.75)
        strip_x1 = max(0, cx - int(w * 0.15))
        strip_x2 = min(w, cx + int(w * 0.15))
        min_fg_width = float("inf")
        cy = h // 2
        for y in range(y_start, y_end):
            row_fg = fg[y, strip_x1:strip_x2].sum()
            if 0 < row_fg < min_fg_width:
                min_fg_width = row_fg
                cy = y

        # If waist detection is unreliable (min_fg_width is too large or
        # zero), fall back to candidate median
        if min_fg_width > (strip_x2 - strip_x1) * 0.8:
            if len(candidates) >= 3:
                cy = int(np.median([c["centroid"][1] for c in candidates]))
            else:
                cy = h // 2

        # ── Validate: if the waist-based center doesn't give 4-quadrant
        # coverage but the candidate-median center does, prefer the latter.
        if len(candidates) >= 4:
            def _coverage(cx_t, cy_t):
                filled = set()
                for c in candidates:
                    qx = "right" if c["centroid"][0] > cx_t else "left"
                    qy = "lower" if c["centroid"][1] > cy_t else "upper"
                    filled.add(f"{qy}_{qx}")
                return len(filled)

            cov_waist = _coverage(cx, cy)
            if cov_waist < 4:
                cx_med = int(np.median([c["centroid"][0] for c in candidates]))
                cy_med = int(np.median([c["centroid"][1] for c in candidates]))
                cov_med = _coverage(cx_med, cy_med)
                if cov_med > cov_waist:
                    cx, cy = cx_med, cy_med

        return cx, cy

    # ── Stage 4: SAM point-prompted segmentation ─────────────────────────

    @staticmethod
    def _farthest_point_sample(
        xs: np.ndarray, ys: np.ndarray, n: int,
    ) -> np.ndarray:
        """Greedily pick *n* indices maximising min pairwise distance.

        Starts from the point nearest to the centroid so that the center
        of the connected component is always represented.
        """
        cx_mean = xs.mean()
        cy_mean = ys.mean()
        dists_to_center = (xs - cx_mean) ** 2 + (ys - cy_mean) ** 2
        first = int(np.argmin(dists_to_center))

        selected = [first]
        # min-distance from each point to any selected point
        min_dists = (xs - xs[first]) ** 2 + (ys - ys[first]) ** 2

        for _ in range(n - 1):
            farthest = int(np.argmax(min_dists))
            selected.append(farthest)
            new_dists = (xs - xs[farthest]) ** 2 + (ys - ys[farthest]) ** 2
            min_dists = np.minimum(min_dists, new_dists)

        return np.array(selected)

    def _sam_segment_at_point(
        self,
        cx: float,
        cy: float,
        fg_mask: np.ndarray = None,
        target_area: Optional[int] = None,
        candidate_box: Optional[Tuple[int, int, int, int]] = None,
        candidate_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        # Multi-point prompting: sample spatially diverse foreground points
        # from the connected component mask when available.
        if candidate_mask is not None:
            ys_cc, xs_cc = np.where(candidate_mask)
            if len(ys_cc) >= 5:
                indices = self._farthest_point_sample(xs_cc, ys_cc, n=5)
            else:
                indices = np.arange(len(ys_cc))
            fg_points = np.stack([xs_cc[indices], ys_cc[indices]], axis=1).astype(float)
            point_coords = fg_points
            point_labels = np.ones(len(indices))
        else:
            point_coords = np.array([[cx, cy]])
            point_labels = np.array([1])

        if fg_mask is not None:
            h, w = fg_mask.shape[:2]
            bg_points = []
            for bx, by in [(w * 0.02, h * 0.02), (w * 0.98, h * 0.02),
                           (w * 0.02, h * 0.98), (w * 0.98, h * 0.98)]:
                bxi, byi = int(bx), int(by)
                if 0 <= bxi < w and 0 <= byi < h and fg_mask[byi, bxi] == 0:
                    bg_points.append([bx, by])
            if bg_points:
                point_coords = np.vstack([point_coords, bg_points[:2]])
                point_labels = np.concatenate([
                    point_labels, np.zeros(len(bg_points[:2]))
                ])

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        # SAM2 returns torch tensors and may add a batch dim (1, N, H, W);
        # normalize to numpy (N, H, W) for all downstream code.
        if hasattr(masks, 'cpu'):
            masks = masks.cpu().numpy()
        if hasattr(scores, 'cpu'):
            scores = scores.cpu().numpy()
        if masks.ndim == 4 and masks.shape[0] == 1:
            masks = masks[0]
        if scores.ndim == 2 and scores.shape[0] == 1:
            scores = scores[0]
        # Ensure boolean numpy — SAM2 may return float/int masks
        masks = masks.astype(bool)

        if len(masks) == 0:
            return None

        best_mask = self._pick_sam_mask(
            masks, scores, target_area, cx, cy, fg_mask,
        )

        # If the selected mask is much smaller than the foreground
        # candidate, retry with a box prompt (the CC bounding box)
        # which constrains SAM to segment within the expected region.
        if (
            target_area is not None
            and candidate_box is not None
            and best_mask is not None
            and best_mask.sum() < target_area * 0.55
        ):
            bx1, by1, bx2, by2 = candidate_box
            pad = 15
            h_img, w_img = (fg_mask.shape[:2] if fg_mask is not None
                           else best_mask.shape[:2])
            box = np.array([
                max(0, bx1 - pad), max(0, by1 - pad),
                min(w_img, bx2 + pad), min(h_img, by2 + pad),
            ])
            masks_b, scores_b, _ = self.predictor.predict(
                point_coords=np.array([[cx, cy]]),
                point_labels=np.array([1]),
                box=box,
                multimask_output=True,
            )
            if hasattr(masks_b, 'cpu'):
                masks_b = masks_b.cpu().numpy()
            if hasattr(scores_b, 'cpu'):
                scores_b = scores_b.cpu().numpy()
            if masks_b.ndim == 4 and masks_b.shape[0] == 1:
                masks_b = masks_b[0]
            if scores_b.ndim == 2 and scores_b.shape[0] == 1:
                scores_b = scores_b[0]
            masks_b = masks_b.astype(bool)
            if len(masks_b) > 0:
                box_mask = self._pick_sam_mask(
                    masks_b, scores_b, target_area, cx, cy, fg_mask,
                )
                if box_mask is not None and box_mask.sum() > best_mask.sum():
                    best_mask = box_mask

        return best_mask

    @staticmethod
    def _pick_sam_mask(
        masks: np.ndarray,
        scores: np.ndarray,
        target_area: Optional[int],
        cx: float,
        cy: float,
        fg_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Select best SAM mask: prefer area-match but reject tiny junk.

        1. Filter out masks with SAM score < 0.5.
        2. Reject masks smaller than 30% of target (under-segmented junk).
        3. Among remaining, pick closest to target_area.
        4. If all filtered out, fall back to highest-score mask.
        """
        if len(masks) == 0:
            return None

        areas = np.array([int(m.sum()) for m in masks])

        if target_area is not None and target_area > 0:
            # Minimum acceptable area: 30% of target
            area_floor = target_area * 0.30
            # Maximum acceptable area: 5x target
            area_ceil = target_area * 5.0

            viable = [
                i for i in range(len(masks))
                if scores[i] >= 0.5
                and areas[i] >= area_floor
                and areas[i] <= area_ceil
            ]
            if viable:
                best_idx = min(viable, key=lambda i: abs(areas[i] - target_area))
                return masks[best_idx]

        # Fallback: highest score
        best_idx = int(scores.argmax())
        return masks[best_idx]

    # ── Stage 4b: Local thresholding within SAM bounding box ────────────

    def _local_threshold_mask(
        self,
        img_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        sam_mask: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Threshold within a SAM-derived bounding box.

        Uses local Otsu (gray/white bg) or HSV inversion (green bg) to
        produce a clean foreground mask, then picks the single contour
        with the most SAM-mask overlap and fills it.  The result is
        guaranteed to have no internal holes.
        """
        x1, y1, x2, y2 = bbox
        crop = img_bgr[y1:y2, x1:x2]
        h_crop, w_crop = crop.shape[:2]
        if h_crop < 5 or w_crop < 5:
            return None

        # Detect background type from crop border pixels
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        bg_type = self._classify_background(crop)

        if bg_type == "green":
            green = cv2.inRange(hsv, (25, 40, 40), (90, 255, 255))
            fg_local = cv2.bitwise_not(green)
        elif bg_type == "white":
            bg_mask = (hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 35)
            fg_local = (~bg_mask).astype(np.uint8) * 255
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, otsu_fg = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            fg_local = np.maximum(fg_local, otsu_fg)
            adapt_fg = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 51, 5,
            )
            sat_gate = (hsv[:, :, 1] > 15).astype(np.uint8) * 255
            adapt_fg = cv2.bitwise_and(adapt_fg, sat_gate)
            fg_local = np.maximum(fg_local, adapt_fg)
        else:  # gray
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            _, otsu_fg = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            adapt_fg = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 51, 8,
            )
            fg_local = np.maximum(otsu_fg, adapt_fg)

        # Morphological cleanup
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_local = cv2.morphologyEx(fg_local, cv2.MORPH_CLOSE, kern, iterations=3)
        fg_local = cv2.morphologyEx(fg_local, cv2.MORPH_OPEN, kern, iterations=1)

        # Find contours — keep ALL that overlap SAM above a threshold,
        # not just the single best.  This prevents white/dark patches
        # from splitting the wing and discarding the smaller pieces.
        contours, _ = cv2.findContours(
            fg_local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None

        sam_crop_bool = sam_mask[y1:y2, x1:x2]
        sam_area_crop = max(1, int(sam_crop_bool.sum()))
        min_overlap = max(50, int(sam_area_crop * 0.05))

        local_mask = np.zeros((h_crop, w_crop), dtype=np.uint8)
        kept_any = False
        for c in contours:
            c_mask = np.zeros((h_crop, w_crop), dtype=np.uint8)
            cv2.drawContours(c_mask, [c], -1, 1, cv2.FILLED)
            overlap = int((c_mask.astype(bool) & sam_crop_bool).sum())
            if overlap >= min_overlap:
                local_mask = np.maximum(local_mask, c_mask)
                kept_any = True

        if not kept_any:
            # Fallback: keep single best-overlap contour
            best_contour = None
            best_overlap = -1
            for c in contours:
                c_mask = np.zeros((h_crop, w_crop), dtype=np.uint8)
                cv2.drawContours(c_mask, [c], -1, 1, cv2.FILLED)
                overlap = int((c_mask.astype(bool) & sam_crop_bool).sum())
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_contour = c
            if best_contour is not None:
                cv2.drawContours(local_mask, [best_contour], -1, 1, cv2.FILLED)

        # SAM-guided edge recovery: re-include SAM pixels that sit
        # just outside the threshold mask.  These are typically
        # white or dark wing-edge pixels that the threshold missed.
        mask_dilated = cv2.dilate(
            local_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        sam_near_mask = sam_crop_bool & mask_dilated.astype(bool)
        local_mask = np.maximum(local_mask, sam_near_mask.astype(np.uint8))

        # Place back into full-image coordinates
        full_mask = np.zeros(img_bgr.shape[:2], dtype=bool)
        full_mask[y1:y2, x1:x2] = local_mask.astype(bool)
        return full_mask

    def _sam_mask_fallback(self, sam_mask: np.ndarray) -> np.ndarray:
        """Fill SAM mask via morphological close + contour fill."""
        mask_u8 = sam_mask.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return sam_mask
        filled = np.zeros_like(mask_u8)
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
        # Keep only the largest connected component to remove stray fragments
        filled = self._keep_largest_cc(filled)
        return filled.astype(bool)

    @staticmethod
    def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
        """Fill internal holes in a binary mask (uint8 0/1)."""
        if mask_u8.size == 0:
            return mask_u8
        h, w = mask_u8.shape
        flood = (mask_u8 * 255).astype(np.uint8)
        floodfill_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, floodfill_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        out = cv2.bitwise_or((mask_u8 * 255).astype(np.uint8), holes)
        return (out > 0).astype(np.uint8)

    @staticmethod
    def _keep_largest_cc(mask: np.ndarray) -> np.ndarray:
        """Keep only the largest connected component by area."""
        mask_u8 = mask.astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8, connectivity=8,
        )
        if n_labels <= 1:
            return mask_u8
        # Label 0 is background; find the label with the largest area
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_label = int(np.argmax(areas)) + 1
        return (labels == best_label).astype(np.uint8)

    def _largest_overlap_component(
        self,
        binary_u8: np.ndarray,
        reference_bool: np.ndarray,
    ) -> np.ndarray:
        """Keep the connected component that best overlaps the reference mask."""
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_u8.astype(np.uint8), connectivity=8
        )
        if n_labels <= 1:
            return binary_u8.astype(np.uint8)

        best_idx = 0
        best_score = -1.0
        for i in range(1, n_labels):
            comp = labels == i
            area = float(stats[i, cv2.CC_STAT_AREA])
            overlap = float((comp & reference_bool).sum())
            score = overlap * 3.0 + area * 0.05
            if score > best_score:
                best_score = score
                best_idx = i

        return (labels == best_idx).astype(np.uint8)

    def _refine_wing_mask_loose(
        self,
        candidate_mask: np.ndarray,
        sam_mask: np.ndarray,
    ) -> np.ndarray:
        """Create a slightly loose, wing-preserving mask from SAM + local mask.

        This intentionally keeps concavities and avoids edge bite artifacts by
        using mild dilation/closing and selecting the component best aligned
        with SAM support.
        """
        sam_u8 = sam_mask.astype(np.uint8)
        cand_u8 = candidate_mask.astype(np.uint8)

        # Only include SAM pixels that are within a small margin of the
        # local threshold mask — prevents the union from growing far
        # beyond the local boundary into background regions.
        cand_margin = cv2.dilate(
            cand_u8,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            iterations=1,
        )
        sam_near_cand = cv2.bitwise_and(sam_u8, cand_margin)
        merged = np.maximum(cand_u8, sam_near_cand)

        # Closing bridges small gaps left by white/dark edge pixels
        merged = cv2.morphologyEx(
            merged,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            iterations=1,
        )
        merged = self._largest_overlap_component(merged, sam_mask.astype(bool))
        merged = self._fill_holes(merged)

        # SAM-edge recovery: add back SAM pixels within a small
        # margin of the merged mask — these are typically boundary
        # pixels at white or dark wing edges that thresholding missed.
        margin_mask = cv2.dilate(
            merged,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        sam_edge_bool = (
            sam_u8.astype(bool)
            & margin_mask.astype(bool)
            & ~merged.astype(bool)
        )
        merged = (merged.astype(bool) | sam_edge_bool).astype(np.uint8)
        merged = self._fill_holes(merged)

        # Keep only the largest CC to remove stray fragments from
        # neighboring wings that morphological closing may have bridged.
        merged = self._keep_largest_cc(merged)

        sam_area = max(1.0, float(sam_u8.sum()))
        merged_area = float(merged.sum())
        if merged_area > 1.85 * sam_area:
            sam_guard = cv2.dilate(
                sam_u8,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)),
                iterations=1,
            )
            merged = (merged.astype(bool) & sam_guard.astype(bool)).astype(np.uint8)
            merged = self._fill_holes(merged)

        return merged.astype(bool)

    def _apply_loose_reference_gate(
        self,
        mask: np.ndarray,
        ref_mask: Optional[np.ndarray],
        pred_cx: float,
        pred_cy: float,
        shape: Tuple[int, int],
    ) -> np.ndarray:
        """Apply a loose spatial gate that avoids clipping true wing edges."""
        if ref_mask is None:
            return mask

        h, w = shape
        ref_ys, ref_xs = np.where(ref_mask)
        if len(ref_ys) == 0:
            return mask

        ref_bw = max(1, int(ref_xs.max() - ref_xs.min()))
        ref_bh = max(1, int(ref_ys.max() - ref_ys.min()))
        pad = max(20, int(0.03 * min(h, w)))
        half_w = int(ref_bw * 1.05) + pad
        half_h = int(ref_bh * 1.05) + pad
        pcx, pcy = int(pred_cx), int(pred_cy)

        gate = np.zeros((h, w), dtype=np.uint8)
        x1, x2 = max(0, pcx - half_w), min(w, pcx + half_w)
        y1, y2 = max(0, pcy - half_h), min(h, pcy + half_h)
        gate[y1:y2, x1:x2] = 1
        cv2.ellipse(
            gate,
            (pcx, pcy),
            (max(10, int(half_w * 0.9)), max(10, int(half_h * 0.9))),
            0, 0, 360, 1, -1,
        )

        gated = mask & gate.astype(bool)
        if gated.sum() < 0.82 * mask.sum():
            return mask
        return gated

    def _mask_from_sam(
        self,
        sam_mask: np.ndarray,
        img_bgr: np.ndarray,
        candidate_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        """Derive a clean mask from a SAM mask via local thresholding.

        Primary: local Otsu within the SAM bounding box → filled contour.
        Fallback: morphological close + contour fill of the SAM mask itself
        (triggers when local threshold returns None or has poor SAM overlap).

        If *candidate_box* is provided the final mask is spatially clipped to
        2.0× the candidate bounding-box dimensions (centered on the candidate)
        to prevent cross-quadrant leakage.
        """
        ys, xs = np.where(sam_mask)
        if len(ys) == 0:
            return None
        sam_area = len(ys)

        # ── Solidity check: detect fragmented / noisy SAM masks ──
        # Solidity = mask_area / convex_hull_area.  A clean wing mask has
        # solidity > 0.5; a checkerboard / noisy mask is much lower.
        sam_solidity = self._mask_solidity(sam_mask)
        sam_is_fragmented = sam_solidity < self._params["solidity_thresh"]
        if sam_is_fragmented:
            logger.debug(
                "SAM mask fragmented (solidity=%.3f) — bypassing SAM-primary "
                "paths, will prefer local threshold",
                sam_solidity,
            )

        h, w = img_bgr.shape[:2]
        pad = max(10, int(min(h, w) * 0.02))
        bbox = (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + 1 + pad),
            min(h, int(ys.max()) + 1 + pad),
        )
        mask = self._local_threshold_mask(img_bgr, bbox, sam_mask)
        if mask is not None:
            # Check overlap: if local mask diverges too far from SAM, fall back
            overlap = (mask & sam_mask).sum()
            iou = overlap / (mask.sum() + sam_area - overlap + 1e-6)
            iou_high = self._params["iou_high"]
            iou_low = self._params["iou_low"]
            if iou > iou_high and not sam_is_fragmented:
                # Good agreement — perform loose fusion to recover wing
                # edges that local thresholding can cut on reflective regions.
                x1, y1, x2, y2 = bbox
                local_crop = mask[y1:y2, x1:x2].astype(np.uint8)
                sam_crop = sam_mask[y1:y2, x1:x2].astype(np.uint8)
                refined_crop = self._refine_wing_mask_loose(local_crop, sam_crop)
                full_mask = np.zeros(img_bgr.shape[:2], dtype=bool)
                full_mask[y1:y2, x1:x2] = refined_crop.astype(bool)
                # Tighter spatial gating for high-IoU path — SAM and Otsu
                # agree well so the clip box doesn't need to be as generous.
                if candidate_box is not None:
                    full_mask = self._clip_to_candidate_box(
                        full_mask, candidate_box,
                        expand=self._params.get("clip_expand_high_iou", 1.5),
                    )
                return full_mask
            elif iou > iou_low and not sam_is_fragmented:
                # Moderate agreement — SAM-primary path: start from SAM
                # mask, subtract only high-confidence background at edges
                sam_filled = self._sam_mask_fallback(sam_mask)
                if sam_filled is not None:
                    dk = self._params["edge_dilate_k"]
                    ek = self._params["edge_erode_k"]
                    edge_band = cv2.dilate(
                        sam_filled.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)),
                    ) - cv2.erode(
                        sam_filled.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)),
                    )
                    local_bg = ~mask  # local threshold says background
                    confident_bg = edge_band.astype(bool) & local_bg
                    result = sam_filled.astype(bool) & ~confident_bg
                    result = self._fill_holes(result.astype(np.uint8)).astype(bool)
                    if candidate_box is not None:
                        result = self._clip_to_candidate_box(
                            result, candidate_box,
                            expand=self._params["clip_expand"],
                        )
                    return result
            elif sam_is_fragmented and mask.sum() > 100:
                # SAM mask is noisy/fragmented — trust the local threshold
                # mask directly (it produced a clean shape in these cases).
                if candidate_box is not None:
                    mask = self._clip_to_candidate_box(
                        mask, candidate_box,
                        expand=self._params["clip_expand"],
                    )
                return mask
            elif mask.sum() > sam_area * 0.8:
                # Low IoU but local mask is substantial — SAM may have
                # under-segmented. Use local mask refined with SAM as a
                # loose guide (intersection + SAM edge pixels).
                x1, y1, x2, y2 = bbox
                local_crop = mask[y1:y2, x1:x2].astype(np.uint8)
                sam_crop = sam_mask[y1:y2, x1:x2].astype(np.uint8)
                # Use SAM-dilated region as a guard to prevent local mask
                # from including distant background blobs
                sam_dilated = cv2.dilate(
                    sam_crop,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
                    iterations=1,
                )
                guarded = cv2.bitwise_and(local_crop, sam_dilated)
                refined_crop = self._refine_wing_mask_loose(guarded, sam_crop)
                full_mask = np.zeros(img_bgr.shape[:2], dtype=bool)
                full_mask[y1:y2, x1:x2] = refined_crop.astype(bool)
                # Spatial gating
                if candidate_box is not None:
                    full_mask = self._clip_to_candidate_box(
                        full_mask, candidate_box,
                        expand=self._params["clip_expand"],
                    )
                if full_mask.sum() > sam_area * 0.5:
                    return full_mask
        # Fallback: close + fill the SAM mask directly
        result = self._sam_mask_fallback(sam_mask)

        # Spatial gating: clip mask to padded candidate bounding box
        if result is not None and candidate_box is not None:
            result = self._clip_to_candidate_box(
                result, candidate_box,
                expand=self._params["clip_expand"],
            )
        return result

    @staticmethod
    def _mask_solidity(mask: np.ndarray) -> float:
        """Compute solidity of a binary mask (area / convex hull area).

        Returns 0.0 if the mask is empty or has no valid contour.
        A clean wing mask typically has solidity > 0.6; a fragmented /
        checkerboard mask is much lower.
        """
        pts = np.column_stack(np.where(mask))
        if len(pts) < 3:
            return 0.0
        # cv2 convexHull expects (N,1,2) in (x,y) order
        hull = cv2.convexHull(pts[:, ::-1].reshape(-1, 1, 2).astype(np.int32))
        hull_area = cv2.contourArea(hull)
        if hull_area < 1:
            return 0.0
        return float(mask.sum()) / hull_area

    @staticmethod
    def _clip_to_candidate_box(
        mask: np.ndarray,
        candidate_box: Tuple[int, int, int, int],
        expand: float = 2.0,
    ) -> np.ndarray:
        """Zero out mask pixels outside an expanded candidate bounding box.

        The box is expanded by *expand* around its center so that the wing
        mask can grow beyond the raw CC box, but cannot leak far into
        neighboring quadrants.
        """
        bx1, by1, bx2, by2 = candidate_box
        box_w = bx2 - bx1
        box_h = by2 - by1
        cx = (bx1 + bx2) / 2.0
        cy = (by1 + by2) / 2.0
        half_w = box_w * expand / 2.0
        half_h = box_h * expand / 2.0
        h, w = mask.shape[:2]
        gx1 = max(0, int(cx - half_w))
        gy1 = max(0, int(cy - half_h))
        gx2 = min(w, int(cx + half_w))
        gy2 = min(h, int(cy + half_h))
        gate = np.zeros_like(mask, dtype=bool)
        gate[gy1:gy2, gx1:gx2] = True
        if isinstance(mask.flat[0], (np.bool_,)):
            return mask & gate
        return (mask.astype(bool) & gate).astype(mask.dtype)

    @staticmethod
    def _resolve_mask_overlaps(
        assigned_masks: Dict[str, Optional[np.ndarray]],
        assigned_centroids: Dict[str, Optional[Tuple[float, float]]],
    ) -> Dict[str, Optional[np.ndarray]]:
        """Resolve overlapping pixels between adjacent wing masks.

        Where two masks overlap, assign each pixel to the mask whose
        centroid is closer.
        """
        names = [q for q in QUADRANT_NAMES if assigned_masks[q] is not None]
        for i, q1 in enumerate(names):
            for q2 in names[i + 1:]:
                m1 = assigned_masks[q1]
                m2 = assigned_masks[q2]
                c1 = assigned_centroids[q1]
                c2 = assigned_centroids[q2]
                if m1 is None or m2 is None or c1 is None or c2 is None:
                    continue
                overlap = m1 & m2
                if not overlap.any():
                    continue
                ys, xs = np.where(overlap)
                d1 = np.hypot(xs - c1[0], ys - c1[1])
                d2 = np.hypot(xs - c2[0], ys - c2[1])
                m1[ys[d1 > d2], xs[d1 > d2]] = False
                m2[ys[d2 > d1], xs[d2 > d1]] = False
        return assigned_masks

    # ── Stage 5: Quadrant assignment ─────────────────────────────────────

    def _assign_candidates_to_quadrants(
        self,
        candidates: List[dict],
        cx_mid: int,
        cy_mid: int,
    ) -> Dict[str, List[dict]]:
        quadrants: Dict[str, List[dict]] = {q: [] for q in QUADRANT_NAMES}
        for c in candidates:
            cx, cy = c["centroid"]
            if cx <= cx_mid and cy <= cy_mid:
                quadrants["upper_left"].append(c)
            elif cx > cx_mid and cy <= cy_mid:
                quadrants["upper_right"].append(c)
            elif cx <= cx_mid and cy > cy_mid:
                quadrants["lower_left"].append(c)
            else:
                quadrants["lower_right"].append(c)
        return quadrants

    def _pick_best_candidate(
        self,
        candidates: List[dict],
        image_rgb: Optional[np.ndarray] = None,
        quadrant: Optional[str] = None,
    ) -> Optional[dict]:
        if not candidates:
            return None
        good = [c for c in candidates if c["solidity"] > 0.3]
        pool = good if good else candidates

        if image_rgb is None:
            return max(pool, key=lambda c: c["area"])

        def _score(c: dict) -> float:
            base = float(c["area"]) * (1.0 + 0.15 * max(0.0, c["solidity"] - 0.3))
            lens_penalty = self._lens_white_core_score(image_rgb, c["mask"])
            if quadrant == "lower_right":
                lens_penalty *= 1.35
            return base * (1.0 - 0.70 * lens_penalty)

        return max(pool, key=_score)

    # ── Stage 6: Bilateral symmetry ──────────────────────────────────────

    def _compute_color_hist(
        self, image_rgb: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        mask_u8 = mask.astype(np.uint8)
        hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _mirror_centroid(
        self, cx: float, cy: float, cx_mid: float, cy_mid: float,
        quadrant: str,
    ) -> Tuple[float, float]:
        return 2 * cx_mid - cx, cy

    def _recover_missing_wings(
        self,
        assigned_masks: Dict[str, Optional[np.ndarray]],
        assigned_centroids: Dict[str, Optional[Tuple[float, float]]],
        image_rgb: np.ndarray,
        img_bgr: np.ndarray,
        fg_mask: np.ndarray,
        shape: Tuple[int, int],
    ) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, Optional[Tuple[float, float]]]]:
        h, w = shape
        detected_centroids = [
            c for c in assigned_centroids.values() if c is not None
        ]
        if not detected_centroids:
            return assigned_masks, assigned_centroids

        center_cx = float(np.mean([c[0] for c in detected_centroids]))
        center_cy = float(np.mean([c[1] for c in detected_centroids]))

        total = h * w

        for qname in QUADRANT_NAMES:
            if assigned_masks[qname] is not None:
                continue

            pred_cx, pred_cy = None, None
            target_area = None

            mirror_q = MIRROR_PAIRS[qname]
            vert_q = VERTICAL_PAIRS[qname]

            mirror_c = assigned_centroids[mirror_q]
            mirror_m = assigned_masks[mirror_q]
            vert_c = assigned_centroids[vert_q]
            vert_m = assigned_masks[vert_q]

            if mirror_c is not None:
                mcx, mcy = mirror_c
                pred_cx, pred_cy = self._mirror_centroid(
                    mcx, mcy, center_cx, center_cy, mirror_q
                )
                if mirror_m is not None:
                    target_area = int(mirror_m.sum())
            elif vert_c is not None:
                vcx, vcy = vert_c
                pred_cx = vcx
                pred_cy = 2 * center_cy - vcy
                if vert_m is not None:
                    target_area = int(vert_m.sum())
            else:
                is_left = "left" in qname
                is_upper = "upper" in qname
                pred_cx = w * 0.25 if is_left else w * 0.75
                pred_cy = h * 0.25 if is_upper else h * 0.75

            pred_cx = max(10, min(w - 10, pred_cx))
            pred_cy = max(10, min(h - 10, pred_cy))

            ref_mask = mirror_m if mirror_m is not None else vert_m

            sam_mask = self._sam_segment_at_point(
                pred_cx, pred_cy, fg_mask, target_area=target_area,
            )
            if sam_mask is not None:
                mask = self._mask_from_sam(sam_mask, img_bgr)
                if mask is not None:
                    if ref_mask is not None:
                        mask = self._apply_loose_reference_gate(
                            mask, ref_mask, pred_cx, pred_cy, (h, w)
                        )
                    mask_area = mask.sum()
                    if self.min_wing_area_frac * total < mask_area < self.max_wing_area_frac * total:
                        assigned_masks[qname] = mask
                        ys, xs = np.where(mask)
                        assigned_centroids[qname] = (float(xs.mean()), float(ys.mean()))

            # Grid re-prompting: if mirror-based recovery failed, try a
            # 3×3 grid of SAM point prompts around the predicted centroid.
            if assigned_masks[qname] is not None:
                continue

            # Identify mirror wing for color scoring
            good_q = mirror_q
            good_mask = assigned_masks.get(mirror_q)
            if good_mask is None:
                good_q = vert_q
                good_mask = assigned_masks.get(vert_q)

            offsets = [(-0.05, -0.05), (0, -0.05), (0.05, -0.05),
                       (-0.05, 0),     (0, 0),     (0.05, 0),
                       (-0.05, 0.05),  (0, 0.05),  (0.05, 0.05)]
            best_grid_mask = None
            best_grid_corr = -1.0
            for dx_frac, dy_frac in offsets:
                gx = pred_cx + dx_frac * w
                gy = pred_cy + dy_frac * h
                gx = max(10, min(w - 10, gx))
                gy = max(10, min(h - 10, gy))
                sam_grid = self._sam_segment_at_point(
                    gx, gy, fg_mask, target_area=target_area,
                )
                if sam_grid is None:
                    continue
                grid_mask = self._mask_from_sam(sam_grid, img_bgr)
                if grid_mask is None:
                    continue
                grid_area = grid_mask.sum()
                if not (self.min_wing_area_frac * total < grid_area < self.max_wing_area_frac * total):
                    continue
                if good_mask is not None:
                    grid_hist = self._compute_color_hist(image_rgb, grid_mask)
                    good_hist = self._compute_color_hist(image_rgb, good_mask)
                    grid_corr = cv2.compareHist(
                        grid_hist.astype(np.float32),
                        good_hist.astype(np.float32),
                        cv2.HISTCMP_CORREL,
                    )
                    if grid_corr > best_grid_corr:
                        best_grid_corr = grid_corr
                        best_grid_mask = grid_mask
                else:
                    # No reference wing — accept largest valid mask
                    if best_grid_mask is None or grid_area > best_grid_mask.sum():
                        best_grid_mask = grid_mask

            if best_grid_mask is not None:
                accept = (good_mask is None) or (best_grid_corr > self.symmetry_color_thresh)
                if accept:
                    assigned_masks[qname] = best_grid_mask
                    ys, xs = np.where(best_grid_mask)
                    assigned_centroids[qname] = (float(xs.mean()), float(ys.mean()))

        return assigned_masks, assigned_centroids

    def _validate_with_symmetry(
        self,
        assigned_masks: Dict[str, Optional[np.ndarray]],
        assigned_centroids: Dict[str, Optional[Tuple[float, float]]],
        image_rgb: np.ndarray,
        img_bgr: np.ndarray,
        fg_mask: np.ndarray,
        shape: Tuple[int, int],
        quadrant_candidates: Optional[Dict[str, List[dict]]] = None,
    ) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, Optional[Tuple[float, float]]]]:
        h, w = shape
        total = h * w

        for q_left, q_right in [("upper_left", "upper_right"),
                                ("lower_left", "lower_right")]:
            m_left = assigned_masks[q_left]
            m_right = assigned_masks[q_right]

            if m_left is None or m_right is None:
                continue

            area_left = m_left.sum()
            area_right = m_right.sum()
            if area_left == 0 or area_right == 0:
                continue

            area_ratio = area_left / area_right
            area_ok = (
                self.symmetry_area_ratio_range[0]
                <= area_ratio
                <= self.symmetry_area_ratio_range[1]
            )

            hist_left = self._compute_color_hist(image_rgb, m_left)
            hist_right = self._compute_color_hist(image_rgb, m_right)
            color_corr = cv2.compareHist(
                hist_left.astype(np.float32),
                hist_right.astype(np.float32),
                cv2.HISTCMP_CORREL,
            )
            color_ok = color_corr > self.symmetry_color_thresh

            # Color is the primary prior for left-right consistency.
            if color_ok and (area_ok or (0.2 <= area_ratio <= 5.0)):
                continue

            fg_bool = fg_mask > 0
            overlap_left = np.count_nonzero(m_left & fg_bool) / (area_left + 1e-6)
            overlap_right = np.count_nonzero(m_right & fg_bool) / (area_right + 1e-6)

            lens_left = self._lens_white_core_score(image_rgb, m_left)
            lens_right = self._lens_white_core_score(image_rgb, m_right)

            if not color_ok:
                if lens_left > lens_right + 0.08:
                    bad_q, good_q = q_left, q_right
                elif lens_right > lens_left + 0.08:
                    bad_q, good_q = q_right, q_left
                elif overlap_left < overlap_right - 0.10:
                    bad_q, good_q = q_left, q_right
                elif overlap_right < overlap_left - 0.10:
                    bad_q, good_q = q_right, q_left
                elif area_left > area_right:
                    bad_q, good_q = q_left, q_right
                else:
                    bad_q, good_q = q_right, q_left
            elif not area_ok:
                if area_left > area_right:
                    bad_q, good_q = q_left, q_right
                else:
                    bad_q, good_q = q_right, q_left
            else:
                continue

            # Try alternative candidates from the same quadrant
            replaced = False
            if quadrant_candidates is not None:
                alts = quadrant_candidates.get(bad_q, [])
                for alt in sorted(alts, key=lambda c: c["area"], reverse=True):
                    alt_cx, alt_cy = alt["centroid"]
                    alt_c = assigned_centroids.get(bad_q)
                    if alt_c is not None:
                        if abs(alt_cx - alt_c[0]) < 5 and abs(alt_cy - alt_c[1]) < 5:
                            continue
                    sam_alt = self._sam_segment_at_point(
                        alt_cx, alt_cy, fg_mask, target_area=alt["area"],
                    )
                    if sam_alt is None:
                        continue
                    alt_mask = self._mask_from_sam(sam_alt, img_bgr)
                    if alt_mask is None:
                        continue
                    alt_area = alt_mask.sum()
                    if not (self.min_wing_area_frac * total < alt_area < self.max_wing_area_frac * total):
                        continue
                    alt_hist = self._compute_color_hist(image_rgb, alt_mask)
                    good_hist = self._compute_color_hist(
                        image_rgb, assigned_masks[good_q]
                    )
                    alt_corr = cv2.compareHist(
                        alt_hist.astype(np.float32),
                        good_hist.astype(np.float32),
                        cv2.HISTCMP_CORREL,
                    )
                    if alt_corr > max(color_corr, self.symmetry_color_thresh):
                        assigned_masks[bad_q] = alt_mask
                        ys, xs = np.where(alt_mask)
                        assigned_centroids[bad_q] = (
                            float(xs.mean()), float(ys.mean())
                        )
                        replaced = True
                        break

            if replaced:
                continue

            # Mirror-based re-segmentation
            good_cx, good_cy = assigned_centroids[good_q]
            det_centroids = [
                c for c in assigned_centroids.values() if c is not None
            ]
            ctr_cx = float(np.mean([c[0] for c in det_centroids]))
            ctr_cy = float(np.mean([c[1] for c in det_centroids]))

            pred_cx, pred_cy = self._mirror_centroid(
                good_cx, good_cy, ctr_cx, ctr_cy, good_q
            )
            pred_cx = max(10, min(w - 10, pred_cx))
            pred_cy = max(10, min(h - 10, pred_cy))

            good_mask = assigned_masks[good_q]
            target_area = int(good_mask.sum()) if good_mask is not None else None
            sam_new = self._sam_segment_at_point(
                pred_cx, pred_cy, fg_mask, target_area=target_area,
            )
            if sam_new is not None:
                new_mask = self._mask_from_sam(sam_new, img_bgr)
                if new_mask is None:
                    continue
                if good_mask is not None:
                    new_mask = self._apply_loose_reference_gate(
                        new_mask, good_mask, pred_cx, pred_cy, (h, w)
                    )

                new_area = new_mask.sum()
                if self.min_wing_area_frac * total < new_area < self.max_wing_area_frac * total:
                    new_hist = self._compute_color_hist(image_rgb, new_mask)
                    good_hist = self._compute_color_hist(
                        image_rgb, assigned_masks[good_q]
                    )
                    new_corr = cv2.compareHist(
                        new_hist.astype(np.float32),
                        good_hist.astype(np.float32),
                        cv2.HISTCMP_CORREL,
                    )
                    if new_corr > max(color_corr, self.symmetry_color_thresh):
                        assigned_masks[bad_q] = new_mask
                        ys, xs = np.where(new_mask)
                        assigned_centroids[bad_q] = (
                            float(xs.mean()), float(ys.mean())
                        )
                    elif new_corr < self.symmetry_color_thresh:
                        assigned_masks[bad_q] = None
                        assigned_centroids[bad_q] = None

        return assigned_masks, assigned_centroids

    # ── Stage 8: Final quality validation ────────────────────────────────

    def _validate_final_quality(
        self,
        assigned_masks: Dict[str, Optional[np.ndarray]],
        image_rgb: np.ndarray,
        fg_mask: np.ndarray,
    ) -> bool:
        """Check that all 4 masks look like valid, distinct wings.

        Returns True if the set passes all checks, False if the image
        should be skipped.  Four criteria:

        1. **Bounding-box non-overlap** – no two wing bboxes should have
           IoU > 0.7 (indicates the same wing detected in two quadrants).
        2. **Foreground overlap** – each mask must overlap ≥10% with the
           original foreground detection.
        3. **Hollow-center / lens check** – reject masks whose center
           region is mostly bright (V > 200) and unsaturated (S < 30),
           which indicates a lens or petri dish rather than a wing.
        4. **Left-right color similarity** – mirror pairs must not be
           anti-correlated (corr > -0.2).
        """
        # Need all 4 masks present
        if any(assigned_masks[q] is None for q in QUADRANT_NAMES):
            return True  # let the 4-wing gate handle missing wings

        # --- 1. Bbox overlap check ---
        bboxes: Dict[str, Tuple[int, int, int, int]] = {}
        for q in QUADRANT_NAMES:
            ys, xs = np.where(assigned_masks[q])
            bboxes[q] = (int(xs.min()), int(ys.min()),
                         int(xs.max()), int(ys.max()))

        names = list(QUADRANT_NAMES)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                q1, q2 = names[i], names[j]
                b1, b2 = bboxes[q1], bboxes[q2]
                ix1 = max(b1[0], b2[0])
                iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2])
                iy2 = min(b1[3], b2[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter == 0:
                    continue
                a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                iou = inter / (a1 + a2 - inter + 1e-6)
                if iou > 0.7:
                    return False

        # --- 2. Foreground overlap check ---
        fg_bool = fg_mask > 0
        for q in QUADRANT_NAMES:
            mask_area = int(assigned_masks[q].sum())
            if mask_area == 0:
                return False
            fg_overlap = int((assigned_masks[q] & fg_bool).sum())
            if fg_overlap / (mask_area + 1e-6) < 0.1:
                return False

        # --- 3. Hollow-center / lens check ---
        # A lens or petri dish has a bright, unsaturated center (white glass).
        # Real wings have color (saturation) throughout.
        for q in QUADRANT_NAMES:
            m = assigned_masks[q]
            lens_score = self._lens_white_core_score(image_rgb, m)
            lens_thresh = 0.55 if q == "lower_right" else 0.62
            if lens_score > lens_thresh:
                return False

        # --- 4. Left-right color similarity ---
        for left, right in [("upper_left", "upper_right"),
                            ("lower_left", "lower_right")]:
            h1 = self._compute_color_hist(image_rgb, assigned_masks[left])
            h2 = self._compute_color_hist(image_rgb, assigned_masks[right])
            corr = float(cv2.compareHist(
                h1.reshape(-1, 1).astype(np.float32),
                h2.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL,
            ))
            if corr < max(self.symmetry_color_thresh, 0.05):
                return False

        # --- 5. Wing-likeness check ---
        # Reject masks that look like non-wing artifacts (color checker,
        # ruler) based on hue entropy and shape.  Wings concentrate color
        # in a few hue bins; color checkers spread across many.
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        for q in QUADRANT_NAMES:
            m = assigned_masks[q]
            hue_vals = hsv[:, :, 0][m]
            if len(hue_vals) == 0:
                return False
            # Hue entropy — wings: low (2-5 dominant bins), checker: high
            hue_hist = np.histogram(hue_vals, bins=18, range=(0, 180))[0]
            hue_prob = hue_hist / (hue_hist.sum() + 1e-6)
            hue_entropy = -float(np.sum(
                hue_prob * np.log2(hue_prob + 1e-10)
            ))
            n_sig_bins = int((hue_prob > 0.03).sum())
            if hue_entropy > 3.5 and n_sig_bins >= 10:
                logger.debug(
                    "Mask %s rejected: high hue entropy %.2f (%d bins) — "
                    "likely color checker",
                    q, hue_entropy, n_sig_bins,
                )
                return False

            # Extreme aspect ratio — rulers/scale bars
            ys, xs = np.where(m)
            mask_w = int(xs.max()) - int(xs.min()) + 1
            mask_h = int(ys.max()) - int(ys.min()) + 1
            mask_aspect = max(mask_w, mask_h) / (min(mask_w, mask_h) + 1e-6)
            if mask_aspect > 4.0:
                logger.debug(
                    "Mask %s rejected: extreme aspect %.1f — likely ruler",
                    q, mask_aspect,
                )
                return False

        return True

    # ── Crop extraction ──────────────────────────────────────────────────

    @staticmethod
    def _sample_background_color(
        crop_bgr: np.ndarray,
        mask_crop: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Compute the median LAB color of padding pixels (outside mask).

        Returns a (3,) float64 array in LAB space, or None if insufficient
        background pixels are available.
        """
        bg_pixels = crop_bgr[~mask_crop]
        if len(bg_pixels) < 20:
            return None
        # Sub-sample for speed (max 5000 pixels)
        if len(bg_pixels) > 5000:
            idx = np.random.default_rng(0).choice(
                len(bg_pixels), 5000, replace=False,
            )
            bg_pixels = bg_pixels[idx]
        # Reshape to (N,1,3) for cvtColor
        pixels_3d = bg_pixels.reshape(-1, 1, 3).astype(np.uint8)
        lab = cv2.cvtColor(pixels_3d, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return np.median(lab.astype(np.float64), axis=0)

    @staticmethod
    def _classify_bg_pixels(
        crop_bgr: np.ndarray,
        mask_crop: np.ndarray,
        bg_type: str,
    ) -> np.ndarray:
        """Return a boolean map of pixels that look like the background.

        Combines per-bg-type HSV rules with a LAB-distance check against
        the actual sampled background colour from the padding region.
        """
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        # HSV rules
        if bg_type == "green":
            is_bg = cv2.inRange(hsv, (25, 40, 40), (90, 255, 255)).astype(bool)
        elif bg_type == "white":
            is_bg = (hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 30)
        else:  # gray
            is_bg = (hsv[:, :, 1] < 25) & (hsv[:, :, 2] > 140) & (hsv[:, :, 2] < 220)

        # LAB-distance fallback
        bg_lab = WingSegmenter._sample_background_color(crop_bgr, mask_crop)
        if bg_lab is not None:
            crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(
                np.float64
            )
            diff = crop_lab - bg_lab[np.newaxis, np.newaxis, :]
            dist = np.sqrt((diff ** 2).sum(axis=2))
            is_bg = is_bg | (dist < 30.0)

        return is_bg

    @staticmethod
    def _remove_background_fringe(
        crop_bgr: np.ndarray,
        mask_crop: np.ndarray,
        bg_type: str,
        erode_px: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Remove background-coloured fringe from the mask boundary.

        Two-pass strategy:
        1. **Mask pass** — shrink the mask by removing boundary pixels that
           are background-coloured (HSV rules + LAB-distance fallback).
           Only a thin band (*erode_px* wide) at the mask edge is examined;
           interior pixels are never touched.
        2. **Paint pass** — any remaining background-coloured pixels inside
           the (updated) mask within a slightly wider band are painted black
           in the crop image.  This catches sub-pixel blending artefacts
           without further shrinking the mask.

        Returns
        -------
        mask_crop : np.ndarray (bool)
            Refined mask with fringe pixels removed.
        crop_bgr : np.ndarray
            Crop with fringe pixels painted to (0, 0, 0).
        """
        if erode_px <= 0:
            return mask_crop, crop_bgr

        is_bg = WingSegmenter._classify_bg_pixels(crop_bgr, mask_crop, bg_type)

        # --- Pass 1: remove background-coloured boundary from the mask ---
        mask_u8 = mask_crop.astype(np.uint8)
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
        )
        eroded = cv2.erode(mask_u8, k, iterations=1)
        boundary = mask_u8.astype(bool) & ~eroded.astype(bool)

        if boundary.any():
            fringe_to_remove = boundary & is_bg
            mask_crop = mask_crop.copy()
            mask_crop[fringe_to_remove] = False

        # --- Pass 2: paint remaining bg-coloured pixels near edge to black ---
        # Use a slightly wider band (erode_px + 2) so we catch blending.
        paint_px = erode_px + 2
        k2 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * paint_px + 1, 2 * paint_px + 1)
        )
        eroded2 = cv2.erode(mask_crop.astype(np.uint8), k2, iterations=1)
        paint_band = mask_crop & ~eroded2.astype(bool)
        paint_targets = paint_band & is_bg
        if paint_targets.any():
            crop_bgr = crop_bgr.copy()
            crop_bgr[paint_targets] = 0

        return mask_crop, crop_bgr

    def _extract_crop(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        bg_type: str = "green",
        fringe_erode_px: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        h, w = image_bgr.shape[:2]
        ys, xs = np.where(mask)
        y1 = max(0, int(ys.min()) - self.padding)
        y2 = min(h, int(ys.max()) + 1 + self.padding)
        x1 = max(0, int(xs.min()) - self.padding)
        x2 = min(w, int(xs.max()) + 1 + self.padding)

        crop = image_bgr[y1:y2, x1:x2].copy()
        mask_crop = mask[y1:y2, x1:x2]

        if fringe_erode_px > 0:
            mask_crop, crop = self._remove_background_fringe(
                crop, mask_crop, bg_type, fringe_erode_px,
            )

        crop[~mask_crop] = 0

        return crop, mask_crop, (x1, y1, x2, y2)

    # ── Crop standardization ─────────────────────────────────────────────

    @staticmethod
    def standardize_crops(
        results: List["SegmentationResult"],
        canvas_size: Tuple[int, int] = (512, 512),
        reference_genus: Optional[str] = None,
        margin: float = 0.9,
        norm_long_side: int = 1024,
    ) -> Tuple[List["SegmentationResult"], float]:
        """Resize all wing crops by a single global scale factor onto a
        fixed-size black canvas, preserving relative size differences.

        Crops are extracted at native camera resolution, so this method
        first maps every mask bounding-box into a common *normalised*
        coordinate system (longest image side = ``norm_long_side`` px,
        matching the pipeline's SAM pre-processing).  The scale factor is
        derived in that space and then applied per-crop.

        Parameters
        ----------
        results : list of SegmentationResult
            Should be pre-filtered to a single imaging condition (e.g.
            standard dorsal only) so pixel sizes are comparable.
        canvas_size : (width, height)
            Output canvas dimensions.
        reference_genus : str or None
            If set, derive the scale factor from the largest *wing content*
            among results whose genus matches (case-insensitive).
            Heliconius wings will fill the canvas; other genera stay
            proportionally smaller.  If None, the global max across all
            results is used.
        margin : float, default 0.9
            Fraction of the canvas the reference wing may occupy (0–1).
            1.0 = edge-to-edge, 0.9 = 10 % border.
        norm_long_side : int, default 1024
            Reference resolution (longest side) used by the segmentation
            pipeline.  Mask bounding-boxes are converted to this space
            before computing the scale factor.

        Returns
        -------
        results : same list, with crop/mask arrays replaced in-place
        global_scale : the single scale factor applied (in normalised space)
        """
        canvas_w, canvas_h = canvas_size

        # --- Pass 1: measure mask bboxes in normalised space -------------
        ref_heights, ref_widths = [], []
        all_heights, all_widths = [], []

        for r in results:
            img_h, img_w = r.image_shape[:2]
            norm = norm_long_side / max(img_h, img_w)
            genus = _genus_from_path(r.path)
            for wing in r.wings.values():
                if wing is None:
                    continue
                ys, xs = np.where(wing.mask)
                if len(ys) == 0:
                    continue
                bh = (int(ys.max()) - int(ys.min()) + 1) * norm
                bw = (int(xs.max()) - int(xs.min()) + 1) * norm
                all_heights.append(bh)
                all_widths.append(bw)
                if reference_genus is None or genus.lower() == reference_genus.lower():
                    ref_heights.append(bh)
                    ref_widths.append(bw)

        if not all_heights:
            return results, 1.0

        # Fall back to global set if no reference genus crops found
        if not ref_heights:
            ref_heights, ref_widths = all_heights, all_widths

        # Use 95th percentile to ignore outlier masks (rulers, colour
        # checkers).  Wings above this just get centre-cropped.
        ref_h = float(np.percentile(ref_heights, 90))
        ref_w = float(np.percentile(ref_widths, 90))
        usable_w = canvas_w * margin
        usable_h = canvas_h * margin
        global_scale = min(usable_w / ref_w, usable_h / ref_h)

        # --- Pass 2: tight-crop, scale, place on canvas ------------------
        for r in results:
            img_h, img_w = r.image_shape[:2]
            norm = norm_long_side / max(img_h, img_w)
            # per-pixel scale: global_scale works in normalised space,
            # multiply by norm to convert native pixels → normalised → canvas
            px_scale = global_scale * norm

            for qname, wing in r.wings.items():
                if wing is None:
                    continue
                # Tight-crop to mask bounding box (removes padding)
                ys, xs = np.where(wing.mask)
                if len(ys) == 0:
                    continue
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                tight_crop = wing.crop[y1:y2, x1:x2]
                tight_mask = wing.mask[y1:y2, x1:x2]

                wing.crop = _place_on_canvas(
                    tight_crop, px_scale, canvas_h, canvas_w, is_mask=False,
                )
                wing.mask = _place_on_canvas(
                    tight_mask, px_scale, canvas_h, canvas_w, is_mask=True,
                )

        return results, global_scale

    # ── Diagnostic helper ─────────────────────────────────────────────────

    def _debug_segment_quadrant(
        self,
        path: str,
        quadrant: str = "upper_right",
    ) -> dict:
        """Run the per-quadrant pipeline and return intermediate masks.

        Returns a dict with keys:
            img_work, fg_mask, candidate_mask, candidate_box,
            sam_mask_raw, local_thresh_mask, iou, code_path,
            edge_band, confident_bg, sam_filled, final_mask
        Any key may be None if that stage was not reached.
        """
        import torch

        img = cv2.imread(path)
        if img is None:
            return {"error": "cv2.imread returned None"}

        orig_h, orig_w = img.shape[:2]
        long_side = max(orig_h, orig_w)
        if long_side > 1024:
            scale = 1024 / long_side
            work_w, work_h = int(orig_w * scale), int(orig_h * scale)
            img_work = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            img_work = img
            work_h, work_w = orig_h, orig_w

        rgb_work = cv2.cvtColor(img_work, cv2.COLOR_BGR2RGB)
        condition = self._detect_imaging_condition(path, img_bgr=img)
        profile = _CONDITION_PROFILES[condition]
        effective_bg_mode = profile["bg_mode"]

        # Stage 1
        fg_mask = self._detect_foreground(img_work, mode=effective_bg_mode)

        # Stage 2
        candidates = self._find_wing_candidates(fg_mask, (work_h, work_w))
        candidates = [c for c in candidates if not self._is_artifact(c, rgb_work)]

        # Stage 3
        cx_mid, cy_mid = self._detect_quadrant_center(
            fg_mask, (work_h, work_w), candidates,
        )

        # Stage 4
        quadrants = self._assign_candidates_to_quadrants(candidates, cx_mid, cy_mid)
        best = self._pick_best_candidate(
            quadrants[quadrant], image_rgb=rgb_work, quadrant=quadrant,
        )

        info = {
            "img_work": img_work,
            "rgb_work": rgb_work,
            "fg_mask": fg_mask,
            "candidate_mask": None,
            "candidate_box": None,
            "sam_mask_raw": None,
            "local_thresh_mask": None,
            "iou": None,
            "code_path": None,
            "edge_band": None,
            "confident_bg": None,
            "sam_filled": None,
            "final_mask": None,
            "clip_box_gate": None,
        }

        if best is None:
            info["error"] = f"No candidate found for {quadrant}"
            return info

        cand_cx, cand_cy = best["centroid"]
        cand_mask = best["mask"]
        cand_ys, cand_xs = np.where(cand_mask)
        cand_box = (int(cand_xs.min()), int(cand_ys.min()),
                    int(cand_xs.max()), int(cand_ys.max()))
        info["candidate_mask"] = cand_mask
        info["candidate_box"] = cand_box

        # Stage 5: SAM
        self._ensure_model_loaded()
        with torch.no_grad():
            self.predictor.set_image(rgb_work)

        sam_mask = self._sam_segment_at_point(
            cand_cx, cand_cy, fg_mask, target_area=best["area"],
            candidate_box=cand_box, candidate_mask=cand_mask,
        )
        info["sam_mask_raw"] = sam_mask

        if sam_mask is None:
            info["error"] = "SAM returned None"
            return info

        # Replicate _mask_from_sam internals for diagnostics
        ys, xs = np.where(sam_mask)
        sam_area = len(ys)
        sam_solidity = self._mask_solidity(sam_mask)
        sam_is_fragmented = sam_solidity < 0.4
        info["sam_solidity"] = sam_solidity
        info["sam_is_fragmented"] = sam_is_fragmented

        h, w = img_work.shape[:2]
        pad = max(10, int(min(h, w) * 0.02))
        bbox = (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + 1 + pad),
            min(h, int(ys.max()) + 1 + pad),
        )

        local_mask = self._local_threshold_mask(img_work, bbox, sam_mask)
        info["local_thresh_mask"] = local_mask

        if local_mask is not None:
            overlap = (local_mask & sam_mask).sum()
            iou = overlap / (local_mask.sum() + sam_area - overlap + 1e-6)
            info["iou"] = float(iou)

            frag_tag = " [FRAGMENTED→local thresh]" if sam_is_fragmented else ""
            if iou > 0.5 and not sam_is_fragmented:
                info["code_path"] = "iou>0.5: loose fusion"
            elif iou > 0.3 and not sam_is_fragmented:
                info["code_path"] = "iou 0.3-0.5: SAM-primary edge subtract"
                sam_filled = self._sam_mask_fallback(sam_mask)
                info["sam_filled"] = sam_filled
                if sam_filled is not None:
                    edge_band = cv2.dilate(
                        sam_filled.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
                    ) - cv2.erode(
                        sam_filled.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                    )
                    info["edge_band"] = edge_band
                    local_bg = ~local_mask
                    confident_bg = edge_band.astype(bool) & local_bg
                    info["confident_bg"] = confident_bg
            elif sam_is_fragmented:
                info["code_path"] = f"solidity={sam_solidity:.3f}: fragmented SAM → local threshold"
            else:
                info["code_path"] = f"iou<0.3: fallback (local_area/sam={local_mask.sum()/sam_area:.2f})"
        else:
            info["code_path"] = "local_thresh=None: SAM fallback"

        # Run _mask_from_sam for the actual final mask
        info["final_mask"] = self._mask_from_sam(sam_mask, img_work, candidate_box=cand_box)

        # Clip box gate for visualization
        if cand_box is not None:
            gate = np.zeros((h, w), dtype=bool)
            bx1, by1, bx2, by2 = cand_box
            box_w = bx2 - bx1
            box_h = by2 - by1
            ccx = (bx1 + bx2) / 2.0
            ccy = (by1 + by2) / 2.0
            half_w = box_w * 2.0 / 2.0
            half_h = box_h * 2.0 / 2.0
            gx1 = max(0, int(ccx - half_w))
            gy1 = max(0, int(ccy - half_h))
            gx2 = min(w, int(ccx + half_w))
            gy2 = min(h, int(ccy + half_h))
            gate[gy1:gy2, gx1:gx2] = True
            info["clip_box_gate"] = gate

        return info

    # ── Main pipeline ────────────────────────────────────────────────────

    def segment_image(
        self, path: str, flip_right: bool = False,
        bg_mode: Optional[str] = None,
    ) -> SegmentationResult:
        t0 = time.perf_counter()

        try:
            img = cv2.imread(path)
            if img is None:
                return self._error_result(path, t0, "cv2.imread returned None")

            orig_h, orig_w = img.shape[:2]
            if orig_h > orig_w:
                return self._error_result(
                    path, t0, "rotated (height > width), skipped",
                    shape=(orig_h, orig_w),
                )

            # Determine imaging condition and load profile
            condition = self._detect_imaging_condition(path, img_bgr=img)
            profile = _CONDITION_PROFILES[condition]
            effective_bg_mode = bg_mode if bg_mode is not None else profile["bg_mode"]
            cond_min_area = profile["min_wing_area_frac"]
            cond_max_area = profile["max_wing_area_frac"]
            fringe_erode_px = profile["fringe_erode_px"]

            long_side = max(orig_h, orig_w)
            if long_side > 1024:
                scale = 1024 / long_side
                work_w, work_h = int(orig_w * scale), int(orig_h * scale)
                img_work = cv2.resize(
                    img, (work_w, work_h), interpolation=cv2.INTER_AREA
                )
            else:
                scale = 1.0
                work_w, work_h = orig_w, orig_h
                img_work = img
            rgb_work = cv2.cvtColor(img_work, cv2.COLOR_BGR2RGB)

            # Stage 1: Detect foreground
            fg_mask = self._detect_foreground(img_work, mode=effective_bg_mode)

            # Stage 2: Find wing candidate centroids
            candidates = self._find_wing_candidates(fg_mask, (work_h, work_w))

            # Stage 2b: Pre-filter artifacts
            candidates = [
                c for c in candidates
                if not self._is_artifact(c, rgb_work)
            ]

            # If candidate evidence is weak, evaluate alternate background modes
            # and keep the branch with better quadrant coverage + color coherence.
            if len(candidates) < 4:
                detected_bg = self._classify_background(img_work)
                # Try all modes except the one already used
                tried = {detected_bg} if effective_bg_mode == "auto" else {effective_bg_mode}
                alt_modes = [m for m in ("green", "gray", "white", "clahe") if m not in tried]

                best_score = self._score_candidate_branch(
                    candidates, (work_h, work_w), rgb_work
                )
                best_fg = fg_mask
                best_candidates = candidates

                for alt_mode in alt_modes:
                    fg_alt = self._detect_foreground(img_work, mode=alt_mode)
                    candidates_alt = self._find_wing_candidates(fg_alt, (work_h, work_w))
                    candidates_alt = [
                        c for c in candidates_alt
                        if not self._is_artifact(c, rgb_work)
                    ]
                    alt_score = self._score_candidate_branch(
                        candidates_alt, (work_h, work_w), rgb_work
                    )
                    if alt_score > best_score + 0.1:
                        best_score = alt_score
                        best_fg = fg_alt
                        best_candidates = candidates_alt

                fg_mask = best_fg
                candidates = best_candidates

            # Stage 3: Detect quadrant center from body/foreground
            cx_mid, cy_mid = self._detect_quadrant_center(
                fg_mask, (work_h, work_w), candidates,
            )

            # Stage 4: Assign candidates to quadrants
            quadrants = self._assign_candidates_to_quadrants(
                candidates, cx_mid, cy_mid,
            )

            # Stage 5: SAM localization → local threshold masking
            self._ensure_model_loaded()
            with torch.no_grad():
                self.predictor.set_image(rgb_work)

            assigned_masks: Dict[str, Optional[np.ndarray]] = {
                q: None for q in QUADRANT_NAMES
            }
            assigned_centroids: Dict[str, Optional[Tuple[float, float]]] = {
                q: None for q in QUADRANT_NAMES
            }

            total = work_h * work_w
            for qname in QUADRANT_NAMES:
                best = self._pick_best_candidate(
                    quadrants[qname], image_rgb=rgb_work, quadrant=qname
                )
                if best is None:
                    continue
                cand_cx, cand_cy = best["centroid"]
                cv_area = best["area"]
                # Derive bounding box from the candidate CC mask
                cand_mask = best["mask"]
                cand_ys, cand_xs = np.where(cand_mask)
                cand_box = (int(cand_xs.min()), int(cand_ys.min()),
                            int(cand_xs.max()), int(cand_ys.max()))
                sam_mask = self._sam_segment_at_point(
                    cand_cx, cand_cy, fg_mask, target_area=cv_area,
                    candidate_box=cand_box,
                    candidate_mask=cand_mask,
                )
                if sam_mask is None:
                    continue
                mask = self._mask_from_sam(
                    sam_mask, img_work, candidate_box=cand_box,
                )
                if mask is not None:
                    mask_area = mask.sum()
                    if cond_min_area * total < mask_area < cond_max_area * total:
                        assigned_masks[qname] = mask
                        ys, xs = np.where(mask)
                        assigned_centroids[qname] = (
                            float(xs.mean()), float(ys.mean())
                        )

            # Stage 5b: Resolve overlaps between masks
            assigned_masks = self._resolve_mask_overlaps(
                assigned_masks, assigned_centroids,
            )

            # Stage 6: Validate ALL pairs with bilateral symmetry
            assigned_masks, assigned_centroids = self._validate_with_symmetry(
                assigned_masks, assigned_centroids,
                rgb_work, img_work, fg_mask, (work_h, work_w),
                quadrant_candidates=quadrants,
            )

            # Stage 7: Recover missing wings via symmetry + SAM
            n_found = sum(1 for m in assigned_masks.values() if m is not None)
            if n_found < 4:
                assigned_masks, assigned_centroids = self._recover_missing_wings(
                    assigned_masks, assigned_centroids,
                    rgb_work, img_work, fg_mask, (work_h, work_w),
                )

            # Stage 8a: Final quality validation — bbox overlap + color
            n_found = sum(1 for m in assigned_masks.values() if m is not None)
            if n_found == 4:
                if not self._validate_final_quality(assigned_masks, rgb_work, fg_mask):
                    assigned_masks = {q: None for q in QUADRANT_NAMES}
                    assigned_centroids = {q: None for q in QUADRANT_NAMES}

            # Stage 8b: Accept 3/4 wings if the found wings are high quality
            n_found = sum(1 for m in assigned_masks.values() if m is not None)
            if n_found < 3:
                assigned_masks = {q: None for q in QUADRANT_NAMES}
                assigned_centroids = {q: None for q in QUADRANT_NAMES}
            elif n_found == 3:
                # Check that present L-R pairs pass color correlation
                accept_3 = True
                for ql, qr in [("upper_left", "upper_right"),
                                ("lower_left", "lower_right")]:
                    if assigned_masks[ql] is not None and assigned_masks[qr] is not None:
                        corr = self._pair_color_corr(
                            rgb_work, assigned_masks[ql], assigned_masks[qr],
                        )
                        if corr < self.symmetry_color_thresh:
                            accept_3 = False
                            break
                if not accept_3:
                    assigned_masks = {q: None for q in QUADRANT_NAMES}
                    assigned_centroids = {q: None for q in QUADRANT_NAMES}
            # n_found == 4 already validated by Stage 8a

            # Stage 9: Upscale masks and extract crops
            bg_detected = self._classify_background(img_work)
            wings = {}
            for qname in QUADRANT_NAMES:
                mask_small = assigned_masks[qname]
                if mask_small is None:
                    wings[qname] = None
                    continue

                if scale < 1.0:
                    mask_full = cv2.resize(
                        mask_small.astype(np.uint8), (orig_w, orig_h),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                else:
                    mask_full = mask_small

                crop, mask_crop, bbox = self._extract_crop(
                    img, mask_full,
                    bg_type=bg_detected,
                    fringe_erode_px=fringe_erode_px,
                )

                if flip_right and qname in ("upper_right", "lower_right"):
                    crop = cv2.flip(crop, 1)
                    mask_crop = np.flip(mask_crop, axis=1).copy()

                centroid = assigned_centroids[qname]
                if centroid is not None and scale < 1.0:
                    centroid = (centroid[0] / scale, centroid[1] / scale)

                wings[qname] = WingResult(
                    name=qname,
                    crop=crop,
                    mask=mask_crop,
                    bbox=bbox,
                    centroid=centroid if centroid else (0.0, 0.0),
                    area=int(mask_full.sum()),
                )

            n_found = sum(1 for w in wings.values() if w is not None)

            return SegmentationResult(
                path=path,
                image_shape=(orig_h, orig_w),
                wings=wings,
                n_wings_found=n_found,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                confidence=n_found / 4.0,
            )

        except Exception as e:
            return self._error_result(path, t0, str(e))

    def _error_result(
        self, path: str, t0: float, error: str,
        shape: Tuple[int, int] = (0, 0),
    ) -> SegmentationResult:
        return SegmentationResult(
            path=path,
            image_shape=shape,
            wings={q: None for q in QUADRANT_NAMES},
            n_wings_found=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            error=error,
            confidence=0.0,
        )

    # ── Batch processing ─────────────────────────────────────────────────

    def segment_batch(
        self,
        image_dir: str,
        output_dir: Optional[str] = None,
        flip_right: bool = False,
        skip_if_exists: bool = False,
        max_images: Optional[int] = None,
    ) -> List[SegmentationResult]:
        valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        image_paths = []
        for root, _, files in os.walk(image_dir):
            for f in files:
                if f.lower().endswith(valid_exts):
                    image_paths.append(os.path.join(root, f))
        image_paths.sort()

        if max_images is not None:
            image_paths = image_paths[:max_images]

        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

        results = []
        for i, path in enumerate(image_paths):
            print(
                f"[{i + 1}/{len(image_paths)}] {os.path.basename(path)} ... ",
                end="", flush=True,
            )
            result = self.segment_image(path, flip_right=flip_right)

            if output_dir is not None and result.error is None:
                self.save_results(result, output_dir, skip_if_exists=skip_if_exists)

            status = (
                f"{result.n_wings_found}/4 wings ({result.elapsed_ms:.0f} ms)"
                if result.error is None
                else f"ERROR: {result.error}"
            )
            print(status)
            results.append(result)

        return results

    def save_results(
        self,
        result: SegmentationResult,
        output_dir: str,
        skip_if_exists: bool = False,
    ):
        basename = os.path.splitext(os.path.basename(result.path))[0]
        for qname, wing in result.wings.items():
            if wing is None:
                continue
            fname = f"{basename}_{qname}_wing.jpg"
            out_path = os.path.join(output_dir, fname)
            if skip_if_exists and os.path.exists(out_path):
                continue
            cv2.imwrite(out_path, wing.crop)

    # ── Template-feedback two-pass segmentation ─────────────────────────

    # Parameter grid for retry pass. Each dict overrides self._params.
    _PARAM_GRID = [
        {},  # default params (already tried in pass 1)
        {"clip_expand": 1.5, "clip_expand_high_iou": 1.3, "edge_dilate_k": 7, "edge_erode_k": 3},
        {"clip_expand": 1.8, "clip_expand_high_iou": 1.5, "iou_high": 0.4, "iou_low": 0.25},
        {"clip_expand": 2.0, "iou_high": 0.6, "edge_dilate_k": 9, "edge_erode_k": 3},
        {"clip_expand": 1.5, "iou_high": 0.3, "iou_low": 0.15},  # trust SAM most
        {"solidity_thresh": 0.5, "clip_expand_high_iou": 1.3},  # stricter SAM quality gate
        {"solidity_thresh": 0.3, "clip_expand": 2.0},  # more permissive SAM gate
    ]

    def segment_with_template_feedback(
        self,
        results: List[SegmentationResult],
        template_lib: Optional[SpeciesTemplateLibrary] = None,
        min_template_corr: float = 0.3,
        retry_below_wings: int = 4,
        verbose: bool = True,
    ) -> Tuple[List[SegmentationResult], SpeciesTemplateLibrary]:
        """Two-pass segmentation with species-template feedback.

        Pass 1 results are provided as *results* (already computed).
        This method builds templates from the successes, then retries
        failures and outliers with alternative parameter sets, scoring
        each candidate against the species template.

        Parameters
        ----------
        results : list of SegmentationResult
            First-pass results (from segment_image or segment_batch).
        template_lib : SpeciesTemplateLibrary, optional
            Pre-populated library. If None a new one is built from *results*.
        min_template_corr : float
            Minimum color correlation with template to accept a retry result.
        retry_below_wings : int
            Retry images with fewer than this many wings (default 4 = retry
            everything that isn't a complete success).
        verbose : bool
            Print progress.

        Returns
        -------
        (improved_results, template_lib)
            Updated result list and the template library for inspection.
        """
        if template_lib is None:
            template_lib = SpeciesTemplateLibrary()
        template_lib.register_batch(results)

        if verbose:
            n_success = sum(1 for r in results if r.n_wings_found >= 3)
            print(f"Pass 1: {n_success}/{len(results)} successes (>= 3 wings)")
            print(f"Templates: {len(template_lib.species_counts)} species")

        # Identify candidates for retry
        retry_indices = []
        for i, r in enumerate(results):
            if r.error is not None and "imread" in str(r.error):
                continue  # unreadable image, skip
            if r.n_wings_found < retry_below_wings:
                retry_indices.append(i)

        # Also flag outliers: successes whose color deviates from template
        for i, r in enumerate(results):
            if i in retry_indices or r.n_wings_found < 3:
                continue
            species = SpeciesTemplateLibrary.species_from_path(r.path)
            for qname in QUADRANT_NAMES:
                wing = r.wings.get(qname)
                if wing is None:
                    continue
                score = template_lib.score_mask(
                    species, qname, wing.crop, wing.mask,
                )
                if score < min_template_corr:
                    retry_indices.append(i)
                    break

        retry_indices = sorted(set(retry_indices))
        if verbose:
            print(f"Pass 2: retrying {len(retry_indices)} images")

        # Set up progress bar
        try:
            from tqdm import tqdm as _tqdm
            _use_tqdm = True
        except ImportError:
            _use_tqdm = False

        # Save default params
        default_params = dict(self._params)
        improved = list(results)
        n_improved = 0

        iterator = enumerate(retry_indices)
        pbar = None
        if _use_tqdm and verbose and len(retry_indices) > 0:
            pbar = _tqdm(
                total=len(retry_indices),
                desc="Template retry",
                bar_format=(
                    "{l_bar}{bar}| {n_fmt}/{total_fmt} "
                    "[{elapsed}<{remaining}, {rate_fmt}, "
                    "improved={postfix[0]}]"
                ),
                postfix=[0],
            )

        for count, idx in iterator:
            old_result = results[idx]
            path = old_result.path
            species = SpeciesTemplateLibrary.species_from_path(path)

            if pbar is None and verbose and (count + 1) % 10 == 0:
                print(f"  [{count + 1}/{len(retry_indices)}] retrying ...",
                      flush=True)

            best_result = old_result
            best_score = self._score_result_vs_template(
                old_result, species, template_lib,
            )

            # Try each parameter set (skip index 0 = default, already tried)
            for param_override in self._PARAM_GRID[1:]:
                self._params = {**default_params, **param_override}
                try:
                    candidate = self.segment_image(path)
                except Exception:
                    continue

                if candidate.n_wings_found < old_result.n_wings_found:
                    continue  # don't regress on wing count

                cand_score = self._score_result_vs_template(
                    candidate, species, template_lib,
                )

                # When upgrading wing count, require a minimum template
                # correlation so artifact-filled results (color checkers,
                # rulers mis-detected as wings) don't get accepted.
                if candidate.n_wings_found > best_result.n_wings_found:
                    if cand_score >= min_template_corr:
                        best_result = candidate
                        best_score = cand_score
                elif (candidate.n_wings_found == best_result.n_wings_found
                      and cand_score > best_score + 0.02):
                    best_result = candidate
                    best_score = cand_score

            # Restore defaults
            self._params = dict(default_params)

            if best_result is not old_result:
                improved[idx] = best_result
                n_improved += 1
                # Update templates with the improved result
                template_lib.register(best_result)

            if pbar is not None:
                pbar.postfix[0] = n_improved
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        if verbose:
            n_success_after = sum(1 for r in improved if r.n_wings_found >= 3)
            print(f"Pass 2 done: {n_improved} images improved")
            print(f"Final: {n_success_after}/{len(improved)} successes (>= 3 wings)")

        return improved, template_lib

    @staticmethod
    def _score_result_vs_template(
        result: SegmentationResult,
        species: str,
        template_lib: SpeciesTemplateLibrary,
        min_per_wing: float = 0.05,
    ) -> float:
        """Score result against species template.

        Returns the mean template correlation across found wings, but
        if ANY individual wing scores below *min_per_wing*, returns -1.0.
        This prevents artifact-filled results (color checkers, rulers)
        from being rescued by high scores on the real wings.
        """
        if result.n_wings_found == 0 or result.error is not None:
            return -1.0
        scores = []
        for qname in QUADRANT_NAMES:
            wing = result.wings.get(qname)
            if wing is None:
                continue
            s = template_lib.score_mask(species, qname, wing.crop, wing.mask)
            if s < min_per_wing:
                return -1.0
            scores.append(s)
        return float(np.mean(scores)) if scores else -1.0
