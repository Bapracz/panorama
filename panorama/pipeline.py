import os
import time
from dataclasses import dataclass

import numpy as np

from panorama import blending, exposure, features, harris, homography, layout, matching, seams, warping

MAX_CANVAS_PIXELS = int(os.environ.get("PANORAMA_MAX_CANVAS_PIXELS", 40_000_000))
STATS_PIXELS = 1_000_000
FEATURE_METHODS = ("SIFT", "Harris")
BLEND_MODES = ("Seam + Laplacian", "Seam only", "Feather")

Pair = tuple[int, int]


@dataclass(frozen=True)
class MatchSettings:
    features: str = "SIFT"
    ratio: float = 0.75
    cross_check: bool = False
    ransac_threshold: float = 3.0


@dataclass(frozen=True)
class BlendSettings:
    exposure: bool = True
    gain_prior: float = 0.3
    mode: str = "Seam + Laplacian"
    pyramid_levels: int = 5


@dataclass
class Features:
    pts: np.ndarray
    desc: np.ndarray
    seconds: float


@dataclass
class PairMatch:
    matches: np.ndarray
    H: np.ndarray | None
    inliers: np.ndarray
    seconds: float

    @property
    def n_matches(self) -> int:
        return len(self.matches)

    @property
    def n_inliers(self) -> int:
        return int(self.inliers.sum())

    @property
    def overlaps(self) -> bool:
        return self.H is not None and layout.is_reliable(self.n_inliers, self.n_matches)


@dataclass
class Plan:
    reference: int
    auto_reference: int
    neighbours: list[list[int]]
    to_ref: dict[int, np.ndarray]
    used: list[int]
    unlinked: list[int]
    too_wide: list[int]


@dataclass
class Canvas:
    homographies: list[np.ndarray]
    size: tuple[int, int]

    @property
    def too_big(self) -> bool:
        return self.size[0] * self.size[1] > MAX_CANVAS_PIXELS


@dataclass
class Exposure:
    counts: np.ndarray
    means: np.ndarray
    gains: np.ndarray
    seconds: float


@dataclass
class Composite:
    image: np.ndarray
    seam_map: np.ndarray | None
    seconds: float


@dataclass
class Panorama:
    features: list[Features]
    pairs: dict[Pair, PairMatch]
    plan: Plan
    canvas: Canvas
    exposure: Exposure
    composite: Composite

    @property
    def seconds(self) -> float:
        return total_seconds(self.features, self.pairs, self.exposure, self.composite)


def detect(img: np.ndarray, method: str) -> Features:
    t0 = time.perf_counter()
    pts, desc = features.detect_sift(img) if method == "SIFT" else harris.detect_harris(img)
    return Features(pts, desc, time.perf_counter() - t0)


def match(f1: Features, f2: Features, settings: MatchSettings) -> PairMatch:
    t0 = time.perf_counter()
    matches = matching.ratio_test(*matching.knn_match(f1.desc, f2.desc, k=2), ratio=settings.ratio)
    if settings.cross_check:
        matches = matching.cross_check(matches, f1.desc, f2.desc)
    H, inliers = homography.ransac_homography(f1.pts[matches[:, 0]].astype(np.float64),
                                              f2.pts[matches[:, 1]].astype(np.float64),
                                              threshold=settings.ransac_threshold)
    return PairMatch(matches, H, inliers, time.perf_counter() - t0)


def all_pairs(n: int) -> list[Pair]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def plan_layout(pairs: dict[Pair, PairMatch], shapes: list[tuple[int, ...]],
                reference: int | None = None) -> Plan | None:
    linked = {p: m.n_inliers for p, m in pairs.items() if m.overlaps}
    if not linked:
        return None
    neighbours = layout.spanning_forest(len(shapes), linked)
    auto = layout.choose_reference(neighbours)
    reference = auto if reference is None else reference
    to_ref = layout.chain_homographies(neighbours, {p: pairs[p].H for p in linked}, reference)
    used = [i for i in to_ref if layout.is_projectable(to_ref[i], shapes[i])]
    return Plan(reference, auto, neighbours, to_ref, used,
                unlinked=[i for i in range(len(shapes)) if i not in to_ref],
                too_wide=[i for i in to_ref if i not in used])


def place_on_canvas(plan: Plan, shapes: list[tuple[int, ...]]) -> Canvas:
    T, size = warping.canvas_bounds([plan.to_ref[i] for i in plan.used], [shapes[i] for i in plan.used])
    return Canvas([T @ plan.to_ref[i] for i in plan.used], size)


def full_resolution_canvas(canvas: Canvas, scales: list[float], reference_scale: float) -> Canvas:
    w, h = canvas.size
    f = min(1 / reference_scale, np.sqrt(MAX_CANVAS_PIXELS / (w * h)))
    F = np.diag([f, f, 1.0])
    return Canvas([F @ H @ np.diag([s, s, 1.0]) for H, s in zip(canvas.homographies, scales)],
                  (int(np.ceil(w * f)), int(np.ceil(h * f))))


def estimate_exposure(images: list[np.ndarray], homographies: list[np.ndarray], size: tuple[int, int],
                      settings: BlendSettings) -> Exposure:
    t0 = time.perf_counter()
    s = min(1.0, np.sqrt(STATS_PIXELS / (size[0] * size[1])))
    S = np.diag([s, s, 1.0])
    small_size = (max(1, int(size[0] * s)), max(1, int(size[1] * s)))
    small = [warping.warp(img, S @ H, small_size) for img, H in zip(images, homographies)]
    counts, means = exposure.overlap_stats([w for w, _ in small], [m for _, m in small])
    if settings.exposure:
        gains = exposure.solve_gains(counts, means, sigma_g=settings.gain_prior)
    else:
        gains = np.ones((len(images), 3))
    return Exposure(counts, means, gains, time.perf_counter() - t0)


def warped_images(images, homographies, gains, size):
    for img, H, gain in zip(images, homographies, gains):
        warped, mask = warping.warp(img, H, size)
        yield exposure.apply_gain(warped, gain), mask


def compose(images: list[np.ndarray], homographies: list[np.ndarray], gains: np.ndarray,
            size: tuple[int, int], settings: BlendSettings) -> Composite:
    t0 = time.perf_counter()
    if settings.mode == "Feather":
        layers = ((warped, blending.feather_weights(H, img.shape, size, mask))
                  for (warped, mask), img, H in zip(warped_images(images, homographies, gains, size),
                                                    images, homographies))
        return Composite(blending.feather_blend(layers, size), None, time.perf_counter() - t0)

    seam_map, image = seams.seam_labels(warped_images(images, homographies, gains, size), size)
    if settings.mode == "Seam + Laplacian":
        layers = ((warped, mask, seam_map == k)
                  for k, (warped, mask) in enumerate(warped_images(images, homographies, gains, size)))
        image = blending.multiband_blend(layers, size, settings.pyramid_levels)
    return Composite(image, seam_map, time.perf_counter() - t0)


def total_seconds(feats: list[Features], pairs: dict[Pair, PairMatch], exp: Exposure, comp: Composite) -> float:
    return sum(f.seconds for f in feats) + sum(m.seconds for m in pairs.values()) + exp.seconds + comp.seconds


def build_panorama(images: list[np.ndarray], match_settings: MatchSettings = MatchSettings(),
                   blend_settings: BlendSettings = BlendSettings(),
                   reference: int | None = None) -> Panorama | None:
    shapes = [img.shape for img in images]
    feats = [detect(img, match_settings.features) for img in images]
    pairs = {(i, j): match(feats[i], feats[j], match_settings) for i, j in all_pairs(len(images))}
    plan = plan_layout(pairs, shapes, reference)
    if plan is None:
        return None
    canvas = place_on_canvas(plan, shapes)
    if canvas.too_big:
        return None
    used_images = [images[i] for i in plan.used]
    exp = estimate_exposure(used_images, canvas.homographies, canvas.size, blend_settings)
    comp = compose(used_images, canvas.homographies, exp.gains, canvas.size, blend_settings)
    return Panorama(feats, pairs, plan, canvas, exp, comp)
