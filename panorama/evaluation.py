import time
from dataclasses import dataclass

import cv2
import numpy as np

from panorama import warping

STITCH_ERRORS = {cv2.Stitcher_ERR_NEED_MORE_IMGS: "not enough overlapping images",
                 cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "homography estimation failed",
                 cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "camera parameter adjustment failed"}


@dataclass
class StitchResult:
    status: int
    image: np.ndarray | None
    seconds: float
    used: list[int]

    @property
    def error(self) -> str:
        return STITCH_ERRORS.get(self.status, f"status {self.status}")


def opencv_ratio_matches(desc1: np.ndarray, desc2: np.ndarray, ratio: float) -> set[tuple[int, int]]:
    if len(desc1) == 0 or len(desc2) < 2:
        return set()
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
    return {(m.queryIdx, m.trainIdx) for m, n in pairs if m.distance < ratio * n.distance}


def opencv_homography(src: np.ndarray, dst: np.ndarray, threshold: float) -> int | None:
    if len(src) < 4:
        return None
    H_ref, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    return None if H_ref is None else int(mask.sum())


def warp_timings(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> dict[str, float]:
    t0 = time.perf_counter()
    warping.warp_numpy(img, H, size)
    t1 = time.perf_counter()
    warping.warp(img, H, size)
    t2 = time.perf_counter()
    cv2.warpPerspective(img, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    t3 = time.perf_counter()
    return {"numpy": t1 - t0, "numba": t2 - t1, "cv2": t3 - t2}


def stitch_cv2(images: list[np.ndarray]) -> StitchResult:
    stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)
    t0 = time.perf_counter()
    status, image = stitcher.stitch(images)
    seconds = time.perf_counter() - t0
    if status != cv2.Stitcher_OK:
        return StitchResult(status, None, seconds, [])
    return StitchResult(status, image, seconds, [int(i) for i in np.ravel(stitcher.component())])
