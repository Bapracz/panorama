import cv2
import numpy as np


def draw_matches(img1: np.ndarray, pts1: np.ndarray, img2: np.ndarray, pts2: np.ndarray,
                 matches: np.ndarray, seed: int = 0,
                 inlier_mask: np.ndarray | None = None) -> np.ndarray:
    h = max(img1.shape[0], img2.shape[0])
    pad1 = np.zeros((h - img1.shape[0], img1.shape[1], 3), np.uint8)
    pad2 = np.zeros((h - img2.shape[0], img2.shape[1], 3), np.uint8)
    canvas = np.hstack([np.vstack([img1, pad1]), np.vstack([img2, pad2])])

    offset = img1.shape[1]
    rng = np.random.default_rng(seed)
    for n, (i, j) in enumerate(matches):
        if inlier_mask is None:
            color = tuple(int(c) for c in rng.integers(0, 256, 3))
        else:
            color = (0, 200, 0) if inlier_mask[n] else (0, 0, 255)
        p1 = (int(round(pts1[i, 0])), int(round(pts1[i, 1])))
        p2 = (int(round(pts2[j, 0])) + offset, int(round(pts2[j, 1])))
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, 1, cv2.LINE_AA)
    return canvas
