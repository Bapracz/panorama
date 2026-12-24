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


def draw_seams(img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= (labels[:, 1:] != labels[:, :-1]) & (labels[:, 1:] >= 0) & (labels[:, :-1] >= 0)
    edge[1:, :] |= (labels[1:, :] != labels[:-1, :]) & (labels[1:, :] >= 0) & (labels[:-1, :] >= 0)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = img.copy()
    out[edge] = (0, 0, 255)
    return out


def color_labels(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    palette = rng.integers(60, 256, (int(labels.max()) + 2, 3)).astype(np.uint8)
    palette[0] = 0
    return palette[labels + 1]


def draw_keypoints(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    out = img.copy()
    for x, y in pts:
        cv2.circle(out, (int(round(x)), int(round(y))), 3, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def draw_layout(homographies: list[np.ndarray], shapes: list[tuple[int, ...]], size: tuple[int, int],
                names: list[str], reference: int, max_side: int = 1600) -> np.ndarray:
    s = min(1.0, max_side / max(size))
    S = np.diag([s, s, 1.0])
    canvas = np.zeros((max(1, int(size[1] * s)), max(1, int(size[0] * s)), 3), np.uint8)
    rng = np.random.default_rng(0)
    for k, (H, shape, name) in enumerate(zip(homographies, shapes, names)):
        h, w = shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
        pts = np.column_stack([corners, np.ones(4)]) @ (S @ H).T
        pts = (pts[:, :2] / pts[:, 2:]).round().astype(np.int32)
        color = (255, 255, 255) if k == reference else tuple(int(c) for c in rng.integers(80, 256, 3))
        cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(canvas, name, (cx - 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return canvas
