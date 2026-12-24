from collections import deque

import numpy as np

from panorama.homography import apply_homography
from panorama.warping import image_corners

Pair = tuple[int, int]


def is_reliable(n_inliers: int, n_matches: int) -> bool:
    return n_inliers > 8 + 0.3 * n_matches


def spanning_forest(n: int, inliers: dict[Pair, int]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    neighbours = [[] for _ in range(n)]
    for i, j in sorted(inliers, key=inliers.get, reverse=True):
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j
            neighbours[i].append(j)
            neighbours[j].append(i)
    return neighbours


def walk(neighbours: list[list[int]], start: int) -> dict[int, tuple[int | None, int]]:
    visited = {start: (None, 0)}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        for j in neighbours[i]:
            if j not in visited:
                visited[j] = (i, visited[i][1] + 1)
                queue.append(j)
    return visited


def choose_reference(neighbours: list[list[int]]) -> int:
    def cost(i: int) -> tuple[int, int, int]:
        hops = [depth for _, depth in walk(neighbours, i).values()]
        return -len(hops), max(hops), sum(hops)

    return min(range(len(neighbours)), key=cost)


def chain_homographies(neighbours: list[list[int]], homographies: dict[Pair, np.ndarray],
                       reference: int) -> dict[int, np.ndarray]:
    to_ref = {}
    for i, (parent, _) in walk(neighbours, reference).items():
        if parent is None:
            to_ref[i] = np.eye(3)
            continue
        if (i, parent) in homographies:
            H = homographies[i, parent]
        else:
            H = np.linalg.inv(homographies[parent, i])
        H = to_ref[parent] @ H
        to_ref[i] = H / H[2, 2]
    return to_ref


def is_projectable(H: np.ndarray, shape: tuple[int, ...], max_stretch: float = 10.0) -> bool:
    corners = image_corners(shape)
    den = corners @ H[2, :2] + H[2, 2]
    if den.min() <= 1e-6:
        return False
    x, y = apply_homography(H, corners).T
    area = 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
    h, w = shape[:2]
    return 1 / max_stretch < area / ((w - 1) * (h - 1)) < max_stretch
