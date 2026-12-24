import os
from dataclasses import replace

import numpy as np
import streamlit as st

from panorama import evaluation, exposure, loading, pipeline, viz
from panorama.pipeline import BlendSettings, MatchSettings

REPO_URL = "https://github.com/Bapracz/panorama"


@st.cache_data(max_entries=50, ttl="1h")
def load_image(data: bytes, max_side: int) -> tuple[np.ndarray, float]:
    return loading.resize_image(loading.decode_image(data), max_side=max_side)


@st.cache_data(max_entries=200, ttl="1h")
def detect(img: np.ndarray, method: str) -> pipeline.Features:
    return pipeline.detect(img, method)


@st.cache_data(max_entries=500, ttl="1h")
def match(img1: np.ndarray, img2: np.ndarray, settings: MatchSettings) -> pipeline.PairMatch:
    return pipeline.match(detect(img1, settings.features), detect(img2, settings.features), settings)


@st.cache_data(max_entries=20, ttl="1h")
def estimate_exposure(images, homographies, size, settings: BlendSettings) -> pipeline.Exposure:
    return pipeline.estimate_exposure(images, homographies, size, settings)


@st.cache_data(max_entries=10, ttl="1h")
def compose(images, homographies, gains, size, settings: BlendSettings) -> pipeline.Composite:
    return pipeline.compose(images, homographies, gains, size, settings)


@st.cache_data(max_entries=2, ttl="1h")
def render_full_resolution(sources: list[bytes], homographies, gains, size,
                           settings: BlendSettings) -> pipeline.Composite:
    images = [loading.decode_image(data) for data in sources]
    return pipeline.compose(images, homographies, gains, size, settings)


@st.cache_data(max_entries=20, ttl="1h")
def warp_timings(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> dict:
    return evaluation.warp_timings(img, H, size)


@st.cache_data(max_entries=5, ttl="1h")
def stitch_cv2(images: list[np.ndarray]) -> evaluation.StitchResult:
    return evaluation.stitch_cv2(images)


def version_text() -> str:
    commit = os.environ.get("PANORAMA_VERSION")
    if not commit:
        return "Version: dev"
    return f"Version: [{commit[:7]}]({REPO_URL}/commit/{commit})"


def read_sidebar() -> tuple[int, MatchSettings, BlendSettings]:
    sb = st.sidebar
    sb.subheader("1. Images")
    resolution = sb.slider("Working resolution (long side, px)", min_value=500, max_value=2000, value=1000, step=100)
    sb.subheader("2. Features")
    method = sb.radio("Detector", pipeline.FEATURE_METHODS)
    sb.subheader("3. Matching")
    ratio = sb.slider("Lowe's ratio", min_value=0.5, max_value=0.95, value=0.75, step=0.05)
    cross_check = sb.checkbox("Cross-check matches", value=False)
    sb.subheader("4. Homography")
    threshold = sb.slider("RANSAC threshold (px)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    sb.subheader("7. Exposure")
    use_exposure = sb.checkbox("Exposure correction", value=True)
    gain_prior = sb.slider("Gain prior σg (lower = gains stay closer to 1)", min_value=0.05, max_value=1.0,
                           value=0.3, step=0.05)
    sb.subheader("8. Blending")
    mode = sb.radio("Blending", pipeline.BLEND_MODES)
    levels = sb.slider("Pyramid levels", min_value=1, max_value=8, value=5)
    sb.divider()
    sb.caption(version_text())
    return (resolution, MatchSettings(method, ratio, cross_check, threshold),
            BlendSettings(use_exposure, gain_prior, mode, levels))


def load_uploads(resolution: int) -> tuple[list[np.ndarray], list[float], list[str], list[bytes]]:
    uploaded = st.file_uploader("Upload images", accept_multiple_files=True, type=["jpg", "jpeg", "png"])
    if len(uploaded) < 2:
        st.warning("Please upload at least 2 images.")
        st.stop()
    images, scales, names, sources = [], [], [], []
    for file in uploaded:
        try:
            img, scale = load_image(file.getvalue(), resolution)
        except ValueError:
            st.error(f"Could not read {file.name}, skipping it.")
            continue
        images.append(img)
        scales.append(scale)
        names.append(file.name)
        sources.append(file.getvalue())
    if len(images) < 2:
        st.warning("Need at least 2 readable images.")
        st.stop()
    return images, scales, names, sources


def show_images(images: list[np.ndarray], scales: list[float], names: list[str]) -> None:
    cols = st.columns(min(len(images), 4))
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        cols[i % len(cols)].image(img, channels="BGR", caption=f"{names[i]}: {w}×{h}, scale {scales[i]:.2f}")


def show_features(images: list[np.ndarray], labels: list[str], feats: list[pipeline.Features],
                  settings: MatchSettings) -> None:
    st.dataframe([{"Image": label, "Keypoints": len(f.pts), "Detection": f"{f.seconds * 1000:.0f} ms"}
                  for label, f in zip(labels, feats)])
    i = st.selectbox("Show keypoints of", range(len(images)), format_func=lambda k: labels[k])
    st.image(viz.draw_keypoints(images[i], feats[i].pts), channels="BGR",
             caption=f"{len(feats[i].pts)} {settings.features} keypoints")

    with st.expander("SIFT vs Harris on this image"):
        st.dataframe([{"Features": m, "Keypoints": len(f.pts), "Detection": f"{f.seconds * 1000:.0f} ms"}
                      for m in pipeline.FEATURE_METHODS for f in [detect(images[i], m)]])


def match_all(images: list[np.ndarray], labels: list[str],
              settings: MatchSettings) -> dict[pipeline.Pair, pipeline.PairMatch]:
    pairs = {}
    progress = st.progress(0.0)
    all_pairs = pipeline.all_pairs(len(images))
    for k, (i, j) in enumerate(all_pairs):
        progress.progress(k / len(all_pairs), text=f"Matching {labels[i]} with {labels[j]}")
        pairs[i, j] = match(images[i], images[j], settings)
    progress.empty()
    return pairs


def choose_pair(labels: list[str], pairs: dict[pipeline.Pair, pipeline.PairMatch]) -> pipeline.Pair:
    order = sorted(pairs, key=lambda p: pairs[p].n_inliers, reverse=True)
    return st.selectbox("Pair to inspect", order, format_func=lambda p: f"{labels[p[0]]} – {labels[p[1]]}")


def show_matching(images: list[np.ndarray], labels: list[str], feats: list[pipeline.Features],
                  pairs: dict[pipeline.Pair, pipeline.PairMatch], pair: pipeline.Pair, settings: MatchSettings) -> None:
    a, b = pair
    m = pairs[pair]
    own = set(map(tuple, m.matches.tolist()))
    ref = evaluation.opencv_ratio_matches(feats[a].desc, feats[b].desc, settings.ratio)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Keypoints A / B", f"{len(feats[a].pts)} / {len(feats[b].pts)}")
    c2.metric("Own matches", len(own))
    c3.metric("OpenCV matches", len(ref))
    c4.metric("In both", len(own & ref))
    if settings.cross_check:
        st.caption("Cross-check is on: own matches are a subset of the ratio-test matches, so they are fewer than OpenCV's.")
    st.image(viz.draw_matches(images[a], feats[a].pts, images[b], feats[b].pts, m.matches), channels="BGR",
             caption=f"{labels[a]} (A) and {labels[b]} (B)")


def show_homography(images: list[np.ndarray], labels: list[str], feats: list[pipeline.Features],
                    pairs: dict[pipeline.Pair, pipeline.PairMatch], pair: pipeline.Pair,
                    settings: MatchSettings) -> None:
    a, b = pair
    m = pairs[pair]
    if m.H is None:
        st.error("Not enough matches to estimate a homography for this pair.")
    else:
        src = feats[a].pts[m.matches[:, 0]].astype(np.float64)
        dst = feats[b].pts[m.matches[:, 1]].astype(np.float64)
        ref = evaluation.opencv_homography(src, dst, settings.ransac_threshold)
        c1, c2 = st.columns(2)
        c1.metric("Own inliers", f"{m.n_inliers} / {m.n_matches}")
        c2.metric("OpenCV inliers", f"{ref} / {m.n_matches}" if ref is not None else "failed")
        st.image(viz.draw_matches(images[a], feats[a].pts, images[b], feats[b].pts, m.matches, inlier_mask=m.inliers),
                 channels="BGR", caption="Green: RANSAC inliers, red: outliers")
        if not m.overlaps:
            st.info("Too few inliers for a reliable overlap: this pair will not be used in the layout.")

    with st.expander("SIFT vs Harris on this pair"):
        rows = []
        for method in pipeline.FEATURE_METHODS:
            r = match(images[a], images[b], replace(settings, features=method))
            rows.append({"Features": method, "Matches": r.n_matches, "Inliers": r.n_inliers,
                         "Inlier share": f"{r.n_inliers / r.n_matches:.0%}" if r.n_matches else "–"})
        st.dataframe(rows)


def show_layout(images: list[np.ndarray], labels: list[str],
                pairs: dict[pipeline.Pair, pipeline.PairMatch]) -> tuple[pipeline.Plan, pipeline.Canvas]:
    shapes = [img.shape for img in images]
    auto = pipeline.plan_layout(pairs, shapes)
    if auto is None:
        st.error("No overlapping images found.")
        st.stop()

    choice = st.selectbox("Reference image", [None, *range(len(images))],
                          format_func=lambda i: f"Auto ({labels[auto.auto_reference]})" if i is None else labels[i])
    plan = auto if choice is None else pipeline.plan_layout(pairs, shapes, choice)
    if plan.unlinked:
        st.warning(f"Not connected to the reference image, skipped: {', '.join(labels[i] for i in plan.unlinked)}")
    if plan.too_wide:
        st.warning("Too far from the reference view for a flat panorama, skipped: "
                   f"{', '.join(labels[i] for i in plan.too_wide)}")

    st.dataframe([{"Pair": f"{labels[i]} – {labels[j]}", "Matches": m.n_matches, "Inliers": m.n_inliers,
                   "Overlap found": m.overlaps, "Used in layout": j in plan.neighbours[i]}
                  for (i, j), m in pairs.items()])

    canvas = pipeline.place_on_canvas(plan, shapes)
    if canvas.too_big:
        st.error(f"Canvas would be {canvas.size[0]}×{canvas.size[1]} px. "
                 "Lower the working resolution or use fewer images.")
        st.stop()
    st.image(viz.draw_layout(canvas.homographies, [shapes[i] for i in plan.used], canvas.size,
                             [str(i) for i in plan.used], plan.used.index(plan.reference)),
             caption=f"Where each image lands on the {canvas.size[0]}×{canvas.size[1]} canvas, "
                     f"reference {labels[plan.reference]} in white")
    return plan, canvas


def show_warping(images: list[np.ndarray], labels: list[str], plan: pipeline.Plan, canvas: pipeline.Canvas) -> None:
    others = [k for k, i in enumerate(plan.used) if i != plan.reference] or [0]
    k = st.selectbox("Image to warp", others, format_func=lambda k: labels[plan.used[k]])
    t = warp_timings(images[plan.used[k]], canvas.homographies[k], canvas.size)
    c1, c2, c3 = st.columns(3)
    c1.metric("NumPy", f"{t['numpy'] * 1000:.0f} ms")
    c2.metric("numba", f"{t['numba'] * 1000:.0f} ms")
    c3.metric("cv2", f"{t['cv2'] * 1000:.0f} ms")
    st.caption("Warping one image onto the full panorama canvas. The first numba run includes compilation time.")


def show_exposure(labels: list[str], plan: pipeline.Plan, exp: pipeline.Exposure) -> None:
    st.dataframe([{"Image": labels[i], "Blue": round(g[0], 3), "Green": round(g[1], 3), "Red": round(g[2], 3)}
                  for i, g in zip(plan.used, exp.gains)])


def show_blending(labels: list[str], plan: pipeline.Plan, canvas: pipeline.Canvas, comp: pipeline.Composite,
                  settings: BlendSettings) -> float:
    stops = st.slider("Exposure (stops)", min_value=-2.0, max_value=2.0, value=0.0, step=0.1,
                      help="Brightens or darkens the finished panorama. +1 stop doubles the light, −1 halves it.")
    st.image(exposure.adjust_exposure(comp.image, stops), channels="BGR",
             caption=f"{len(plan.used)} of {len(labels)} images, {canvas.size[0]}×{canvas.size[1]}, "
                     f"{settings.mode.lower()} in {comp.seconds:.1f} s, exposure {stops:+.1f} stops")
    if comp.seam_map is not None:
        with st.expander("Seams"):
            c1, c2 = st.columns(2)
            c1.image(viz.color_labels(comp.seam_map), caption="Which image each pixel comes from")
            c2.image(viz.draw_seams(comp.image, comp.seam_map), channels="BGR", caption="Seams in red")
    return stops


def summary_row(name: str, image: np.ndarray | None, seconds: float, used: list[str], total: int) -> dict:
    if image is None:
        return {"Pipeline": name, "Size": "–", "Time": f"{seconds:.1f} s", "Images used": "–"}
    h, w = image.shape[:2]
    return {"Pipeline": name, "Size": f"{w}×{h}", "Time": f"{seconds:.1f} s",
            "Images used": f"{len(used)} of {total}: " + ", ".join(used)}


def show_stitcher_comparison(images: list[np.ndarray], labels: list[str], plan: pipeline.Plan,
                             comp: pipeline.Composite, own_seconds: float) -> None:
    cv = stitch_cv2(images)
    c1, c2 = st.columns(2)
    c1.subheader("Own")
    c1.image(comp.image, channels="BGR")
    c2.subheader("cv2.Stitcher")
    if cv.image is None:
        c2.error(f"cv2.Stitcher failed: {cv.error}.")
    else:
        c2.image(cv.image, channels="BGR")
    st.dataframe([summary_row("Own", comp.image, own_seconds, [labels[i] for i in sorted(plan.used)], len(images)),
                  summary_row("cv2.Stitcher", cv.image, cv.seconds, [labels[i] for i in cv.used], len(images))])
    st.caption("Times are the first, uncached run: own = detection + matching every pair + exposure + blending, "
               "cv2 = the whole stitch() call.")


resolution, match_settings, blend_settings = read_sidebar()
images, scales, names, sources = load_uploads(resolution)
labels = [f"{i}: {name}" for i, name in enumerate(names)]

st.header("1. Images")
show_images(images, scales, names)

st.header(f"2. Features ({match_settings.features})")
feats = [detect(img, match_settings.features) for img in images]
show_features(images, labels, feats, match_settings)

st.header("3. Matching (KNN + ratio test)")
pairs = match_all(images, labels, match_settings)
pair = choose_pair(labels, pairs)
show_matching(images, labels, feats, pairs, pair, match_settings)

st.header("4. Homography (DLT + RANSAC)")
show_homography(images, labels, feats, pairs, pair, match_settings)

st.header("5. Layout")
plan, canvas = show_layout(images, labels, pairs)

st.header("6. Warping")
show_warping(images, labels, plan, canvas)

st.header("7. Exposure correction")
used_images = [images[i] for i in plan.used]
exp = estimate_exposure(used_images, canvas.homographies, canvas.size, blend_settings)
show_exposure(labels, plan, exp)

st.header("8. Blending")
comp = compose(used_images, canvas.homographies, exp.gains, canvas.size, blend_settings)
stops = show_blending(labels, plan, canvas, comp, blend_settings)

st.header("9. Comparison with cv2.Stitcher")
if st.checkbox("Run cv2.Stitcher on the same images"):
    show_stitcher_comparison(images, labels, plan, comp, pipeline.total_seconds(feats, pairs, exp, comp))

st.header("10. Download")
if st.checkbox("Render at full resolution"):
    full = pipeline.full_resolution_canvas(canvas, [scales[i] for i in plan.used], scales[plan.reference])
    with st.spinner(f"Rendering {full.size[0]}×{full.size[1]} panorama..."):
        result = render_full_resolution([sources[i] for i in plan.used], full.homographies, exp.gains,
                                        full.size, blend_settings)
    st.download_button("Download panorama", loading.encode_jpeg(exposure.adjust_exposure(result.image, stops)),
                       file_name="panorama.jpg", mime="image/jpeg", on_click="ignore")
    st.caption(f"{full.size[0]}×{full.size[1]}, {blend_settings.mode.lower()} in {result.seconds:.1f} s, "
               f"exposure {stops:+.1f} stops. Uses the layout and gains from the working resolution.")
