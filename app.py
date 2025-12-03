import os
from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

# color mapping:
PALETTE_DICT = {
    "#8b0c12": (1, "Dark red"),
    "#e4171b": (2, "Red"),
    "#f6725d": (3, "Vermillion"),
    "#8a1a3b": (4, "Fuchsia"),
    "#cb3e4b": (5, "Pink"),
    "#e18f50": (6, "Salmon"),
    "#d95111": (7, "Orange"),
    "#5c1630": (8, "Burgundy"),
    "#fbf78c": (9, "Pastel yellow"),
    "#4873cd": (10, "Bluish purple"),

    "#663319": (11, "Brown"),
    "#7c2b10": (12, "Mars orange"),
    "#f5b626": (13, "Orange yellow"),
    "#f3e307": (14, "Yellow"),
    "#dae13f": (15, "Lemon yellow"),
    "#be7e12": (16, "Yellow ochre"),
    "#e79e99": (17, "Sakura"),
    "#756d5b": (18, "Gray"),
    "#f2b3c4": (19, "Pastel sakura"),
    "#b565cc": (20, "Metallic purple"),

    "#1ca73a": (21, "Light green"),
    "#2f903a": (22, "Grass green"),
    "#046630": (23, "Viridian"),
    "#18451e": (24, "Olive green"),
    "#5c88c7": (25, "Slate blue"),
    "#337bbd": (26, "Sky blue"),
    "#1e4ca0": (27, "Ultramarine"),
    "#09295a": (28, "Phthalo blue"),
    "#f8c3cd": (29, "Pastel pink"),
    "#227597": (30, "Deep Turquoise"),

    "#057765": (31, "Teal"),
    "#30b292": (32, "Turquoise"),
    "#6f4192": (33, "Amethyst"),
    "#692289": (34, "Violet"),
    "#bd4e96": (35, "Neon pink"),
    "#f1931f": (36, "Neon orange"),
    "#78bb2c": (37, "Neon green"),
    "#3d2060": (38, "Purple"),
    "#cba7cb": (39, "Pastel purple"),
    "#262f4e": (40, "Pewter"),

    "#ecec3d": (41, "Neon yellow"),
    "#aca499": (42, "Pastel warm gray"),
    "#48beb5": (43, "Pastel aqua"),
    "#69be83": (44, "Pastel green"),
    "#79bbc9": (45, "Pastel blue"),
    "#8dd2e2": (46, "Pastel patina"),
    "#e8e6b5": (47, "Pastel sand"),
    "#f9e5da": (48, "Glow natural"),
    "#e3eba3": (49, "Pastel yellow green"),
    "#655e65": (50, "Zinc"),

    "#e4c7b2": (51, "Pastel blush"),
    "#f2d1a2": (52, "Pastel beige"),
    "#efebc7": (53, "Pastel cream"),
    "#f9d8df": (54, "Pastel lilac"),
    "#ffffff": (55, "White"),
    "#13181e": (56, "Black"),
    "#d47dae": (57, "Cosmos"),
    "#cdcdcd": (58, "Gloss varnish"),
    "#f3a08c": (59, "Pastel salmon"),
    "#b05c59": (60, "Garnet"),

    "#7e1826": (61, "Iridescent red flash"),
    "#8e1f5e": (62, "Iridescent pink flash"),
    "#8a3a62": (63, "Iridescent orchid flash"),
    "#251e52": (64, "Iridescent purple flash"),
    "#063863": (65, "Iridescent blue flash"),
    "#a28218": (66, "Iridescent yellow flash"),
    "#61a3f1": (67, "Metallic peacock blue"),
    "#ea6ea1": (68, "Metallic Plum purple"),
    "#e9e7b6": (69, "Pale Yellow"),
    "#94bfc6": (70, "Mint green"),

    "#d28c85": (71, "Metallic Copper"),
    "#f4e05a": (72, "Splendid gold"),
    "#d1d0d8": (73, "Shimmer Silver"),
    "#2c2d31": (74, "Metallic black"),
    "#e0dfe4": (75, "White pearl"),
    "#e1bb7d": (76, "Metallic Bronze"),
    "#fa875d": (77, "Metallic orange"),
    "#8edc54": (78, "Metallic lime"),
    "#c2b2d7": (79, "Pastel light lavender"),
    "#e0b2b5": (80, "Dust Pink"),

    "#c2d4ea": (81, "Pale blue"),
    "#6aaad7": (82, "Pastel sky blue"),
    "#aec6b8": (83, "Pastel sage"),
    "#b0b2b1": (84, "Pastel cool gray"),
    "#b1dbd2": (85, "Pale Green"),
    "#c7c6ce": (86, "Sterling silver"),
    "#dab871": (87, "Champagne gold"),
    "#c48f67": (88, "Rich espresso"),
    "#f0dda6": (89, "Pastel sunflower"),
    "#b6985b": (90, "Soft gold"),

    "#e04f4f": (91, "Metallic red"),
    "#cd8498": (92, "Pearl pink"),
    "#ae4459": (93, "Burgundy"),
    "#f4c0a3": (94, "Rose gold"),
    "#6acad6": (95, "Metallic teal"),
    "#77d076": (96, "Metallic green"),
    "#2e9d41": (97, "Met Forest green"),
    "#6598cf": (98, "Metallic ocean blue"),
}

# ============================================================
# Helpers
# ============================================================

def hex_to_rgb(hex_str: str):
    hex_str = hex_str.lstrip("#")
    return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))


def build_palette(palette_dict):
    """
    Returns full palette arrays (in dict order):
      - palette_rgb: (N,3) float32
      - palette_nums: list[int] (paint numbers)
      - palette_hex: list[str] (hex)
    """
    items = list(palette_dict.items())
    palette_hex = [k for (k, _) in items]
    palette_nums = [v[0] for (_, v) in items]
    palette_rgb = np.array([hex_to_rgb(h) for h in palette_hex], dtype=np.float32)
    return palette_rgb, palette_nums, palette_hex


def quantize_to_palette(image: Image.Image, palette_rgb, granularity=1):
    """
    Quantize image to nearest colors in palette_rgb.
    Returns:
      colored_img : PIL RGB
      labels      : (H,W) ints in [0, N-1]
    """
    img = image.convert("RGB")
    orig_w, orig_h = img.size

    if granularity < 1:
        granularity = 1

    if granularity > 1:
        small_w = max(1, orig_w // granularity)
        small_h = max(1, orig_h // granularity)
        img_small = img.resize((small_w, small_h), Image.BILINEAR)
    else:
        img_small = img

    arr_small = np.array(img_small, dtype=np.float32)  # (h, w, 3)
    h, w, _ = arr_small.shape
    pixels = arr_small.reshape(-1, 3)

    diff = pixels[:, None, :] - palette_rgb[None, :, :]   # (num_pixels, N, 3)
    dist2 = (diff ** 2).sum(axis=2)                       # (num_pixels, N)
    labels_small_flat = dist2.argmin(axis=1)              # (num_pixels,)
    labels_small = labels_small_flat.reshape(h, w)

    quant_small_pixels = palette_rgb[labels_small_flat].reshape(h, w, 3).astype(np.uint8)
    colored_small = Image.fromarray(quant_small_pixels, mode="RGB")

    colored_img = colored_small.resize((orig_w, orig_h), Image.NEAREST)
    labels_small_img = Image.fromarray(labels_small.astype(np.uint8), mode="L")
    labels_img = labels_small_img.resize((orig_w, orig_h), Image.NEAREST)
    labels = np.array(labels_img, dtype=np.int32)

    return colored_img, labels


def compute_boundaries(labels: np.ndarray):
    """
    Return boolean mask of boundary pixels between different labels.
    1-pixel wide.
    """
    h, w = labels.shape
    boundaries = np.zeros((h, w), dtype=bool)

    boundaries[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundaries[1:,  :] |= labels[1:,  :] != labels[:-1, :]
    boundaries[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundaries[:,  1:] |= labels[:,  1:] != labels[:, :-1]

    return boundaries


def enforce_min_region_size(
    labels: np.ndarray,
    min_edge_px: int,
    max_passes: int = 8,
):
    """
    Enforce: every connected region must have a bounding box at least
    min_edge_px × min_edge_px in size.

    Any smaller region is merged into the neighbor it touches the most.
    """
    if min_edge_px <= 0:
        return labels

    H, W = labels.shape
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for _ in range(max_passes):
        visited = np.zeros_like(labels, dtype=bool)
        changed = False

        for y0 in range(H):
            for x0 in range(W):
                if visited[y0, x0]:
                    continue

                region_label = labels[y0, x0]
                stack = [(y0, x0)]
                visited[y0, x0] = True
                region_pixels = []
                min_x = max_x = x0
                min_y = max_y = y0

                while stack:
                    cy, cx = stack.pop()
                    region_pixels.append((cy, cx))
                    if cx < min_x: min_x = cx
                    if cx > max_x: max_x = cx
                    if cy < min_y: min_y = cy
                    if cy > max_y: max_y = cy

                    for dy, dx in directions:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            if not visited[ny, nx] and labels[ny, nx] == region_label:
                                visited[ny, nx] = True
                                stack.append((ny, nx))

                bb_w = max_x - min_x + 1
                bb_h = max_y - min_y + 1

                if bb_w >= min_edge_px and bb_h >= min_edge_px:
                    continue

                neighbor_counts = {}
                for cy, cx in region_pixels:
                    for dy, dx in directions:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            nlab = labels[ny, nx]
                            if nlab != region_label:
                                neighbor_counts[nlab] = neighbor_counts.get(nlab, 0) + 1

                if not neighbor_counts:
                    continue

                target_label = max(neighbor_counts, key=neighbor_counts.get)
                if target_label == region_label:
                    continue

                for cy, cx in region_pixels:
                    labels[cy, cx] = target_label

                changed = True

        if not changed:
            break

    return labels


def create_base_outline(labels: np.ndarray,
                        bg_color=(255, 255, 255),
                        boundary_color=(0, 0, 0)):
    """
    Simple outline image with all boundaries, no labels.
    """
    H, W = labels.shape
    boundaries = compute_boundaries(labels)

    outline_arr = np.ones((H, W, 3), dtype=np.uint8) * np.array(bg_color, dtype=np.uint8)
    outline_arr[boundaries] = np.array(boundary_color, dtype=np.uint8)

    return Image.fromarray(outline_arr, mode="RGB")


def render_colored_outline(labels: np.ndarray,
                           subset_hex: np.ndarray,
                           selected_labels: set,
                           bg_color=(255, 255, 255),
                           boundary_color=(0, 0, 0)):
    """
    Outline where:
      - boundaries are boundary_color
      - any pixel whose label is in selected_labels is filled with its hex color (interior only)
    """
    H, W = labels.shape
    boundaries = compute_boundaries(labels)

    arr = np.ones((H, W, 3), dtype=np.uint8) * np.array(bg_color, dtype=np.uint8)
    arr[boundaries] = np.array(boundary_color, dtype=np.uint8)

    interior_mask = (~boundaries)
    ys, xs = np.where(interior_mask)
    for y, x in zip(ys, xs):
        lbl = labels[y, x]
        if 0 <= lbl < len(subset_hex) and lbl in selected_labels:
            arr[y, x] = np.array(hex_to_rgb(subset_hex[lbl]), dtype=np.uint8)

    return Image.fromarray(arr, mode="RGB")


def build_color_region_counts(labels: np.ndarray):
    """
    Count how many connected regions exist per palette label_idx.
    Returns dict: {label_idx: count}
    """
    H, W = labels.shape
    visited = np.zeros_like(labels, dtype=bool)
    counts = {}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y0 in range(H):
        for x0 in range(W):
            if visited[y0, x0]:
                continue
            label_idx = int(labels[y0, x0])
            visited[y0, x0] = True
            stack = [(y0, x0)]
            while stack:
                cy, cx = stack.pop()
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        if not visited[ny, nx] and labels[ny, nx] == label_idx:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            counts[label_idx] = counts.get(label_idx, 0) + 1

    return counts


# ============================================================
# Core pipeline used in Tab 1
# ============================================================

def paint_by_numbers_image(
    image: Image.Image,
    num_colors=None,
    granularity=1,
    dpi=300,
    min_region_edge_in: float = 0.04,
):
    """
    Full pipeline:
      1. Quantize with full palette to see usage.
      2. Pick top `num_colors` from the palette.
      3. Re-quantize using only that subset.
      4. Enforce minimum physical region size.
      5. Rebuild colored image (matches outline).
      6. Build outline (boundaries only).

    Returns:
      colored_img      : PIL Image RGB
      outline_preview  : PIL Image RGB
      labels_merged    : (H,W) np.int16
      subset_hex       : (K,) np.ndarray
      subset_nums      : (K,) np.ndarray
      colored_arr      : (H,W,3) uint8
    """
    full_palette_rgb, full_palette_nums, full_palette_hex = build_palette(PALETTE_DICT)
    N = len(full_palette_nums)

    # pick subset by usage
    if num_colors is None or num_colors >= N:
        selected_idx = np.arange(N, dtype=np.int32)
    else:
        _, labels_full = quantize_to_palette(image, full_palette_rgb, granularity=granularity)
        counts = np.bincount(labels_full.ravel(), minlength=N)
        order = np.argsort(counts)[::-1]
        order = order[counts[order] > 0]

        if len(order) == 0:
            selected_idx = np.arange(min(num_colors, N), dtype=np.int32)
        else:
            selected_idx = order[:num_colors]

    subset_palette_rgb = full_palette_rgb[selected_idx]
    subset_nums = np.array([full_palette_nums[i] for i in selected_idx], dtype=np.int32)
    subset_hex = np.array([full_palette_hex[i] for i in selected_idx])

    # quantize with reduced palette
    _, labels = quantize_to_palette(image, subset_palette_rgb, granularity=granularity)

    # enforce min region size
    if min_region_edge_in > 0.0:
        min_edge_px = max(1, int(round(min_region_edge_in * dpi)))
    else:
        min_edge_px = 0

    labels_merged = enforce_min_region_size(labels.copy(), min_edge_px=min_edge_px).astype(np.int16)

    # rebuild color image
    H, W = labels_merged.shape
    flat = labels_merged.ravel()
    flat = np.clip(flat, 0, len(subset_palette_rgb) - 1)
    colored_arr = subset_palette_rgb[flat].reshape(H, W, 3).astype(np.uint8)
    colored_img = Image.fromarray(colored_arr, mode="RGB")

    # outline preview
    outline_preview = create_base_outline(labels_merged)

    return colored_img, outline_preview, labels_merged, subset_hex, subset_nums, colored_arr


# ============================================================
# Streamlit UI
# ============================================================

st.set_page_config(page_title="Paint by Numbers Generator", layout="wide")
st.title("🎨 Custom Paint-by-Numbers Generator")

tab_generate, tab_interactive = st.tabs(["1️⃣ Generate Project", "2️⃣ Interactive Coloring"])

# ------------------------------------------------------------
# TAB 1: Generate Project
# ------------------------------------------------------------
with tab_generate:
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img_upload_tab1")

    if uploaded_file is not None:
        original = Image.open(uploaded_file).convert("RGB")
        orig_w, orig_h = original.size

        # Try to read DPI, default 300
        dpi_meta = original.info.get("dpi", (300, 300))
        default_dpi = dpi_meta[0] if isinstance(dpi_meta, tuple) else dpi_meta
        if default_dpi <= 0:
            default_dpi = 300

        aspect = orig_w / orig_h if orig_h != 0 else 1.0
        orig_w_in = orig_w / default_dpi
        orig_h_in = orig_h / default_dpi

        st.markdown(
            f"**Original size:** {orig_w} × {orig_h} px "
            f"(≈ {orig_w_in:.2f}\" × {orig_h_in:.2f}\" at {default_dpi} DPI)"
        )

        if "last_filename" not in st.session_state or st.session_state.last_filename != uploaded_file.name:
            st.session_state.last_filename = uploaded_file.name
            st.session_state.aspect = aspect
            st.session_state.dpi = default_dpi
            st.session_state.out_width_in = orig_w_in
            st.session_state.out_height_in = orig_h_in

        def update_height_in():
            ar = st.session_state.aspect
            w_in = st.session_state.out_width_in
            st.session_state.out_height_in = w_in / ar if ar != 0 else st.session_state.out_height_in

        def update_width_in():
            ar = st.session_state.aspect
            h_in = st.session_state.out_height_in
            st.session_state.out_width_in = h_in * ar

        col_size1, col_size2, col_size3 = st.columns(3)
        with col_size1:
            st.number_input(
                "Output width (inches)",
                min_value=1.0,
                max_value=80.0,
                value=st.session_state.out_width_in,
                step=0.5,
                key="out_width_in",
                on_change=update_height_in,
            )
        with col_size2:
            st.number_input(
                "Output height (inches)",
                min_value=1.0,
                max_value=80.0,
                value=st.session_state.out_height_in,
                step=0.5,
                key="out_height_in",
                on_change=update_width_in,
            )
        with col_size3:
            st.number_input(
                "DPI (dots per inch)",
                min_value=72,
                max_value=600,
                value=st.session_state.dpi,
                step=10,
                key="dpi",
            )

        out_w_in = st.session_state.out_width_in
        out_h_in = st.session_state.out_height_in
        dpi = st.session_state.dpi

        out_w_px = int(round(out_w_in * dpi))
        out_h_px = int(round(out_h_in * dpi))

        st.markdown(
            f"**Final working size:** {out_w_in:.2f}\" × {out_h_in:.2f}\" at {dpi} DPI "
            f"→ {out_w_px} × {out_h_px} px"
        )

        col_controls1, col_controls2 = st.columns(2)
        with col_controls1:
            num_colors = st.slider(
                "Number of colors (auto-picked from your palette by usage)",
                min_value=2,
                max_value=len(PALETTE_DICT),
                value=min(40, len(PALETTE_DICT)),
                step=1,
            )
        with col_controls2:
            granularity = st.slider(
                "Granularity (bigger = simpler regions)",
                min_value=1,
                max_value=10,
                value=4,
                step=1,
            )

        min_region_edge_in = st.number_input(
            "Minimum region edge (inches, 0 = no merging)",
            min_value=0.0,
            max_value=1.0,
            value=0.04,
            step=0.01,
        )

        resized = original.resize((out_w_px, out_h_px), Image.LANCZOS)

        st.subheader("Preview (resized input)")
        st.image(
            resized,
            caption=f"Resized image ({out_w_in:.2f}\" × {out_h_in:.2f}\" @ {dpi} DPI)",
            width="stretch",
        )

        if st.button("Generate paint-by-numbers (with min region edge)", type="primary"):
            with st.spinner("Generating quantized image + internal outline preview..."):
                (
                    colored_img,
                    outline_preview,
                    labels_merged,
                    subset_hex,
                    subset_nums,
                    colored_arr,
                ) = paint_by_numbers_image(
                    resized,
                    num_colors=num_colors,
                    granularity=granularity,
                    dpi=dpi,
                    min_region_edge_in=min_region_edge_in,
                )

            col1, col2 = st.columns(2)
            with col1:
                st.image(
                    colored_img,
                    caption=(
                        f"Quantized image ({num_colors} colors, "
                        f"min region edge ≥ {min_region_edge_in:.2f}\" if > 0)"
                    ),
                    width="stretch",
                )
            with col2:
                st.image(
                    outline_preview,
                    caption="Internal outline preview (boundaries only, no labels)",
                    width="stretch",
                )

            base_name = os.path.splitext(uploaded_file.name)[0]
            size_tag = f"{out_w_in:.2f}x{out_h_in:.2f}in_{dpi}dpi".replace(".", "p")

            colors_filename = f"{base_name}_colors_{size_tag}.png"
            colored_buf = BytesIO()
            colored_img.save(colored_buf, format="PNG")
            colored_buf.seek(0)

            outline_preview_filename = f"{base_name}_outline_preview_{size_tag}.png"
            outline_preview_buf = BytesIO()
            outline_preview.save(outline_preview_buf, format="PNG")
            outline_preview_buf.seek(0)

            st.subheader("Downloads (images)")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "⬇️ Download color image",
                    data=colored_buf,
                    file_name=colors_filename,
                    mime="image/png",
                )
            with dl_col2:
                st.download_button(
                    "⬇️ Download outline preview (no labels)",
                    data=outline_preview_buf,
                    file_name=outline_preview_filename,
                    mime="image/png",
                )

            # Project file
            proj_buf = BytesIO()
            np.savez_compressed(
                proj_buf,
                labels=labels_merged,
                subset_hex=subset_hex,
                subset_nums=subset_nums,
                colored_arr=colored_arr,
                dpi=np.int32(dpi),
                out_w_in=np.float32(out_w_in),
                out_h_in=np.float32(out_h_in),
                min_region_edge_in=np.float32(min_region_edge_in),
            )
            proj_buf.seek(0)

            project_filename = f"{base_name}_paint_by_numbers_project_{size_tag}.npz"

            st.subheader("Download project file")
            st.download_button(
                "⬇️ Download project (.npz)",
                data=proj_buf,
                file_name=project_filename,
                mime="application/octet-stream",
            )

    else:
        st.info("Upload an image above to start.")


# ------------------------------------------------------------
# TAB 2: Interactive Coloring
# ------------------------------------------------------------
with tab_interactive:
    st.markdown("Upload a saved **project (.npz)** and click regions to highlight all of that color.")

    proj_file = st.file_uploader("Upload project file (.npz)", type=["npz"], key="proj_upload_tab2")

    if proj_file is not None:
        data = np.load(proj_file, allow_pickle=True)
        labels = data["labels"]
        subset_hex = data["subset_hex"]
        subset_nums = data["subset_nums"]
        colored_arr = data["colored_arr"]

        H, W = labels.shape

        # Initialize state for this project (once per file/shape)
        proj_key = f"{proj_file.name}_{H}x{W}"
        if st.session_state.get("proj_key") != proj_key:
            st.session_state.proj_key = proj_key
            st.session_state.labels = labels
            st.session_state.subset_hex = subset_hex
            st.session_state.subset_nums = subset_nums
            st.session_state.colored_arr = colored_arr
            st.session_state.selected_labels = set()
            st.session_state.color_region_counts = build_color_region_counts(labels)

        labels = st.session_state.labels
        subset_hex = st.session_state.subset_hex
        subset_nums = st.session_state.subset_nums
        colored_arr = st.session_state.colored_arr
        selected_labels = st.session_state.selected_labels
        color_region_counts = st.session_state.color_region_counts

        st.subheader("Interactive outline")

        # Render current outline state
        view_img = render_colored_outline(labels, subset_hex, selected_labels)

        st.write("Click a region to toggle that color on/off. All regions of that color will update.")

        # Single interactive outline (no extra st.image here)
        coords = streamlit_image_coordinates(view_img, key="clickable_outline")

        # coords are in original pixel space (no scaling), so map directly
        if coords is not None:
            x_orig = int(coords["x"])
            y_orig = int(coords["y"])

            x_orig = max(0, min(W - 1, x_orig))
            y_orig = max(0, min(H - 1, y_orig))

            label_idx = int(labels[y_orig, x_orig])
            if 0 <= label_idx < len(subset_hex):
                # Toggle selection
                if label_idx in selected_labels:
                    selected_labels.remove(label_idx)
                else:
                    selected_labels.add(label_idx)

                st.session_state.selected_labels = selected_labels

                # Toast with color info
                hex_str = subset_hex[label_idx]
                paint_num = subset_nums[label_idx]
                color_name = PALETTE_DICT.get(hex_str, ("?", "Unknown"))[1]
                num_regions = color_region_counts.get(label_idx, 0)
                st.toast(
                    f"Color #{paint_num} — {color_name} ({hex_str}), "
                    f"{num_regions} region(s).",
                    icon="🎨",
                )

        # Re-render after potential click
        view_img = render_colored_outline(labels, subset_hex, selected_labels)
        st.image(
            view_img,
            caption="Outline with selected colors filled (boundaries in black).",
            width="stretch",
        )

        st.subheader("Final work (full quantized image)")
        final_img = Image.fromarray(colored_arr, mode="RGB")
        st.image(
            final_img,
            caption="Full quantized paint-by-numbers image",
            width="stretch",
        )

    else:
        st.info("Upload a project (.npz) generated from Tab 1 to start.")
