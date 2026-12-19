"""
set_cards.py - code shared by the SET notebooks.

  set_training.ipynb       reference photos -> DINOv2 embeddings -> trained classifiers (set_classifiers.joblib)
  segment_cards.ipynb      game photo -> cards -> count/shape/colour/shading -> valid SETs

Both notebooks import this file, so cards are found, straightened and embedded exactly
the same way in training and in the game. Settings that change what DINOv2 sees are kept
in PREP; training saves them in the classifier file and the game notebook reads them back.
"""
from itertools import combinations
from pathlib import Path
import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- constants
ATTRIBUTES = ["count", "shape", "color", "shading"]
VALUES = {
    "count": [1, 2, 3],
    "shape": ["diamond", "oval", "squiggle"],
    "color": ["red", "green", "purple"],
    "shading": ["solid", "striped", "open"],
}

# Reference photo layout: rows top->bottom = shading, columns left->right = count
REFERENCE_ROWS = ["solid", "striped", "open"]
REFERENCE_COLS = [1, 2, 3]

# Settings that change what DINOv2 sees. They must match between training and the game,
# so the classifier file stores them and the game notebook uses the stored copy.
DEFAULT_PREP = {
    "max_side": 1600,                 # downscale the photo's longer side to this
    "card_size": (250, 350),          # short and long side of the straightened card, in pixels
    "card_orientation": "landscape",  # SET cards are dealt landscape
    "dino_model": "dinov2_vitb14",    # dinov2_vits14 (fast) / vitb14 / vitl14 / vitg14 (slow)
    "dino_input": (322, 448),         # (height, width) fed to DINOv2; multiples of 14
}

# Which SAM 2 masks count as cards (these only choose masks; they don't change what DINOv2 sees)
DEFAULT_FILTERS = {
    "min_area_frac": 1 / 150,     # card area as a fraction of the photo
    "max_area_frac": 1 / 10,
    "min_rectangularity": 0.85,   # mask area / area of its tightest rotated rectangle
    "min_aspect": 0.55,           # short side / long side (SET cards ~0.65)
    "max_aspect": 0.85,
}

SAM2_MODELS = {  # (config inside the sam2 package, checkpoint file name)
    "tiny":      ("configs/sam2.1/sam2.1_hiera_t.yaml",  "sam2.1_hiera_tiny.pt"),
    "small":     ("configs/sam2.1/sam2.1_hiera_s.yaml",  "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large":     ("configs/sam2.1/sam2.1_hiera_l.yaml",  "sam2.1_hiera_large.pt"),
}
SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- images
def load_image(path, max_side):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Can't read {path} (HEIC photos must be exported as JPEG first)")
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:  # SAM 2 works at 1024 px internally; huge images just cost memory
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def show(img, title=None, size=10):
    plt.figure(figsize=(size, size * img.shape[0] / img.shape[1]))
    plt.imshow(img)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def color_masks(img, masks, alpha=0.55, seed=0):
    # Paint each mask in a random colour on top of the image
    rng = np.random.default_rng(seed)
    out = img.copy()
    for m in sorted(masks, key=lambda d: d["area"], reverse=True):
        seg = m["segmentation"]
        out[seg] = ((1 - alpha) * out[seg] + alpha * rng.integers(60, 255, 3)).astype(np.uint8)
    return out


def draw_labels(img, grid, texts, font_scale=0.8):
    # Write one or more centred lines of text on each card. texts: {(row, col): [line, ...]}
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for (r, c), lines in texts.items():
        card = grid[r][c]
        sizes = [cv2.getTextSize(t, font, font_scale, 2)[0] for t in lines]
        line_h = max(h for _, h in sizes) + 10
        y = card["cy"] - line_h * (len(lines) - 1) / 2
        for text, (tw, th) in zip(lines, sizes):
            pos = (int(card["cx"] - tw / 2), int(y + th / 2))
            cv2.putText(out, text, pos, font, font_scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, text, pos, font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
            y += line_h
    return out


# ---------------------------------------------------------------- SAM 2
def load_sam2_generator(model_size="large", points_per_side=32, checkpoint_dir=".", device=None):
    # Download the SAM 2 checkpoint if needed (no account required) and build the mask generator
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    cfg, ckpt_name = SAM2_MODELS[model_size]
    ckpt = Path(checkpoint_dir) / ckpt_name
    if not ckpt.exists():
        print(f"Downloading {ckpt_name} ...")
        urllib.request.urlretrieve(SAM2_URL + ckpt_name, ckpt)
    device = device or get_device()
    print(f"SAM 2 '{model_size}' on {device}" + ("" if device == "cuda" else " (slow - on Colab, use a T4 GPU runtime)"))
    model = build_sam2(cfg, str(ckpt), device=device)
    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=points_per_side,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=500,  # removes tiny holes and islands
    )


# ---------------------------------------------------------------- card selection
def clean_mask(seg):
    # Keep only the largest connected piece of a mask and fill any holes in it.
    # SAM masks sometimes include small stray fragments elsewhere in the photo (e.g. a sliver
    # of a neighbouring card) or leave holes where a card's symbols are.
    # Returns (solid mask, outline contour, [x, y, w, h] box, number of separate pieces).
    contours, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    solid = np.zeros(seg.shape, np.uint8)
    cv2.drawContours(solid, [c], -1, 1, thickness=cv2.FILLED)
    return solid.astype(bool), c, list(cv2.boundingRect(c)), len(contours)


def shape_stats(contour):
    # Rectangularity (area / tightest rotated rectangle) and aspect ratio (short/long side)
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    if rw == 0 or rh == 0:
        return 0.0, 0.0
    return cv2.contourArea(contour) / (rw * rh), min(rw, rh) / max(rw, rh)


def bbox_inside(inner, outer, tol=5):
    x, y, w, h = inner
    X, Y, W, H = outer
    return x >= X - tol and y >= Y - tol and x + w <= X + W + tol and y + h <= Y + H + tol


def frac_inside(a, b):
    # Fraction of mask a's pixels that lie inside mask b
    return (a["segmentation"] & b["segmentation"]).sum() / max(a["area"], 1)


def select_cards(masks, img_area, n_cards, filters=None, verbose=True):
    f = {**DEFAULT_FILTERS, **(filters or {})}
    log = print if verbose else (lambda *a, **k: None)

    # 1) Clean each mask (largest piece, holes filled), then keep only card-like shapes
    cands = []
    for m in masks:
        cleaned = clean_mask(m["segmentation"])
        if cleaned is None:
            continue
        seg, contour, bbox, pieces = cleaned
        area = int(seg.sum())
        if not (f["min_area_frac"] * img_area <= area <= f["max_area_frac"] * img_area):
            continue
        rect, aspect = shape_stats(contour)
        if rect < f["min_rectangularity"] or not (f["min_aspect"] <= aspect <= f["max_aspect"]):
            continue
        cands.append({**m, "segmentation": seg, "area": area, "bbox": bbox, "contour": contour,
                      "sam_bbox": m["bbox"], "pieces": pieces})
    log(f"  {len(masks)} SAM masks -> {len(cands)} card-shaped")

    # 2) Drop masks that cover 2+ separate candidates (two neighbouring cards merged into one)
    def covers_several(c):
        inside = [o for o in cands
                  if o is not c and o["area"] >= 0.3 * c["area"]
                  and bbox_inside(o["bbox"], c["bbox"]) and frac_inside(o, c) > 0.9]
        return any(frac_inside(inside[i], inside[j]) < 0.1
                   for i in range(len(inside)) for j in range(i + 1, len(inside)))

    n_before = len(cands)
    cands = [c for c in cands if not covers_several(c)]
    log(f"  -> {len(cands)} after removing {n_before - len(cands)} mask(s) spanning several cards")

    # 3) Largest first; skip anything mostly inside a card already kept
    cands.sort(key=lambda d: d["area"], reverse=True)
    kept = []
    for c in cands:
        if not any(frac_inside(c, k) > 0.5 for k in kept):
            kept.append(c)
    log(f"  -> {len(kept)} after removing {len(cands) - len(kept)} duplicate(s) inside another card")

    # 4) Still too many? Keep those closest to the typical card size
    if len(kept) > n_cards:
        med = np.median([k["area"] for k in kept])
        kept.sort(key=lambda d: abs(np.log(d["area"] / med)))
        kept = kept[:n_cards]
        log(f"  -> {len(kept)} closest to the typical card size")
    return kept


def sort_into_grid(cards):
    # Group into rows by centre-y, then sort each row left to right
    if not cards:
        return []
    for c in cards:
        x, y, w, h = c["bbox"]
        c["cx"], c["cy"] = x + w / 2, y + h / 2
    min_side = np.median([min(c["bbox"][2], c["bbox"][3]) for c in cards])
    rows = []
    for c in sorted(cards, key=lambda c: c["cy"]):
        if rows and abs(c["cy"] - np.mean([r["cy"] for r in rows[-1]])) < 0.5 * min_side:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [sorted(r, key=lambda c: c["cx"]) for r in rows]


# Where the dividing lines between the 3 rows and 3 columns of a reference photo lie, as a
# fraction of the photo's height and width
REFERENCE_ROW_LINES = (0.375, 0.635)
REFERENCE_COL_LINES = (0.375, 0.645)


def place_in_grid(cards, img_shape, row_lines=REFERENCE_ROW_LINES, col_lines=REFERENCE_COL_LINES, margin=0.03):
    # Put each card of a 3x3 reference photo in its (row, col) spot by where it lies in the photo,
    # not by counting cards from the left, so a card or placeholder SAM missed can't shift the others.
    # Returns (3x3 list of cards, None where nothing was found; problem text, or None if all is well).
    h, w = img_shape[:2]
    grid = [[None] * (len(col_lines) + 1) for _ in range(len(row_lines) + 1)]
    for card in cards:
        x, y, bw, bh = card["bbox"]
        card["cx"], card["cy"] = x + bw / 2, y + bh / 2
        fx, fy = card["cx"] / w, card["cy"] / h
        if min(abs(fx - v) for v in col_lines) < margin or min(abs(fy - v) for v in row_lines) < margin:
            return grid, f"a card at {fx:.0%} across, {fy:.0%} down is too close to a dividing line"
        r, c = sum(fy > v for v in row_lines), sum(fx > v for v in col_lines)
        if grid[r][c] is not None:
            return grid, f"two cards fall in row {r + 1}, column {c + 1}"
        grid[r][c] = card
    return grid, (None if cards else "no cards found")


def find_cards(img, generator, n_cards, filters=None, verbose=True):
    # SAM 2 masks -> the n_cards card masks -> grid of rows. Returns (all masks, cards, grid)
    masks = generator.generate(img)
    cards = select_cards(masks, img.shape[0] * img.shape[1], n_cards, filters, verbose)
    return masks, cards, sort_into_grid(cards)


def report_stray_pieces(grid):
    # Cards whose SAM mask had stray pieces (these would have stretched SAM's own bounding box)
    for r, row in enumerate(grid):
        for c, card in enumerate(row):
            if card["pieces"] > 1:
                print(f"  r{r}_c{c}: SAM's mask had {card['pieces']} separate pieces; "
                      f"SAM box {[round(v) for v in card['sam_bbox']]} -> card box {card['bbox']}")


# ---------------------------------------------------------------- straightening
def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()  # x+y, y-x
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def card_corners(contour):
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):  # rounded corners: grow eps until 4 vertices
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))


def rectify(img, corners, size, orientation="auto"):
    # Perspective-warp a card to a flat image of the given size.
    # orientation: "auto" keeps the card as it lies in the photo; "portrait"/"landscape" force one.
    tl, tr, br, bl = corners
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    short, long_ = sorted(size)
    landscape = (w > h) if orientation == "auto" else (orientation == "landscape")
    out_w, out_h = (long_, short) if landscape else (short, long_)
    # turn the card 90 degrees if its shape in the photo doesn't match the output shape
    src = np.array([tl, tr, br, bl] if (w > h) == landscape else [bl, tl, tr, br], np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (out_w, out_h))


def straighten_grid(img, grid, prep):
    # {(row, col): straightened RGB card image}. Empty spots (None, from place_in_grid) are left out.
    return {(r, c): rectify(img, card_corners(card["contour"]), prep["card_size"], prep["card_orientation"])
            for r, row in enumerate(grid) for c, card in enumerate(row) if card is not None}


def show_card_grid(images, titles=None, n_cols=None, cell_width=2.6, title_size=9):
    # images: {(row, col): img} or a list. Plots them in a grid with optional titles.
    if len(images) == 0:
        print("No cards to show.")
        return
    if isinstance(images, dict):
        keys = list(images)
        n_rows = max(k[0] for k in keys) + 1
        n_cols = max(k[1] for k in keys) + 1
    else:
        keys = list(range(len(images)))
        n_cols = n_cols or min(9, len(images))
        n_rows = -(-len(images) // n_cols)
    first = images[keys[0]]
    ratio = first.shape[0] / first.shape[1]
    lines = max((len(str(titles.get(k, "")).splitlines()) for k in keys), default=1) if titles else 0
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(cell_width * n_cols, (cell_width * ratio + 0.2 * lines + 0.1) * n_rows))
    for ax in axes.ravel():
        ax.axis("off")
    for k in keys:
        r, c = k if isinstance(k, tuple) else divmod(k, n_cols)
        axes[r, c].imshow(images[k])
        if titles and k in titles:
            axes[r, c].set_title(titles[k], fontsize=title_size)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- reference photos (training)
def parse_reference_name(path):
    # "red_diamond.jpg", "purple_squiggles_2.jpg" -> ("red", "diamond"); anything else -> None
    parts = Path(path).stem.lower().replace("-", "_").replace(" ", "_").split("_")
    if len(parts) < 2:
        return None
    color, shape = parts[0], parts[1]
    if shape.endswith("s"):
        shape = shape[:-1]
    if color in VALUES["color"] and shape in VALUES["shape"]:
        return color, shape
    return None


def reference_label(color, shape, row, col):
    return {"count": REFERENCE_COLS[col], "shape": shape, "color": color, "shading": REFERENCE_ROWS[row]}


# ---------------------------------------------------------------- colour and count from pixels
# DINOv2 is partly colour-blind by design, and counting is easy to do exactly, so these two
# attributes can be read straight from the card's pixels instead.
#
# Colour: the ink's hue relative to the card's own paper colour, as an angle on the colour
# wheel (a*/b* plane of CIE Lab): red ~25, green ~165, purple ~305 degrees. Measuring against
# the paper cancels most of the lighting's colour cast. The training notebook can measure the
# angles of your own cards and store them in the classifier file; these are used otherwise.
DEFAULT_COLOR_ANGLES = {"red": 25.0, "green": 165.0, "purple": 305.0}


def paper_model(lab, ink_delta, iterations=3):
    # The paper's Lab colour at every pixel, as a smooth (quadratic) surface fitted to the
    # pixels that look like paper. A shadow or uneven light across the card is then part of
    # "paper" instead of being mistaken for ink.
    h, w = lab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx / w - 0.5).ravel(), (yy / h - 0.5).ravel()
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    pixels = lab.reshape(-1, 3)
    L = pixels[:, 0]
    use = L >= np.percentile(L, 50)  # start from the brighter half: symbols never cover half the card
    for _ in range(iterations):
        step = max(1, int(use.sum() // 20000))  # a sample is plenty for 6 coefficients
        idx = np.flatnonzero(use)[::step]
        coef, *_ = np.linalg.lstsq(A[idx], pixels[idx], rcond=None)
        fit = A @ coef
        use = np.linalg.norm(pixels - fit, axis=1) < ink_delta / 2  # pixels close to the fit are paper
    return fit.reshape(h, w, 3)


# A placeholder (a piece of paper in a missing card's spot) has no mark shaped like a SET symbol.
# Symbols are about 3/4 as tall as the inner card, so half is a safe cut-off.
MIN_SYMBOL_HEIGHT = 0.5


def symbol_height(card_img, margin=0.06, min_width=0.10, max_width=0.45):
    # Height of the tallest symbol-like mark on a straightened card, as a fraction of its inner
    # area (0.0 if there is none). Ruled lines don't count: they are too thin or run off the edge.
    h, w = card_img.shape[:2]
    my, mx = int(h * margin), int(w * margin)
    inner = np.ascontiguousarray(card_img[my:h - my, mx:w - mx])
    lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.linalg.norm(lab - paper_model(lab, ink_delta=22), axis=2)  # difference from the paper
    H, W = distance.shape
    tallest = 0.0
    for delta in (8, 12, 16, 22):  # the low values catch faint outlines, the high ones ignore dirt and shadow
        ink = cv2.morphologyEx((distance > delta).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        for x, y, bw, bh, _ in stats[1:]:
            touches_edge = x == 0 or y == 0 or x + bw >= W or y + bh >= H
            if not touches_edge and min_width * W <= bw <= max_width * W:
                tallest = max(tallest, float(bh / H))
    return tallest


def is_blank(card_img, threshold=MIN_SYMBOL_HEIGHT):
    return symbol_height(card_img) < threshold


def analyse_ink(card_img, margin=0.06, ink_delta=22):
    # Find the symbols on a straightened card. Returns a dict with:
    #   n_symbols, ambiguous (a blob that's neither clearly a symbol nor clearly a speck),
    #   angle (ink hue in degrees, relative to the paper), symbol_mask (inner-area mask)
    h, w = card_img.shape[:2]
    my, mx = int(h * margin), int(w * margin)
    inner = np.ascontiguousarray(card_img[my:h - my, mx:w - mx])
    lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB).astype(np.float32)
    paper = paper_model(lab, ink_delta)  # the paper's colour at every pixel (handles shadows)
    ink = (np.linalg.norm(lab - paper, axis=2) > ink_delta).astype(np.uint8)

    # join stripes and outlines into one blob per symbol, then find the blobs
    k = max(3, round(inner.shape[1] / 60))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    H, W = closed.shape
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw >= W or y + bh >= H:
            continue  # touches the edge: a shadow or a sliver of table, never a symbol
        blobs.append((int(area), i))
    blobs.sort(reverse=True)
    if not blobs:
        return {"n_symbols": 0, "ambiguous": True, "angle": None, "symbol_mask": np.zeros_like(ink, bool)}

    biggest = blobs[0][0]
    symbols = [i for area, i in blobs if area >= 0.25 * biggest]
    ambiguous = any(0.1 * biggest <= area < 0.4 * biggest for area, _ in blobs)
    symbol_mask = np.isin(labels, symbols) & (ink > 0)

    # ink colour relative to the paper under it, as an angle in the a*/b* plane
    a = np.median(lab[..., 1][symbol_mask] - paper[..., 1][symbol_mask])
    b = np.median(lab[..., 2][symbol_mask] - paper[..., 2][symbol_mask])
    angle = float(np.degrees(np.arctan2(b, a)) % 360)
    return {"n_symbols": len(symbols), "ambiguous": ambiguous, "angle": angle, "symbol_mask": symbol_mask}


def angle_gap(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def pixel_reading(card_img, color_angles=None):
    # Colour and count read from the pixels, in the same {attribute: (value, confidence)} form
    # as predict_cards. Colour confidence is 1.0 on a reference angle and 0.5 halfway between two.
    info = analyse_ink(card_img)
    angles = color_angles or DEFAULT_COLOR_ANGLES

    if info["angle"] is None:
        color = (min(angles), 0.0)
    else:
        gaps = sorted((angle_gap(info["angle"], ref), name) for name, ref in angles.items())
        (d1, best), (d2, _) = gaps[0], gaps[1]
        color = (best, d2 / (d1 + d2) if d1 + d2 > 0 else 1.0)

    n = info["n_symbols"]
    count = (min(max(n, 1), 3), 0.5 if (info["ambiguous"] or not 1 <= n <= 3) else 1.0)
    return {"color": color, "count": count, "angle": info["angle"], "n_symbols": n}


def mean_angle(angles):
    # Average of angles on a circle (so 350 and 10 average to 0, not 180)
    r = np.radians(angles)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


# ---------------------------------------------------------------- DINOv2
def load_dino(name, device=None):
    # DINOv2 from Meta's GitHub via torch.hub (no account needed). Frozen: never trained here.
    import torch
    device = device or get_device()
    model = torch.hub.load("facebookresearch/dinov2", name).eval().to(device)
    return model, device


def card_variants(img):
    # The card plus its 180-degree rotation and mirror images: a dealt card can lie either way round
    return [img, cv2.rotate(img, cv2.ROTATE_180), cv2.flip(img, 1), cv2.flip(img, 0)]


def embed_cards(model, device, images, input_hw, batch_size=16):
    # One embedding per image: DINOv2's [CLS] token + the average of its patch tokens, normalised
    import torch
    h, w = input_hw
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(images), batch_size):
        batch = np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR) for im in images[i:i + batch_size]])
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - mean) / std).to(device)
        with torch.no_grad():
            out = model.forward_features(x)
        f = torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(dim=1)], dim=1)
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats)


# ---------------------------------------------------------------- classifiers
def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # class_weight="balanced": a value seen on fewer cards (e.g. red, if some red cards are
    # missing from your deck) counts as much as the others during training
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))


def train_classifiers(X, labels):
    # One classifier per attribute, trained on all embeddings
    return {a: make_classifier().fit(X, [l[a] for l in labels]) for a in ATTRIBUTES}


def leave_one_card_out(X, labels, n_variants):
    # Predict each card with classifiers trained on all the *other* cards, averaging over its
    # variants exactly as the game does. Every variant and every duplicate copy of the held-out
    # card is left out together, so a twin in the training data can't make the test look easier.
    # X and labels hold n_variants consecutive rows per card.
    # Returns a list of {attribute: (value, probability)} per card, like predict_cards.
    import warnings
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    n_cards = len(X) // n_variants
    identity = {}
    groups = np.array([identity.setdefault(tuple(labels[i * n_variants][a] for a in ATTRIBUTES), len(identity))
                       for i in range(n_cards)]).repeat(n_variants)
    # sklearn warns when a held-out card is the only one with some value; that card is then
    # (correctly) counted as misread, so the warning adds nothing
    warnings.filterwarnings("ignore", message="Number of classes in training fold")
    results = [{} for _ in range(n_cards)]
    for a in ATTRIBUTES:
        y = np.array([l[a] for l in labels])
        classes = np.unique(y)  # cross_val_predict orders probability columns like this
        proba = cross_val_predict(make_classifier(), X, y, groups=groups, cv=LeaveOneGroupOut(),
                                  method="predict_proba", n_jobs=-1)
        proba = proba.reshape(n_cards, n_variants, -1).mean(axis=1)
        for i, p in enumerate(proba):
            k = int(p.argmax())
            results[i][a] = (classes[k].item(), float(p[k]))
    return results


def predict_cards(classifiers, X, n_variants):
    # X holds n_variants consecutive embeddings per card. Averages the class probabilities over
    # a card's variants. Returns a list of {attribute: (value, probability)} per card.
    results = []
    probs = {a: clf.predict_proba(X) for a, clf in classifiers.items()}
    for i in range(len(X) // n_variants):
        rows = slice(i * n_variants, (i + 1) * n_variants)
        card = {}
        for a, clf in classifiers.items():
            p = probs[a][rows].mean(axis=0)
            k = int(p.argmax())
            value = clf.classes_[k]
            card[a] = (value.item() if hasattr(value, "item") else value, float(p[k]))
        results.append(card)
    return results


def save_classifiers(path, classifiers, prep, report, extra=None):
    # extra: more items to store, e.g. {"color_angles": {...}} measured in training
    import joblib
    import sklearn
    joblib.dump({"format": 1, "classifiers": classifiers, "prep": dict(prep), "report": report,
                 "sklearn_version": sklearn.__version__, **(extra or {})}, path)


def load_classifiers(path):
    import joblib
    import sklearn
    data = joblib.load(path)
    if data.get("sklearn_version") != sklearn.__version__:
        print(f"Note: classifiers were saved with scikit-learn {data.get('sklearn_version')}, "
              f"this session has {sklearn.__version__}. If predictions look wrong, retrain.")
    return data


# ---------------------------------------------------------------- SET logic
def describe(label):
    # {"count": 2, "color": "green", ...} -> "2 green striped ovals"
    n = label["count"]
    return f"{n} {label['color']} {label['shading']} {label['shape']}{'s' if n > 1 else ''}"


def is_set(a, b, c):
    # Every attribute must be all-same (1 distinct value) or all-different (3), never 2
    return all(len({a[k], b[k], c[k]}) != 2 for k in ATTRIBUTES)


def find_sets(labels):
    # All index triples (i, j, k) of labels that form a SET
    return [t for t in combinations(range(len(labels)), 3) if is_set(*(labels[i] for i in t))]


SET_COLORS = [(255, 60, 60), (40, 200, 255), (255, 200, 0), (180, 90, 255), (60, 220, 90), (255, 120, 200)]


def draw_set(img, cards, set_cards_, color=(255, 60, 60), dim=0.35):
    # Dim everything except the three cards of one SET and outline those three
    out = (img * dim).astype(np.uint8)
    keep = np.zeros(img.shape[:2], bool)
    for card in set_cards_:
        keep |= card["segmentation"]
    out[keep] = img[keep]
    thick = max(3, img.shape[1] // 250)
    for card in set_cards_:
        cv2.drawContours(out, [card["contour"]], -1, color, thick, cv2.LINE_AA)
    return out
