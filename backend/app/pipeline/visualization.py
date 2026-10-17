"""Result images (overlays) and the 5-panel matplotlib report from the notebook."""
import base64

import cv2
import numpy as np

from app import config

DISC_COLOR = (0, 220, 0)
CUP_COLOR = (30, 144, 255)
VERDICT_COLORS = {"normal": "green", "early_glaucoma": "orange", "advanced_glaucoma": "red"}


def overlay_cam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = config.CAM_ALPHA) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    cam_r = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip(heat * alpha + img_rgb * (1.0 - alpha), 0, 255))


def overlay_disc_cup(crop_rgb: np.ndarray, disc_mask: np.ndarray, cup_mask: np.ndarray) -> np.ndarray:
    """Disc in green, cup in blue, blended 35% over the crop (inside the disc only)."""
    out = crop_rgb.copy()
    inside = disc_mask > 0
    if not np.any(inside):
        return out
    colors = np.zeros_like(crop_rgb)
    colors[inside] = DISC_COLOR
    colors[cup_mask > 0] = CUP_COLOR
    out[inside] = cv2.addWeighted(crop_rgb[inside], 0.65, colors[inside], 0.35, 0)
    return out


def draw_roi_box(raw_rgb: np.ndarray, box, thickness: int | None = None) -> np.ndarray:
    """Original image with the YOLO ROI drawn as a red rectangle (for the API / frontend)."""
    out = raw_rgb.copy()
    if box is not None:
        thickness = thickness or max(2, round(max(out.shape[:2]) / 400))
        cv2.rectangle(out, box[:2], box[2:], (255, 0, 0), thickness)
    return out


def fit_within(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale (never upscale) so that the longer side is at most `max_side`."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def encode_png_base64(img: np.ndarray) -> str:
    """RGB (HxWx3) or grayscale (HxW) uint8 image -> base64-encoded PNG."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_report(result):
    """Recreates the notebook's 5-panel diagnostic figure. Returns a matplotlib Figure.

    `result` is an app.pipeline.result.PipelineResult.
    """
    import matplotlib.pyplot as plt

    color = VERDICT_COLORS[result.label]
    fig, axes = plt.subplots(1, 5, figsize=(24, 5))

    axes[0].imshow(result.raw_rgb)
    if result.yolo_box:
        x1, y1, x2, y2 = result.yolo_box
        axes[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=2))
        axes[0].set_title("Oryginał + Detekcja ROI (YOLO)")
    else:
        axes[0].set_title("Wejście: Wycinek ROI")

    axes[1].imshow(result.vessel_mask, cmap="hot")
    axes[1].set_title("Naczynia krwionośne (U-Net)")

    axes[2].imshow(result.disc_cup_overlay)
    axes[2].set_title(f"Tarcza & Kielich (UNet++)\nvCDR: {result.vcdr:.3f}")

    axes[3].imshow(result.cam_overlay)
    axes[3].set_title("Grad-CAM XAI (Obszar Decyzji AI)")

    if result.stage2_probs is None:
        stage2_info = "Pominięto (Pacjent zdrowy)"
    else:
        stage2_info = f"Early: {result.stage2_probs[0]*100:.1f}% | Advanced: {result.stage2_probs[1]*100:.1f}%"
    report_text = (
        f"PODSUMOWANIE POTOKU AI\n"
        f"─────────────────────────────\n"
        f"• Wskaźnik vCDR: {result.vcdr:.3f}\n\n"
        f"• Etap 1 (Screening):\n"
        f"  - Zdrowy:  {result.stage1_probs[0]*100:.1f}%\n"
        f"  - Jaskra:  {result.stage1_probs[1]*100:.1f}%\n\n"
        f"• Etap 2 (Stopniowanie):\n"
        f"  {stage2_info}\n\n"
        f"─────────────────────────────\n"
        f"OSTATECZNY WERDYKT:\n"
        f"{result.verdict}"
    )
    axes[4].text(0.05, 0.5, report_text, fontsize=12, verticalalignment="center", color=color, weight="bold",
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor=color, linewidth=2))

    for ax in axes:
        ax.axis("off")
    fig.suptitle("Automatyczna Diagnoza Jaskry: Pełny Potok Multimodalny", fontsize=15, weight="bold", y=1.03)
    fig.tight_layout()
    return fig
