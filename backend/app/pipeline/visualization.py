"""Result images (overlays, encoding) and the 2x5 matplotlib report from new_e2e.ipynb."""
import base64

import cv2
import numpy as np

from app import config

DISC_COLOR = (0, 220, 0)
CUP_COLOR = (30, 144, 255)
ROI_BOX_COLOR = (0, 255, 0)  # lime, as in the notebook
VERDICT_COLORS = {"normal": "#198754", "early_glaucoma": "#e67e22", "advanced_glaucoma": "#c10a27"}

PNG = "image/png"
JPEG = "image/jpeg"


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    cam_r = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_r = np.clip(cam_r, 0.0, 1.0)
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
    """Original image with the YOLO ROI drawn as a lime rectangle (for the API / frontend)."""
    out = raw_rgb.copy()
    if box is not None:
        thickness = thickness or max(2, round(max(out.shape[:2]) / 400))
        cv2.rectangle(out, box[:2], box[2:], ROI_BOX_COLOR, thickness)
    return out


def fit_within(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale (never upscale) so that the longer side is at most `max_side`."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def encode_base64(img: np.ndarray, mime: str = JPEG) -> str:
    """RGB (HxWx3) or grayscale (HxW) uint8 image -> base64-encoded JPEG or PNG."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if mime == JPEG:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
    else:
        ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"{mime} encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_report(result):
    """Recreates the notebook's 2x5 diagnostic figure. Returns a matplotlib Figure.

    `result` is an app.pipeline.result.PipelineResult.
    """
    import matplotlib.pyplot as plt

    color = VERDICT_COLORS[result.label]
    fig, axes = plt.subplots(2, 5, figsize=(25, 10))

    axes[0, 0].imshow(result.raw_rgb)
    if result.yolo_box:
        x1, y1, x2, y2 = result.yolo_box
        axes[0, 0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", linewidth=2.5))
    axes[0, 0].set_title("1. Pełne dno oka + YOLO ROI", weight="bold")
    axes[0, 1].imshow(result.vessel_mask, cmap="hot")
    axes[0, 1].set_title("2. Naczynia krwionośne (U-Net)\n(Kanał zielony + CLAHE)", weight="bold")
    axes[0, 2].imshow(result.disc_cup_overlay)
    axes[0, 2].set_title(f"3. Tarcza i Kielich (UNet++)\nWyliczone vCDR = {result.vcdr:.3f}", weight="bold")
    axes[0, 3].imshow(overlay_heatmap(result.raw_rgb, result.full_cam_map, config.CAM_ALPHA_FULL))
    axes[0, 3].set_title("4. Soft-Voting Grad-CAM++\n(Rzutowany na pełne dno oka)", weight="bold")

    votes = "\n".join(f"  • {name}: {p * 100:.1f}% Adv" for name, p in result.member_advanced.items())
    report_text = (
        f"RAPORT KASKADY AI (SOFT-VOTING)\n"
        f"────────────────────────────────\n"
        f"• Biomarker vCDR: {result.vcdr:.3f}\n\n"
        f"• Etap 1 (Screening):\n"
        f"  - Zdrowy: {result.stage1_probs[0] * 100:.1f}% | Jaskra: {result.stage1_probs[1] * 100:.1f}%\n\n"
        f"• Etap 2 (Głosy na Advanced):\n"
        f"{votes}\n"
        f"  → Ważony Soft-Voting: {result.soft_vote_advanced * 100:.1f}%\n"
        f"────────────────────────────────\n"
        f"WERDYKT:\n{result.verdict}"
    )
    axes[0, 4].text(0.02, 0.5, report_text, fontsize=10.5, verticalalignment="center", color=color, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor=color, linewidth=2.5))

    titles = {
        "gradcam": "A. Klasyczny Grad-CAM",
        "gradcam_pp": "B. Grad-CAM++",
        "eigencam": "C. Eigen-CAM (SVD)",
        "input_grad": "D. Input × Gradient",
    }
    for idx, (key, title) in enumerate(titles.items()):
        axes[1, idx].imshow(overlay_heatmap(result.crop_rgb, result.xai_maps[key], config.CAM_ALPHA_ROI))
        axes[1, idx].set_title(title, weight="bold", color="#003865")

    strips = [cv2.resize(overlay_heatmap(result.crop_rgb, cam, config.CAM_ALPHA_ROI), (160, 160))
              for cam in result.member_gradcam_pp.values()]
    axes[1, 4].imshow(np.concatenate(strips, axis=1))
    axes[1, 4].set_title("E. Porównanie uwagi 3 modeli\n(" + " | ".join(result.member_gradcam_pp) + ")",
                         weight="bold", color="#c10a27")

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Wyjaśnialność diagnozy jaskry (XAI): 4 metody map gorąca + ważony komitet Soft-Voting",
                 fontsize=15, weight="bold", y=1.02)
    fig.tight_layout()
    return fig
