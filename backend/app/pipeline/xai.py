"""Step 6: four XAI heat maps (Grad-CAM, Grad-CAM++, Eigen-CAM, Input x Gradient) for every
committee member, fused with the soft-voting weights. Math copied 1:1 from new_e2e.ipynb."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from timm.models.convnext import ConvNeXt
from timm.models.swin_transformer import SwinTransformer

from app import config
from app.models import CommitteeMember, Glaucoma2ClassModel

METHODS = ("gradcam", "gradcam_pp", "eigencam", "input_grad")


@dataclass
class XaiResult:
    maps: dict[str, np.ndarray]                # fused map per method, 224x224 in [0, 1]
    member_gradcam_pp: dict[str, np.ndarray]   # Grad-CAM++ of every committee member, 224x224


def target_layer(model: nn.Module) -> nn.Module:
    """Last spatial (7x7) layer of each architecture."""
    if isinstance(model, Glaucoma2ClassModel):
        return model.backbone.conv_head
    if isinstance(model, ConvNeXt):
        return model.stages[-1].blocks[-1]
    if isinstance(model, SwinTransformer):
        return model.norm
    return list(model.children())[-2]


def to_bchw(tensor: torch.Tensor) -> torch.Tensor:
    """Activations/gradients (also channels-last Swin/ViT outputs) -> [B, C, H, W]."""
    if tensor.ndim == 4:
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[3] > tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        s = int(np.sqrt(n))
        if s * s != n and int(np.sqrt(n - 1)) ** 2 == (n - 1):
            tensor = tensor[:, 1:, :]
            s = int(np.sqrt(n - 1))
        return tensor.permute(0, 2, 1).reshape(b, c, s, s)
    return tensor


def normalize_map(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    if np.max(cam) > np.min(cam):
        return (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
    return np.zeros_like(cam, dtype=np.float32)


def compute_maps(model: nn.Module, x: torch.Tensor, target_class: int) -> dict[str, np.ndarray]:
    """All four XAI maps of one model from a single forward + backward pass."""
    model.eval()
    model.zero_grad()
    store: dict[str, torch.Tensor] = {}
    layer = target_layer(model)
    fwd = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o.detach()))
    bwd = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0].detach()))
    try:
        x_in = x.clone().detach().requires_grad_(True)
        logits = model(x_in).float()
        logits[0, target_class].backward()
    finally:
        fwd.remove()
        bwd.remove()

    a = to_bchw(store["act"])[0].cpu().numpy()   # [C, H, W]
    g = to_bchw(store["grad"])[0].cpu().numpy()  # [C, H, W]

    # 1. Grad-CAM
    gradcam = normalize_map(np.sum(np.mean(g, axis=(1, 2), keepdims=True) * a, axis=0))

    # 2. Grad-CAM++
    g2, g3 = g ** 2, g ** 3
    sum_a = np.sum(a, axis=(1, 2), keepdims=True)
    alpha = g2 / (2.0 * g2 + sum_a * g3 + 1e-7)
    weights_pp = np.sum(alpha * np.maximum(g, 0), axis=(1, 2), keepdims=True)
    gradcam_pp = normalize_map(np.sum(weights_pp * a, axis=0))

    # 3. Eigen-CAM (first principal component of the activations)
    c, h, w = a.shape
    a_flat = a.reshape(c, h * w)
    a_centered = a_flat - np.mean(a_flat, axis=0, keepdims=True)
    try:
        _, _, vt = np.linalg.svd(a_centered, full_matrices=False)
        eigen = vt[0].reshape(h, w)
        with np.errstate(invalid="ignore", divide="ignore"):  # a flat map gives NaN, as in the notebook
            correlation = np.corrcoef(eigen.flatten(), gradcam.flatten())[0, 1]
        if correlation < 0:
            eigen = -eigen
    except Exception:
        eigen = gradcam.copy()
    eigencam = normalize_map(eigen)

    # 4. Input x Gradient
    inp_grad = x_in.grad[0].detach().cpu().numpy()
    inp_data = x_in[0].detach().cpu().numpy()
    saliency = np.mean(np.abs(inp_data * inp_grad), axis=0)
    saliency = cv2.GaussianBlur(saliency.astype(np.float32), config.INPUT_GRAD_BLUR, 0)
    input_grad = normalize_map(saliency)

    model.zero_grad(set_to_none=True)
    return {"gradcam": gradcam, "gradcam_pp": gradcam_pp, "eigencam": eigencam, "input_grad": input_grad}


def _resize_224(cam: np.ndarray) -> np.ndarray:
    size = config.XAI_MAP_SIZE
    return cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def explain_committee(committee: list[CommitteeMember], x: torch.Tensor, target_class: int) -> XaiResult:
    size = config.XAI_MAP_SIZE
    fused = {k: np.zeros((size, size), dtype=np.float32) for k in METHODS}
    member_pp: dict[str, np.ndarray] = {}
    for member in committee:
        maps = compute_maps(member.model, x, target_class)
        for k in METHODS:
            fused[k] += member.weight * _resize_224(maps[k])
        member_pp[member.name] = _resize_224(maps["gradcam_pp"])
    return XaiResult({k: normalize_map(v) for k, v in fused.items()}, member_pp)


def project_to_full(cam_224: np.ndarray, crop_box: tuple[int, int, int, int], full_hw: tuple[int, int]) -> np.ndarray:
    """Places a ROI heat map back onto a zero map of the full photo."""
    x1, y1, x2, y2 = crop_box
    full = np.zeros(full_hw, dtype=np.float32)
    full[y1:y2, x1:x2] = cv2.resize(cam_224, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
    return full
