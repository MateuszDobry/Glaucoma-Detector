"""Step 7: Grad-CAM on the model that made the final decision."""
import numpy as np
import torch
import torch.nn as nn


def compute_gradcam(model: nn.Module, target_layer: nn.Module, x: torch.Tensor, target_class: int) -> np.ndarray:
    """Returns a Grad-CAM map normalized to [0, 1] at the target layer's resolution.

    Same math as the notebook's GradCAM class, but the hooks are removed afterwards
    (the notebook added a new pair of hooks on every call).
    """
    store: dict[str, torch.Tensor] = {}
    fwd = target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("activations", o))
    bwd = target_layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("gradients", go[0]))
    try:
        model.eval()
        model.zero_grad()
        logits = model(x)
        logits[0, target_class].backward()
        weights = torch.mean(store["gradients"], dim=(2, 3), keepdim=True)
        cam = torch.relu(torch.sum(weights * store["activations"], dim=1, keepdim=True))
        cam = cam.squeeze().detach().cpu().numpy()
    finally:
        fwd.remove()
        bwd.remove()
        model.zero_grad(set_to_none=True)

    if np.max(cam) > np.min(cam):
        return (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
    return np.zeros_like(cam)
