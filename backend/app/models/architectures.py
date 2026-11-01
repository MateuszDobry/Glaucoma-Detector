"""Model architectures. Must match the ones used during training (see new_e2e.ipynb)."""
import segmentation_models_pytorch as smp
import timm
import torch.nn as nn

IN_CHANNELS = 6  # [R, G, B, vessels, disc, cup]


class Glaucoma2ClassModel(nn.Module):
    """EfficientNet-B0 on a 6-channel input [R, G, B, vessels, disc, cup].

    Used for stage 1 (Normal / Glaucoma) and as one member of the stage-2 committee.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, in_chans=IN_CHANNELS, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.num_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def build_committee_model(arch: str) -> nn.Module:
    """A stage-2 committee member: Glaucoma2ClassModel or a plain timm model (6 channels, 2 classes)."""
    if arch == "efficientnet_b0_6ch":
        return Glaucoma2ClassModel(num_classes=2)
    return timm.create_model(arch, pretrained=False, in_chans=IN_CHANNELS, num_classes=2)


def disable_inplace(model: nn.Module) -> nn.Module:
    """In-place activations break the gradients needed by the XAI methods (as in the notebook)."""
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    return model


def build_vessel_model() -> nn.Module:
    """U-Net (ResNet34) - binary vessel segmentation."""
    return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)


def build_disc_cup_model() -> nn.Module:
    """UNet++ (EfficientNet-B4) - 2 channels: [optic disc, optic cup]."""
    return smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=2)
