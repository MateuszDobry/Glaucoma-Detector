"""Model architectures. Must match the ones used during training (see e2e.ipynb)."""
import segmentation_models_pytorch as smp
import timm
import torch.nn as nn


class Glaucoma2ClassModel(nn.Module):
    """EfficientNet-B0 on a 6-channel input [R, G, B, vessels, disc, cup].

    Used for both stage 1 (Normal / Glaucoma) and stage 2 (Early / Advanced).
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.35):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, in_chans=6, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.num_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def build_vessel_model() -> nn.Module:
    """U-Net (ResNet34) - binary vessel segmentation."""
    return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)


def build_disc_cup_model() -> nn.Module:
    """UNet++ (EfficientNet-B4) - 2 channels: [optic disc, optic cup]."""
    return smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=2)
