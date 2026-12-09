import timm
import torch.nn as nn

from smile_detection.models.custom_cnn import CustomCNN


def build_model(cfg: dict) -> nn.Module:
    """cfg['name']: 'custom_cnn' or any timm model, e.g. mobilenetv3_large_100, efficientnet_b0, resnet18."""
    name = cfg["name"]
    if name == "custom_cnn":
        return CustomCNN(dropout=cfg.get("dropout", 0.4))
    return timm.create_model(
        name, pretrained=cfg.get("pretrained", True), num_classes=1, drop_rate=cfg.get("dropout", 0.2)
    )