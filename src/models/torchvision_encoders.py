from torch import nn
from torchvision import models as tvm

from src.models.base import Encoder
from src.models.registry import register


class _ResNetEncoder(Encoder):
    def __init__(self, net: nn.Module, feature_dim: int):
        super().__init__()
        net.fc = nn.Identity()  # drop the ImageNet classifier, keep global pooling
        self.net = net
        self.feature_dim = feature_dim

    def forward(self, x):
        x = self.net.avgpool(self.forward_spatial(x)[-1])
        return x.flatten(1)

    def forward_spatial(self, x):
        """Return ResNet feature maps from its stem through layer4 (before pooling)."""
        net = self.net
        stem = net.relu(net.bn1(net.conv1(x)))
        x = net.maxpool(stem)
        layer1 = net.layer1(x)
        layer2 = net.layer2(layer1)
        layer3 = net.layer3(layer2)
        layer4 = net.layer4(layer3)
        return stem, layer1, layer2, layer3, layer4

    def gradcam_layer(self):
        return self.net.layer4


class _EfficientNetEncoder(Encoder):
    def __init__(self, net: nn.Module, feature_dim: int):
        super().__init__()
        net.classifier = nn.Identity()
        self.net = net
        self.feature_dim = feature_dim

    def forward(self, x):
        return self.net(x)

    def gradcam_layer(self):
        return self.net.features[-1]


@register("resnet18")
def _resnet18(pretrained: bool) -> Encoder:
    w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    return _ResNetEncoder(tvm.resnet18(weights=w), 512)


@register("resnet50")
def _resnet50(pretrained: bool) -> Encoder:
    w = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    return _ResNetEncoder(tvm.resnet50(weights=w), 2048)


@register("efficientnet_b0")
def _efficientnet_b0(pretrained: bool) -> Encoder:
    w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    return _EfficientNetEncoder(tvm.efficientnet_b0(weights=w), 1280)
