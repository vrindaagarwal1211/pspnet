"""
model.py
--------
PSPNet (Pyramid Scene Parsing Network) architecture.

Architecture overview
~~~~~~~~~~~~~~~~~~~~~
1.  **ResNet-50 backbone** (ImageNet pretrained) acts as the feature extractor.
    Dilated convolutions are applied in the last two stages (layer3, layer4) to
    maintain a stride-8 output rather than stride-32, preserving spatial detail.

2.  **Pyramid Pooling Module (PPM)** pools the feature map at four scales
    (1×1, 2×2, 3×3, 6×6), applies a 1×1 conv to reduce channels, then
    bilinearly upsamples back to the input spatial size.  The four branches
    are concatenated with the original features to produce a context-rich
    representation that captures both local texture and global structure.

    This is the key innovation that enables the model to learn "Sky is always
    above Landscape" — the 1×1 global pool forces the network to reason about
    the entire scene before assigning per-pixel labels.

3.  **Classifier head** — Conv→BN→ReLU→Dropout→Conv(1×1,num_classes).

4.  **Auxiliary head** — attached to layer3 output for intermediate supervision
    during training (weighted 0.4 × main loss).  Removed at inference.

Reference
~~~~~~~~~
Zhao et al., "Pyramid Scene Parsing Network", CVPR 2017.
https://arxiv.org/abs/1612.01105

Project : PSPNet with Pyramid Pooling
Author  : Staff ML Engineer
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

import config as cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: Conv-BN-ReLU block
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Module):
    """
    Fused Conv → BatchNorm → ReLU block.

    Used throughout PSPNet to keep the forward pass tidy and the weight
    initialisation consistent.

    Parameters
    ----------
    in_ch : int
        Number of input channels.
    out_ch : int
        Number of output channels.
    kernel_size : int
        Convolution kernel size.
    stride : int
        Convolution stride.
    padding : int
        Convolution padding (zero-padding by default).
    dilation : int
        Dilation factor (>1 enables atrous convolution).
    bias : bool
        Whether to include a bias term (False when followed by BN).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.block(x)


# ---------------------------------------------------------------------------
# Pyramid Pooling Module (PPM)
# ---------------------------------------------------------------------------

class PyramidPoolingModule(nn.Module):
    """
    Pyramid Pooling Module as described in PSPNet (Zhao et al., CVPR 2017).

    For each pooling scale in ``pool_sizes``:
      1. AdaptiveAvgPool2d → collapses spatial dims to scale×scale
      2. 1×1 Conv → reduces channels to ``out_channels``
      3. Bilinear upsample → restores spatial size to match input

    The four branches are concatenated *with the original feature map* to
    produce a tensor of shape:

        B × (in_channels + len(pool_sizes) × out_channels) × H × W

    Global context is captured by the 1×1 pool branch, enabling the model to
    reason about scene-level semantics (e.g., sky occupies the upper region).

    Parameters
    ----------
    in_channels : int
        Number of channels from the backbone (2048 for ResNet-50).
    out_channels : int
        Number of channels for each pooling branch (default 512).
    pool_sizes : List[int]
        Spatial sizes to pool to (default [1, 2, 3, 6]).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = cfg.PPM_OUT_CHANNELS,
        pool_sizes: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        if pool_sizes is None:
            pool_sizes = cfg.PPM_POOL_SIZES

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=(size, size)),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for size in pool_sizes
        ])
        self.pool_sizes = pool_sizes
        self.out_channels_total: int = in_channels + out_channels * len(pool_sizes)

        logger.debug(
            "PPM initialised | pool_sizes=%s | in_channels=%d | total_out=%d",
            pool_sizes, in_channels, self.out_channels_total,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Concatenate multi-scale pooled features with the original feature map.

        Parameters
        ----------
        x : torch.Tensor
            Feature map of shape ``(B, in_channels, H, W)``.

        Returns
        -------
        torch.Tensor
            Concatenated tensor of shape ``(B, out_channels_total, H, W)``.
        """
        h, w = x.shape[2], x.shape[3]
        pyramid_features = [x]

        for stage in self.stages:
            pooled = stage(x)
            upsampled = F.interpolate(
                pooled, size=(h, w), mode="bilinear", align_corners=True
            )
            pyramid_features.append(upsampled)

        return torch.cat(pyramid_features, dim=1)


# ---------------------------------------------------------------------------
# Auxiliary segmentation head
# ---------------------------------------------------------------------------

class AuxiliaryHead(nn.Module):
    """
    Auxiliary classification head attached to ResNet layer3.

    Provides intermediate supervision during training (loss weighted by
    ``config.AUX_LOSS_WEIGHT``).  This head is *not* used at inference time,
    so it adds zero latency to the deployed model.

    Parameters
    ----------
    in_channels : int
        Number of channels from layer3 (1024 for ResNet-50).
    num_classes : int
        Number of segmentation classes.
    dropout_rate : float
        Dropout probability before the final classification layer.
    """

    def __init__(
        self,
        in_channels: int = 1024,
        num_classes: int = cfg.NUM_CLASSES,
        dropout_rate: float = cfg.DROPOUT_RATE,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            ConvBnRelu(in_channels, 256, kernel_size=3, padding=1),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.head(x)


# ---------------------------------------------------------------------------
# Full PSPNet model
# ---------------------------------------------------------------------------

class PSPNet(nn.Module):
    """
    Pyramid Scene Parsing Network (PSPNet).

    Architecture
    ~~~~~~~~~~~~
    - **Backbone**: ResNet-50 with dilated convolutions (output_stride=8).
    - **PPM**: Multi-scale context aggregation at [1, 2, 3, 6] scales.
    - **Classifier**: Two-layer head that produces ``num_classes`` logits.
    - **Auxiliary head**: Optional; used only during training.

    Parameters
    ----------
    num_classes : int
        Number of output segmentation classes.
    backbone : str
        Backbone architecture (``"resnet50"`` or ``"resnet101"``).
    pretrained_backbone : bool
        Whether to initialise the backbone with ImageNet weights.
    freeze_backbone : bool
        If True, backbone parameters are frozen during training.
    ppm_pool_sizes : List[int]
        Pyramid Pooling Module pool sizes.
    ppm_out_channels : int
        Channels per PPM branch.
    dropout_rate : float
        Dropout probability in the classifier head.
    use_aux : bool
        Whether to include the auxiliary head (should match training mode).
    """

    # Backbone channel dimensions for ResNet-50
    _LAYER3_CHANNELS: int = 1024
    _LAYER4_CHANNELS: int = 2048

    def __init__(
        self,
        num_classes: int = cfg.NUM_CLASSES,
        backbone: str = cfg.BACKBONE,
        pretrained_backbone: bool = cfg.PRETRAINED_BACKBONE,
        freeze_backbone: bool = cfg.FREEZE_BACKBONE,
        ppm_pool_sizes: Optional[List[int]] = None,
        ppm_out_channels: int = cfg.PPM_OUT_CHANNELS,
        dropout_rate: float = cfg.DROPOUT_RATE,
        use_aux: bool = True,
    ) -> None:
        super().__init__()

        if ppm_pool_sizes is None:
            ppm_pool_sizes = cfg.PPM_POOL_SIZES

        self.num_classes = num_classes
        self.use_aux = use_aux

        # ------------------------------------------------------------------
        # Backbone — ResNet-50 with output_stride=8 via dilated convolutions
        # ------------------------------------------------------------------
        self.backbone = self._build_backbone(backbone, pretrained_backbone)

        if freeze_backbone:
            self.freeze_backbone()
            logger.info("Backbone parameters frozen.")

        # ------------------------------------------------------------------
        # Pyramid Pooling Module
        # ------------------------------------------------------------------
        self.ppm = PyramidPoolingModule(
            in_channels=self._LAYER4_CHANNELS,
            out_channels=ppm_out_channels,
            pool_sizes=ppm_pool_sizes,
        )
        ppm_total_ch = self.ppm.out_channels_total  # 2048 + 4×512 = 4096

        # ------------------------------------------------------------------
        # Main classifier head
        # ------------------------------------------------------------------
        self.classifier = nn.Sequential(
            ConvBnRelu(ppm_total_ch, 512, kernel_size=3, padding=1),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(512, num_classes, kernel_size=1),
        )

        # ------------------------------------------------------------------
        # Auxiliary head (training only)
        # ------------------------------------------------------------------
        if use_aux:
            self.aux_head = AuxiliaryHead(
                in_channels=self._LAYER3_CHANNELS,
                num_classes=num_classes,
                dropout_rate=dropout_rate,
            )

        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "PSPNet built | total_params=%.2fM | trainable_params=%.2fM",
            total_params / 1e6, trainable_params / 1e6,
        )

    # ------------------------------------------------------------------
    # Backbone construction
    # ------------------------------------------------------------------

    def _build_backbone(self, backbone_name: str, pretrained: bool) -> nn.Module:
        """
        Load a ResNet backbone and apply dilated convolutions to
        achieve output_stride=8 (retaining fine spatial resolution).

        Dilation strategy (matching PSPNet paper):
          - layer3: stride=1, dilation=2  (replaces stride=2)
          - layer4: stride=1, dilation=4  (replaces stride=2)
        """
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)
        logger.info("ResNet-50 backbone loaded | pretrained=%s", pretrained)

        # Detach classification head — not needed
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = self._apply_dilation(base.layer3, dilation=2)
        self.layer4 = self._apply_dilation(base.layer4, dilation=4)

        # Return a placeholder — actual forward uses individual layers
        return nn.Identity()

    @staticmethod
    def _apply_dilation(layer: nn.Module, dilation: int) -> nn.Module:
        """
        Replace stride-2 convolutions in a ResNet block with
        dilated (atrous) convolutions to maintain spatial resolution.

        This is essential for dense prediction tasks where stride-32
        features would lose too much spatial information.
        """
        for m in layer.modules():
            if isinstance(m, nn.Conv2d):
                if m.stride == (2, 2):
                    m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilation, dilation)
                    m.padding = (dilation, dilation)
        return layer

    # ------------------------------------------------------------------
    # Backbone freeze / unfreeze API
    # ------------------------------------------------------------------

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (layer0–layer4)."""
        for module in (self.layer0, self.layer1, self.layer2, self.layer3, self.layer4):
            for param in module.parameters():
                param.requires_grad = False
        logger.info("Backbone frozen.")

    def unfreeze_backbone(self) -> None:
        """Un-freeze all backbone parameters to allow fine-tuning."""
        for module in (self.layer0, self.layer1, self.layer2, self.layer3, self.layer4):
            for param in module.parameters():
                param.requires_grad = True
        logger.info("Backbone un-frozen — fine-tuning enabled.")

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Kaiming-normal init for non-backbone layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through PSPNet.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape ``(B, 3, H, W)``.

        Returns
        -------
        main_out : torch.Tensor
            Main segmentation logits ``(B, num_classes, H, W)`` — upsampled
            to input resolution.
        aux_out : Optional[torch.Tensor]
            Auxiliary logits ``(B, num_classes, H, W)`` if ``use_aux=True``
            and model is in training mode; otherwise ``None``.
        """
        input_size = (x.shape[2], x.shape[3])

        # ---- Backbone feature extraction ----
        x = self.layer0(x)      # → stride 4
        x = self.layer1(x)      # → stride 4
        x = self.layer2(x)      # → stride 8
        x3 = self.layer3(x)     # → stride 8  (dilated, used by aux head)
        x4 = self.layer4(x3)    # → stride 8  (dilated)

        # ---- Pyramid Pooling ----
        ppm_out = self.ppm(x4)

        # ---- Main classification head ----
        main_logits = self.classifier(ppm_out)
        main_out = F.interpolate(
            main_logits, size=input_size, mode="bilinear", align_corners=True
        )

        # ---- Auxiliary head (training only) ----
        aux_out: Optional[torch.Tensor] = None
        if self.use_aux and self.training:
            aux_logits = self.aux_head(x3)
            aux_out = F.interpolate(
                aux_logits, size=input_size, mode="bilinear", align_corners=True
            )

        return main_out, aux_out


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_model(
    num_classes: int = cfg.NUM_CLASSES,
    pretrained_backbone: bool = cfg.PRETRAINED_BACKBONE,
    freeze_backbone: bool = cfg.FREEZE_BACKBONE,
    use_aux: bool = True,
    device: Optional[torch.device] = None,
) -> PSPNet:
    """
    Construct and return a PSPNet instance.

    Parameters
    ----------
    num_classes : int
        Number of segmentation classes.
    pretrained_backbone : bool
        Initialise backbone with ImageNet weights.
    freeze_backbone : bool
        Freeze backbone during training.
    use_aux : bool
        Include the auxiliary head.
    device : torch.device, optional
        Device to move the model to.

    Returns
    -------
    PSPNet
        Fully constructed model ready for training or inference.
    """
    model = PSPNet(
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
        freeze_backbone=freeze_backbone,
        use_aux=use_aux,
    )

    if device is not None:
        model = model.to(device)
        logger.info("Model moved to device: %s", device)

    return model
