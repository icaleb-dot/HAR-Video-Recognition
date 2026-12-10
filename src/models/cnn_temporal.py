"""Baselines 2D + modelado temporal: ``cnn_pool`` y ``cnn_rnn``.

Un backbone espacial 2D de ``torchvision`` procesa cada frame por separado:

    (B, C, T, H, W) -> (B*T, C, H, W) -> backbone -> (B*T, D) -> (B, T, D)

y luego se agrega la dimensión temporal con pooling (``mean``/``max``) o con una
RNN (``GRU``/``LSTM``). Todo termina en ``Dropout -> Linear(num_classes)``.
Como el backbone usa pooling global adaptativo, no hay dependencia de ``H``/``W``
y la dimensión temporal ``T`` puede variar entre llamadas.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from src.models.base import (
    BaseVideoClassifier,
    check_dropout,
    check_flag,
    check_positive_int,
)

#: Backbones 2D soportados -> (familia, dimensión de la característica por frame).
BACKBONES: dict[str, tuple[str, int]] = {
    "resnet18": ("resnet", 512),
    "resnet34": ("resnet", 512),
    "resnet50": ("resnet", 2048),
    "mobilenet_v3_small": ("mobilenet", 576),
    "efficientnet_b0": ("efficientnet", 1280),
}

POOLING_MODES = ("mean", "max")
RNN_TYPES = ("gru", "lstm")


def build_backbone_2d(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Crea un backbone 2D que devuelve un vector ``(N, D)`` por imagen."""
    if name not in BACKBONES:
        raise ValueError(f"backbone '{name}' no soportado. Opciones: {sorted(BACKBONES)}")
    family, feature_dim = BACKBONES[name]
    weights = "DEFAULT" if pretrained else None
    try:
        net = models.get_model(name, weights=weights)
    except (OSError, RuntimeError) as exc:  # fallo de descarga de pesos
        if not pretrained:
            raise
        raise RuntimeError(
            f"No se pudieron obtener los pesos preentrenados de '{name}' ({exc}). "
            "Verifica la conexión a internet o usa pretrained: false."
        ) from exc
    if family == "resnet":
        net.fc = nn.Identity()
    else:  # mobilenet_v3 / efficientnet: se conserva avgpool + flatten
        net.classifier = nn.Identity()
    return net, feature_dim


class CNNTemporalClassifier(BaseVideoClassifier):
    """Backbone 2D por frame + agregación temporal (mean/max/GRU/LSTM) + clasificador."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = False,
        temporal: str = "mean",
        dropout: float = 0.3,
        hidden_size: int = 256,
        num_layers: int = 1,
        bidirectional: bool = False,
        rnn_dropout: float = 0.0,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__(num_classes)
        temporal = str(temporal).lower()
        if temporal not in POOLING_MODES + RNN_TYPES:
            raise ValueError(
                f"temporal '{temporal}' no soportado. Opciones: {list(POOLING_MODES + RNN_TYPES)}"
            )
        self.temporal = temporal
        self.pretrained = check_flag(pretrained, "pretrained")
        self.dropout_p = check_dropout(dropout)
        self.backbone, feature_dim = build_backbone_2d(backbone, self.pretrained)
        self.backbone_name = backbone
        self.feature_dim = feature_dim

        if temporal in RNN_TYPES:
            hidden_size = check_positive_int(hidden_size, "hidden_size")
            num_layers = check_positive_int(num_layers, "num_layers")
            bidirectional = check_flag(bidirectional, "bidirectional")
            rnn_dropout = check_dropout(rnn_dropout, "rnn_dropout")
            if num_layers == 1 and rnn_dropout > 0:
                raise ValueError("rnn_dropout > 0 requiere num_layers >= 2")
            rnn_cls = nn.GRU if temporal == "gru" else nn.LSTM
            self.rnn = rnn_cls(
                input_size=feature_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=bidirectional,
            )
            out_dim = hidden_size * (2 if bidirectional else 1)
        else:
            self.rnn = None
            out_dim = feature_dim
        self.classifier = nn.Sequential(nn.Dropout(self.dropout_p), nn.Linear(out_dim, num_classes))

        if check_flag(freeze_backbone, "freeze_backbone"):
            self.freeze_backbone()

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = self._validate_input(clips)
        # (B, C, T, H, W) -> (B, T, C, H, W) -> (B*T, C, H, W)
        frame_batch = clips.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        features = self.backbone(frame_batch)  # (B*T, D)
        features = features.reshape(batch, frames, -1)  # (B, T, D)

        if self.temporal == "mean":
            pooled = features.mean(dim=1)
        elif self.temporal == "max":
            pooled = features.amax(dim=1)
        else:
            _, hidden = self.rnn(features)
            if self.temporal == "lstm":
                hidden = hidden[0]  # (h_n, c_n) -> h_n
            # h_n: (num_layers * num_directions, B, hidden). Se usa la última capa.
            pooled = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.rnn.bidirectional else hidden[-1]
        return self.classifier(pooled)  # (B, num_classes), logits crudos

    def extra_repr(self) -> str:
        return f"backbone={self.backbone_name}, temporal={self.temporal}, num_classes={self.num_classes}"


class CNNPoolClassifier(CNNTemporalClassifier):
    """``cnn_pool``: backbone 2D + pooling temporal (``mean`` o ``max``)."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = False,
        pooling: str = "mean",
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ) -> None:
        pooling = str(pooling).lower()
        if pooling not in POOLING_MODES:
            raise ValueError(f"pooling '{pooling}' no soportado. Opciones: {list(POOLING_MODES)}")
        super().__init__(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained,
            temporal=pooling,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
        )


class CNNRNNClassifier(CNNTemporalClassifier):
    """``cnn_rnn``: backbone 2D + ``nn.GRU``/``nn.LSTM`` sobre la secuencia de frames."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = False,
        rnn_type: str = "gru",
        hidden_size: int = 256,
        num_layers: int = 1,
        bidirectional: bool = False,
        rnn_dropout: float = 0.0,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ) -> None:
        rnn_type = str(rnn_type).lower()
        if rnn_type not in RNN_TYPES:
            raise ValueError(f"rnn_type '{rnn_type}' no soportado. Opciones: {list(RNN_TYPES)}")
        super().__init__(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained,
            temporal=rnn_type,
            dropout=dropout,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            rnn_dropout=rnn_dropout,
            freeze_backbone=freeze_backbone,
        )
