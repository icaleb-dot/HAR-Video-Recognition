"""Modelo 3D: ``r3d_18`` de ``torchvision.models.video`` adaptado a ``num_classes``."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torchvision.models.video import R3D_18_Weights, r3d_18

from src.models.base import BaseVideoClassifier, check_dropout, check_flag

#: Bloques de ``r3d_18`` que se pueden descongelar individualmente.
R3D_STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


class R3D18Classifier(BaseVideoClassifier):
    """ResNet 3D de 18 capas (Kinetics-400 si ``pretrained=True``) con cabeza nueva.

    La capa ``fc`` original (400 clases) se reemplaza por ``Dropout -> Linear(512, num_classes)``.
    ``avgpool`` es adaptativo, así que acepta otros valores de ``T``/``H``/``W``
    (los pesos de Kinetics se entrenaron con clips de 16 frames a 112x112).
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
        unfreeze_layers: Sequence[str] | None = None,
    ) -> None:
        super().__init__(num_classes)
        self.pretrained = check_flag(pretrained, "pretrained")
        self.dropout_p = check_dropout(dropout)
        unfreeze_layers = list(unfreeze_layers or [])
        invalid = [name for name in unfreeze_layers if name not in R3D_STAGES]
        if invalid:
            raise ValueError(f"unfreeze_layers inválidas {invalid}. Opciones: {list(R3D_STAGES)}")

        weights = R3D_18_Weights.DEFAULT if self.pretrained else None
        try:
            net = r3d_18(weights=weights)
        except (OSError, RuntimeError) as exc:  # fallo de descarga de pesos
            if not self.pretrained:
                raise
            raise RuntimeError(
                f"No se pudieron obtener los pesos preentrenados de r3d_18 ({exc}). "
                "Verifica la conexión a internet o usa pretrained: false."
            ) from exc

        in_features = net.fc.in_features  # 512
        net.fc = nn.Identity()
        self.backbone = net  # stem, layer1..layer4, avgpool (+ flatten dentro de forward)
        self.classifier = nn.Sequential(nn.Dropout(self.dropout_p), nn.Linear(in_features, num_classes))

        if check_flag(freeze_backbone, "freeze_backbone"):
            self.freeze_backbone()
        if unfreeze_layers:
            self.unfreeze_layers(unfreeze_layers)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        self._validate_input(clips)
        features = self.backbone(clips)  # (B, 512): stem -> layer1..4 -> avgpool -> flatten
        return self.classifier(features)  # (B, num_classes), logits crudos

    def unfreeze_layers(self, names: Sequence[str]) -> None:
        """Descongela bloques concretos (p. ej. ``["layer4"]``) para fine-tuning parcial."""
        invalid = [name for name in names if name not in R3D_STAGES]
        if invalid:
            raise ValueError(f"unfreeze_layers inválidas {invalid}. Opciones: {list(R3D_STAGES)}")
        for name in names:
            for param in getattr(self.backbone, name).parameters():
                param.requires_grad = True

    def extra_repr(self) -> str:
        return f"pretrained={self.pretrained}, num_classes={self.num_classes}"
