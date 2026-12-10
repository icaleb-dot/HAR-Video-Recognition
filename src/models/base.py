"""Clase base y utilidades comunes de los clasificadores de video.

Todos los modelos de ``src/models`` comparten el mismo contrato:

* Entrada: ``clips`` con forma ``(B, C, T, H, W)``, ``torch.float32`` (``C=3``).
* Salida: ``logits`` crudos con forma ``(B, num_classes)`` (sin softmax).

Los modelos nunca leen archivos de video ni rutas de disco: solo reciben tensores.
"""
from __future__ import annotations

from typing import Iterator

import torch
from torch import nn


class BaseVideoClassifier(nn.Module):
    """Interfaz común: validación de entrada y control de congelamiento.

    Las subclases deben registrar el extractor de características (normalmente
    preentrenado) como ``self.backbone``. Todo lo demás (RNN, capa lineal final) se
    considera la "cabeza" y se entrena desde cero.
    """

    in_channels: int = 3

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError(f"num_classes debe ser un entero >= 2, se recibió {num_classes!r}")
        self.num_classes = num_classes

    # ------------------------------------------------------------------ entrada
    def _validate_input(self, clips: torch.Tensor) -> tuple[int, int, int, int, int]:
        if not isinstance(clips, torch.Tensor):
            raise TypeError(f"Se esperaba un torch.Tensor, se recibió {type(clips).__name__}")
        if clips.ndim != 5:
            raise ValueError(
                f"Se esperaba un tensor (B, C, T, H, W) de 5 dimensiones, se recibió {tuple(clips.shape)}"
            )
        if not clips.is_floating_point():
            raise ValueError(
                f"Se esperaba un tensor flotante (float32 normalizado), se recibió dtype={clips.dtype}"
            )
        batch, channels, frames, height, width = clips.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Se esperaban {self.in_channels} canales (RGB) en la dimensión 1, se recibieron {channels}. "
                f"Forma recibida: {tuple(clips.shape)}; el formato debe ser (B, C, T, H, W)."
            )
        if min(batch, frames, height, width) < 1:
            raise ValueError(f"Dimensiones vacías en la entrada: {tuple(clips.shape)}")
        return batch, channels, frames, height, width

    # ----------------------------------------------------------- parámetros
    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Parámetros del extractor de características (útil para learning rates distintos)."""
        return self.backbone.parameters()

    def head_parameters(self) -> Iterator[nn.Parameter]:
        """Parámetros de la cabeza: todo lo que no pertenece a ``backbone`` (RNN + capa lineal)."""
        return (p for name, p in self.named_parameters() if not name.startswith("backbone."))

    def freeze_backbone(self) -> None:
        """Congela el backbone (``requires_grad=False``); la cabeza sigue entrenable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._sync_frozen_batchnorm()

    def unfreeze_backbone(self) -> None:
        """Descongela todo el backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------ BatchNorm congelado
    def _sync_frozen_batchnorm(self) -> None:
        """Mantiene en ``eval()`` las BatchNorm cuyos parámetros están congelados.

        Si una capa BatchNorm está congelada pero sigue en modo ``train()``, sus
        estadísticas de ejecución (``running_mean/var``) se seguirían actualizando
        y el backbone "congelado" cambiaría. Se corrige en ``train()``.
        """
        if not self.training:
            return
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                params = list(module.parameters())
                if params and not any(p.requires_grad for p in params):
                    module.eval()

    def train(self, mode: bool = True):  # noqa: D102 - hereda la docstring de nn.Module
        super().train(mode)
        if mode:
            self._sync_frozen_batchnorm()
        return self


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Devuelve ``{"total": ..., "trainable": ..., "frozen": ...}``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def check_dropout(value: float, name: str = "dropout") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value < 1.0:
        raise ValueError(f"{name} debe estar en [0, 1), se recibió {value!r}")
    return float(value)


def check_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} debe ser booleano (true/false), se recibió {value!r}")
    return value


def check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} debe ser un entero >= 1, se recibió {value!r}")
    return value
