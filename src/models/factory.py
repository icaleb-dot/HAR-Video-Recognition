"""Fábrica central de modelos: ``build_model``.

Uso típico (desde ``src/training/`` o ``src/evaluation/``)::

    from src.models import build_model
    model = build_model("config/config.yaml")          # ruta al YAML
    model = build_model(cfg)                            # dict ya cargado
    model = build_model(cfg, name="cnn_rnn", rnn_type="lstm")   # con overrides

``num_classes`` se calcula siempre como ``len(cfg["classes"])``; nunca se redefine
``class_to_idx`` aquí: el mapeo oficial lo entrega ``create_dataloaders``.

Esquema opcional de ``config.yaml`` (si falta la sección ``model`` se usan los
valores por defecto de cada clase, con ``name="r3d_18"``)::

    model:
      name: r3d_18            # cnn_pool | cnn_rnn | r3d_18
      pretrained: true        # claves comunes a todos los modelos
      dropout: 0.3
      freeze_backbone: false
      cnn_pool: {backbone: resnet18, pooling: mean}
      cnn_rnn:  {backbone: resnet18, rnn_type: gru, hidden_size: 256, ...}
      r3d_18:   {unfreeze_layers: [layer4]}

Solo se usan las claves comunes y la subsección del modelo elegido, de modo que
cambiar ``name`` (o pasar ``name=...`` como override) no obliga a editar el resto.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from torch import nn

from src.models.cnn_temporal import CNNPoolClassifier, CNNRNNClassifier
from src.models.r3d import R3D18Classifier

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "cnn_pool": CNNPoolClassifier,
    "cnn_rnn": CNNRNNClassifier,
    "r3d_18": R3D18Classifier,
}
DEFAULT_MODEL = "r3d_18"
#: Claves de ``model:`` válidas para cualquier arquitectura.
COMMON_KEYS = ("pretrained", "dropout", "freeze_backbone")


def available_models() -> list[str]:
    """Nombres válidos para ``model.name``."""
    return sorted(MODEL_REGISTRY)


def _as_mapping(cfg: Mapping[str, Any] | str | Path | None) -> Mapping[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, (str, Path)):
        path = Path(cfg)
        if not path.is_file():
            raise FileNotFoundError(f"No existe el archivo de configuración: {path}")
        with path.open(encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)
    if not isinstance(cfg, Mapping):
        raise ValueError(
            "cfg debe ser un dict, una ruta a un YAML o None; "
            f"se recibió {type(cfg).__name__}"
        )
    return cfg


def resolve_num_classes(cfg: Mapping[str, Any], num_classes: int | None = None) -> int:
    """``len(cfg["classes"])``; si también se pasa ``num_classes`` deben coincidir."""
    classes = cfg.get("classes")
    expected = None
    if classes is not None:
        if isinstance(classes, (str, bytes)) or not isinstance(classes, (list, tuple)) or not classes:
            raise ValueError("cfg['classes'] debe ser una lista no vacía de nombres de clase")
        if len(set(classes)) != len(classes):
            raise ValueError("cfg['classes'] contiene nombres de clase duplicados")
        expected = len(classes)
    if num_classes is not None:
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError(f"num_classes debe ser un entero >= 2, se recibió {num_classes!r}")
        if expected is not None and num_classes != expected:
            raise ValueError(
                f"num_classes={num_classes} no coincide con len(cfg['classes'])={expected}"
            )
        return num_classes
    if expected is None:
        raise KeyError(
            "Falta cfg['classes'] (lista de clases) o el argumento num_classes para fijar la capa de salida"
        )
    return expected


def _check_params(name: str, params: Mapping[str, Any], origin: str) -> None:
    signature = inspect.signature(MODEL_REGISTRY[name].__init__)
    allowed = set(signature.parameters) - {"self", "num_classes"}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(
            f"Parámetros desconocidos para el modelo '{name}' ({origin}): {unknown}. "
            f"Parámetros válidos: {sorted(allowed)}"
        )


def build_model(
    cfg: Mapping[str, Any] | str | Path | None = None,
    *,
    name: str | None = None,
    num_classes: int | None = None,
    **overrides: Any,
) -> nn.Module:
    """Construye un clasificador de video a partir de la configuración.

    Args:
        cfg: configuración completa (dict de ``config/config.yaml``), ruta a un YAML,
            o ``None`` si todo se pasa explícitamente (entonces ``num_classes`` es obligatorio).
        name: arquitectura (``cnn_pool``, ``cnn_rnn`` o ``r3d_18``). Tiene prioridad sobre ``cfg["model"]["name"]``.
        num_classes: normalmente se omite (se usa ``len(cfg["classes"])``). Si se
            pasa junto a ``cfg["classes"]`` deben coincidir.
        **overrides: hiperparámetros del modelo (``pretrained``, ``dropout``, ``hidden_size``...)
            que tienen prioridad sobre el YAML.

    Returns:
        ``nn.Module`` en modo ``train()`` con ``forward((B, 3, T, H, W)) -> (B, num_classes)`` (logits).

    Raises:
        ValueError: configuración inválida (modelo/clave desconocidos, valores fuera de rango...).
        KeyError: faltan ``classes`` y ``num_classes``.
        FileNotFoundError: ``cfg`` es una ruta inexistente.
    """
    cfg = _as_mapping(cfg)
    n_classes = resolve_num_classes(cfg, num_classes)

    section = cfg.get("model") or {}
    if not isinstance(section, Mapping):
        raise ValueError(f"cfg['model'] debe ser un mapeo, se recibió {type(section).__name__}")
    unknown_keys = sorted(set(section) - {"name", *COMMON_KEYS, *MODEL_REGISTRY})
    if unknown_keys:
        raise ValueError(
            f"Claves desconocidas en cfg['model']: {unknown_keys}. Válidas: "
            f"{sorted({'name', *COMMON_KEYS, *MODEL_REGISTRY})}"
        )
    for registered in MODEL_REGISTRY:  # detecta typos también en subsecciones no seleccionadas
        sub = section.get(registered)
        if sub is not None:
            if not isinstance(sub, Mapping):
                raise ValueError(f"cfg['model']['{registered}'] debe ser un mapeo")
            _check_params(registered, sub, f"cfg['model']['{registered}']")

    model_name = name if name is not None else section.get("name", DEFAULT_MODEL)
    if not isinstance(model_name, str) or model_name.lower() not in MODEL_REGISTRY:
        raise ValueError(f"Modelo '{model_name}' desconocido. Disponibles: {available_models()}")
    model_name = model_name.lower()

    params: dict[str, Any] = {key: section[key] for key in COMMON_KEYS if key in section}
    params.update(section.get(model_name) or {})
    params.update(overrides)
    _check_params(model_name, params, "overrides / configuración")
    return MODEL_REGISTRY[model_name](num_classes=n_classes, **params)
