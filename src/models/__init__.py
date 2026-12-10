"""Arquitecturas de modelos para HAR-Video-Recognition.

Punto de entrada recomendado: :func:`build_model`.
"""

from src.models.base import BaseVideoClassifier, count_parameters
from src.models.cnn_temporal import CNNPoolClassifier, CNNRNNClassifier, CNNTemporalClassifier
from src.models.factory import MODEL_REGISTRY, available_models, build_model
from src.models.r3d import R3D18Classifier

__all__ = [
    "BaseVideoClassifier",
    "CNNPoolClassifier",
    "CNNRNNClassifier",
    "CNNTemporalClassifier",
    "MODEL_REGISTRY",
    "R3D18Classifier",
    "available_models",
    "build_model",
    "count_parameters",
]
