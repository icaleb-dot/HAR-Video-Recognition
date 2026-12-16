"""Entrenamiento, fine-tuning, scheduler y early stopping para modelos HAR."""

from src.training.train import EarlyStopping, train_model

__all__ = ["EarlyStopping", "train_model"]
