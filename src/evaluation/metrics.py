from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)


@dataclass
class EvaluationReport:
    split: str
    num_samples: int
    accuracy: float
    top3_accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    per_class: list[dict[str, float | int | str]]
    confusion_matrix: list[list[int]]
    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray


def compute_metrics(
    y_true: np.ndarray | Sequence[int],
    probs: np.ndarray,
    class_names: Sequence[str],
    split: str = "test",
) -> EvaluationReport:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)

    if probs_arr.ndim != 2 or probs_arr.shape[0] != y_true_arr.shape[0]:
        raise ValueError(
            f"Dimensiones incompatibles entre y_true {y_true_arr.shape} y probs {probs_arr.shape}"
        )

    num_classes = len(class_names)
    if probs_arr.shape[1] != num_classes:
        raise ValueError(
            f"probs tiene {probs_arr.shape[1]} columnas, pero class_names tiene {num_classes}"
        )

    y_pred_arr = probs_arr.argmax(axis=1)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    k = min(3, num_classes)
    top3_acc = float(top_k_accuracy_score(y_true_arr, probs_arr, k=k, labels=labels))

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class: list[dict[str, float | int | str]] = []
    for idx, cls_name in enumerate(class_names):
        per_class.append(
            {
                "class_idx": idx,
                "class_name": cls_name,
                "support": int(support_cls[idx]),
                "precision": float(p_cls[idx]),
                "recall": float(r_cls[idx]),
                "f1": float(f1_cls[idx]),
            }
        )

    return EvaluationReport(
        split=split,
        num_samples=int(len(y_true_arr)),
        accuracy=acc,
        top3_accuracy=top3_acc,
        precision_macro=float(p_macro),
        recall_macro=float(r_macro),
        f1_macro=float(f1_macro),
        precision_weighted=float(p_weight),
        recall_weighted=float(r_weight),
        f1_weighted=float(f1_weight),
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        y_true=y_true_arr,
        y_pred=y_pred_arr,
        probs=probs_arr,
    )


def logits_to_probs(logits: torch.Tensor) -> np.ndarray:
    return torch.softmax(logits.detach().float(), dim=1).cpu().numpy()