from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data import load_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera gráficas de evaluación y análisis de errores en results/figures/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Ruta al archivo de configuración YAML.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Split evaluado.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="r3d_18",
        help="Etiqueta usada al guardar las métricas (ej. r3d_18).",
    )
    parser.add_argument(
        "--top-k-errors",
        type=int,
        default=10,
        help="Cantidad máxima de pares de confusión más frecuentes a graficar.",
    )
    return parser.parse_args()


def _plot_confusion_matrices(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title_prefix: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # 1. Conteos absolutos
    im0 = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title(f"{title_prefix} — Conteos")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. Normalizada por fila (recall por clase)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    im1 = axes[1].imshow(cm_norm, cmap="Oranges", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"{title_prefix} — Normalizada por clase real")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Clase predicha")
        ax.set_ylabel("Clase real")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > cm.max() * 0.5 else "black",
            )
            axes[1].text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm_norm[i, j] > 0.5 else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_per_class_metrics(
    per_class_csv: Path,
    out_path: Path,
    title: str,
) -> None:
    if not per_class_csv.is_file():
        raise FileNotFoundError(f"No se encontró {per_class_csv}")

    class_names: list[str] = []
    precision: list[float] = []
    recall: list[float] = []
    f1: list[float] = []

    with per_class_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_names.append(row["class_name"])
            precision.append(float(row["precision"]))
            recall.append(float(row["recall"]))
            f1.append(float(row["f1"]))

    y = np.arange(len(class_names))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10, max(5, len(class_names) * 0.55)))
    ax.barh(y - height, precision, height=height, label="Precision")
    ax.barh(y, recall, height=height, label="Recall")
    ax.barh(y + height, f1, height=height, label="F1-score")

    ax.set_yticks(y)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Puntaje")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_error_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    top_k: int,
    title_prefix: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # 1. Top confusiones fuera de la diagonal
    pairs: list[tuple[int, str]] = []
    num_classes = len(class_names)
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), f"{class_names[i]} -> {class_names[j]}"))
    pairs.sort(key=lambda item: item[0], reverse=True)
    pairs = pairs[:top_k]

    if pairs:
        counts = [p[0] for p in pairs][::-1]
        labels = [p[1] for p in pairs][::-1]
        axes[0].barh(np.arange(len(labels)), counts, color="#c0392b")
        axes[0].set_yticks(np.arange(len(labels)))
        axes[0].set_yticklabels(labels, fontsize=9)
        axes[0].set_xlabel("Cantidad de videos confundidos")
        axes[0].set_title(f"{title_prefix} — Top confusiones")
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    else:
        axes[0].text(0.5, 0.5, "Sin errores registrados", ha="center", va="center", fontsize=11)
        axes[0].set_title(f"{title_prefix} — Top confusiones")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    # 2. Confianza máxima (probabilidad predicha) en aciertos vs errores
    max_probs = probs.max(axis=1)
    correct_mask = y_pred == y_true
    error_mask = ~correct_mask

    if np.any(correct_mask):
        axes[1].hist(
            max_probs[correct_mask],
            bins=15,
            range=(0.0, 1.0),
            alpha=0.65,
            label=f"Aciertos (n={int(correct_mask.sum())})",
            color="#27ae60",
        )
    if np.any(error_mask):
        axes[1].hist(
            max_probs[error_mask],
            bins=15,
            range=(0.0, 1.0),
            alpha=0.65,
            label=f"Errores (n={int(error_mask.sum())})",
            color="#e67e22",
        )

    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Probabilidad máxima predicha")
    axes[1].set_ylabel("Cantidad de muestras")
    axes[1].set_title(f"{title_prefix} — Confianza en aciertos vs. errores")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)

    metrics_dir = Path(cfg.get("evaluation", {}).get("metrics_dir", "results/metrics"))
    figures_dir = Path(cfg.get("evaluation", {}).get("figures_dir", "results/figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.tag}_{args.split}"
    npz_path = metrics_dir / f"predictions_{prefix}.npz"
    per_class_csv = metrics_dir / f"per_class_{prefix}.csv"

    if not npz_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {npz_path}. Ejecuta primero: python -m src.evaluation.evaluate --split {args.split}"
        )

    data = np.load(npz_path, allow_pickle=True)
    y_true = data["y_true"]
    y_pred = data["y_pred"]
    probs = data["probs"]
    cm = data["confusion_matrix"]
    class_names = [str(c) for c in data["classes"]] if "classes" in data else list(cfg["classes"])

    title_prefix = f"{args.tag} ({args.split})"

    _plot_confusion_matrices(
        cm=cm,
        class_names=class_names,
        out_path=figures_dir / f"confusion_matrix_{prefix}.png",
        title_prefix=title_prefix,
    )
    _plot_per_class_metrics(
        per_class_csv=per_class_csv,
        out_path=figures_dir / f"per_class_metrics_{prefix}.png",
        title=f"{title_prefix} — Precision, Recall y F1 por clase",
    )
    _plot_error_analysis(
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        cm=cm,
        class_names=class_names,
        out_path=figures_dir / f"error_analysis_{prefix}.png",
        top_k=args.top_k_errors,
        title_prefix=title_prefix,
    )

    print(f"Gráficas guardadas en: {figures_dir}")
    print(f"  - confusion_matrix_{prefix}.png")
    print(f"  - per_class_metrics_{prefix}.png")
    print(f"  - error_analysis_{prefix}.png")


if __name__ == "__main__":
    main()