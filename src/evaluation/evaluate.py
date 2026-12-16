from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data import create_dataloaders, load_config
from src.evaluation.metrics import EvaluationReport, compute_metrics, logits_to_probs
from src.models import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación de modelos HAR en splits del dataset.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Ruta al YAML de configuración.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Split a evaluar.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Ruta a un checkpoint (.pt / .pth).")
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Sobrescribe model.name del config (cnn_pool | cnn_rnn | r3d_18).",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Permite evaluar sin --checkpoint (útil para probar el pipeline antes de tener pesos entrenados).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Etiqueta opcional para los archivos de salida (por defecto usa el nombre del modelo).",
    )
    return parser.parse_args()


def _load_model_for_eval(
    cfg: dict[str, Any],
    checkpoint_path: str | None,
    model_name_override: str | None,
    allow_untrained: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    ckpt_obj: Any = None
    model_cfg_from_ckpt: dict[str, Any] | None = None

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"No se encontró el checkpoint: {ckpt_file}")
        ckpt_obj = torch.load(ckpt_file, map_location="cpu")
        if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("model_cfg"), dict):
            model_cfg_from_ckpt = ckpt_obj["model_cfg"]
    elif not allow_untrained:
        raise ValueError(
            "Debes proporcionar --checkpoint <ruta.pt> o pasar --allow-untrained para probar el pipeline sin pesos."
        )

    eval_cfg = dict(cfg)
    if model_cfg_from_ckpt is not None:
        merged_model = dict(model_cfg_from_ckpt)
        if model_name_override:
            merged_model["name"] = model_name_override
        eval_cfg["model"] = merged_model

    model = build_model(
        eval_cfg,
        name=model_name_override,
        pretrained=False,
    )

    if ckpt_obj is not None:
        state_dict = ckpt_obj["state_dict"] if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj else ckpt_obj
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Incompatibilidad al cargar state_dict. Missing={missing}, Unexpected={unexpected}"
            )

    resolved_name = (
        model_name_override
        or (model_cfg_from_ckpt.get("name") if model_cfg_from_ckpt else None)
        or cfg.get("model", {}).get("name", "r3d_18")
    )
    model.to(device)
    model.eval()
    return model, str(resolved_name)


def _save_outputs(
    report: EvaluationReport,
    class_names: list[str],
    metrics_dir: Path,
    tag: str,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{tag}_{report.split}"

    summary_row = {
        "tag": tag,
        "split": report.split,
        "num_samples": report.num_samples,
        "accuracy": report.accuracy,
        "top3_accuracy": report.top3_accuracy,
        "precision_macro": report.precision_macro,
        "recall_macro": report.recall_macro,
        "f1_macro": report.f1_macro,
        "precision_weighted": report.precision_weighted,
        "recall_weighted": report.recall_weighted,
        "f1_weighted": report.f1_weighted,
    }

    summary_csv = metrics_dir / f"summary_{prefix}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)

    summary_json = metrics_dir / f"summary_{prefix}.json"
    summary_json.write_text(
        json.dumps({**summary_row, "confusion_matrix": report.confusion_matrix}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    per_class_csv = metrics_dir / f"per_class_{prefix}.csv"
    if report.per_class:
        with per_class_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report.per_class[0].keys()))
            writer.writeheader()
            writer.writerows(report.per_class)

    preds_npz = metrics_dir / f"predictions_{prefix}.npz"
    np.savez(
        preds_npz,
        y_true=report.y_true,
        y_pred=report.y_pred,
        probs=report.probs,
        classes=np.asarray(class_names),
        confusion_matrix=np.asarray(report.confusion_matrix, dtype=np.int64),
    )


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    loaders, class_to_idx = create_dataloaders(args.config)

    if args.split not in loaders:
        raise ValueError(f"Split '{args.split}' no disponible. Disponibles: {list(loaders.keys())}")

    # Ordenar nombres de clase según su índice oficial en class_to_idx
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    ordered_class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, resolved_name = _load_model_for_eval(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        model_name_override=args.model_name,
        allow_untrained=args.allow_untrained,
        device=device,
    )

    all_y_true: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for clips, labels in loaders[args.split]:
            clips = clips.to(device, non_blocking=True)
            logits = model(clips)
            probs = logits_to_probs(logits)
            all_y_true.append(labels.numpy())
            all_probs.append(probs)

    y_true = np.concatenate(all_y_true, axis=0)
    probs = np.concatenate(all_probs, axis=0)

    report = compute_metrics(
        y_true=y_true,
        probs=probs,
        class_names=ordered_class_names,
        split=args.split,
    )

    metrics_dir = Path(cfg.get("evaluation", {}).get("metrics_dir", "results/metrics"))
    tag = args.tag or resolved_name
    _save_outputs(report=report, class_names=ordered_class_names, metrics_dir=metrics_dir, tag=tag)

    print(f"Evaluación completada [{tag} | split={args.split} | device={device}]")
    print(f"  Muestras:          {report.num_samples}")
    print(f"  Accuracy:          {report.accuracy:.4f}")
    print(f"  Top-3 Accuracy:    {report.top3_accuracy:.4f}")
    print(f"  F1 (macro):        {report.f1_macro:.4f}")
    print(f"  F1 (weighted):     {report.f1_weighted:.4f}")
    print(f"  Resultados en:     {metrics_dir}")


if __name__ == "__main__":
    main()