"""
Script de entrenamiento con fine-tuning en 2 etapas, LR scheduler y early stopping.

Ejecución desde la raíz del repositorio:
    python -m src.training.train
    python -m src.training.train --model-name r3d_18 --epochs 25 --batch-size 8
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.data import create_dataloaders, load_config
from src.models import build_model, count_parameters


class EarlyStopping:
    """Detiene el entrenamiento cuando val_loss deja de mejorar."""

    def __init__(self, patience: int = 6, min_delta: float = 1e-4) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.best_loss: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Actualiza estado y retorna True si es el mejor val_loss hasta ahora."""
        if self.best_loss is None or val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento de modelos HAR en UCF101 subset.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Ruta al YAML de configuración.")
    parser.add_argument("--model-name", type=str, default=None, help="Sobrescribe model.name (cnn_pool | cnn_rnn | r3d_18).")
    parser.add_argument("--epochs", type=int, default=None, help="Sobrescribe training.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Sobrescribe training.batch_size.")
    parser.add_argument("--no-warmup", action="store_true", help="Desactiva la etapa 1 de warmup de cabeza.")
    return parser.parse_args()


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    desc: str = "Train",
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for clips, labels in tqdm(loader, desc=desc, leave=False):
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                logits = model(clips)
                loss = criterion(logits, labels)

            if is_train:
                assert optimizer is not None
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    return avg_loss, avg_acc


def _build_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    t_max: int,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    name = (name or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, t_max), eta_min=1e-6)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    return None


def _save_history_and_plot(
    history: list[dict[str, Any]],
    metrics_dir: Path,
    figures_dir: Path,
    model_name: str,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / f"history_{model_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Val Loss")
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label="Train Acc")
    axes[1].plot(epochs, val_acc, label="Val Acc")
    axes[1].set_title(f"{model_name} - Accuracy")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / f"training_curves_{model_name}.png", dpi=180)
    plt.close(fig)


def train_model(
    config_path: str | Path = "config/config.yaml",
    model_name_override: str | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    no_warmup: bool = False,
) -> Path:
    cfg = load_config(config_path)
    _set_seed(int(cfg.get("seed", 42)))

    if batch_size_override is not None:
        cfg["training"]["batch_size"] = int(batch_size_override)

    loaders, class_to_idx = create_dataloaders(config_path)
    if batch_size_override is not None:
        # Recrear con batch_size actualizado si hubo override
        train_ds = loaders["train"].dataset
        val_ds = loaders["val"].dataset
        tcfg = cfg["training"]
        loaders["train"] = torch.utils.data.DataLoader(
            train_ds,
            batch_size=tcfg["batch_size"],
            shuffle=True,
            num_workers=tcfg["num_workers"],
            pin_memory=tcfg.get("pin_memory", False),
        )
        loaders["val"] = torch.utils.data.DataLoader(
            val_ds,
            batch_size=tcfg["batch_size"],
            shuffle=False,
            num_workers=tcfg["num_workers"],
            pin_memory=tcfg.get("pin_memory", False),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, name=model_name_override).to(device)
    model_name = model_name_override or cfg.get("model", {}).get("name", "r3d_18")

    tcfg = cfg["training"]
    total_epochs = int(epochs_override or tcfg.get("epochs", 25))
    warmup_epochs = 0 if no_warmup else int(tcfg.get("warmup_head_epochs", 5))
    warmup_epochs = min(warmup_epochs, total_epochs)

    head_lr = float(tcfg.get("head_lr", 1e-3))
    finetune_lr = float(tcfg.get("learning_rate", 1e-4))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    scheduler_name = str(tcfg.get("scheduler", "cosine"))
    patience = int(tcfg.get("early_stopping_patience", 6))
    use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"

    checkpoints_dir = Path(cfg.get("paths", {}).get("checkpoints", "checkpoints"))
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = checkpoints_dir / f"best_{model_name}.pt"

    metrics_dir = Path(cfg.get("evaluation", {}).get("metrics_dir", "results/metrics"))
    figures_dir = Path(cfg.get("evaluation", {}).get("figures_dir", "results/figures"))

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
    early_stopping = EarlyStopping(patience=patience)

    # Configurar Etapa 1 (warmup solo cabeza) o directo Etapa 2
    if warmup_epochs > 0:
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=head_lr,
            weight_decay=weight_decay,
        )
        scheduler = None
        current_stage = "warmup_head"
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=finetune_lr,
            weight_decay=weight_decay,
        )
        scheduler = _build_scheduler(scheduler_name, optimizer, total_epochs)
        current_stage = "finetune"

    params_info = count_parameters(model)
    print(
        f"\nIniciando entrenamiento [{model_name}] en {device} | "
        f"trainable={params_info['trainable']:,} / total={params_info['total']:,} | "
        f"epochs={total_epochs} (warmup={warmup_epochs}) | batch_size={tcfg['batch_size']}\n"
    )

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0

    for epoch in range(1, total_epochs + 1):
        # Transición de Etapa 1 -> Etapa 2
        if warmup_epochs > 0 and epoch == warmup_epochs + 1:
            model_cfg = cfg.get("model", {})
            freeze_cfg = bool(model_cfg.get("freeze_backbone", False))
            unfreeze_layers = (model_cfg.get(model_name, {}) or {}).get("unfreeze_layers", [])

            if freeze_cfg and unfreeze_layers and hasattr(model, "unfreeze_layers"):
                model.unfreeze_layers(unfreeze_layers)
            elif not freeze_cfg:
                model.unfreeze_backbone()

            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=finetune_lr,
                weight_decay=weight_decay,
            )
            scheduler = _build_scheduler(scheduler_name, optimizer, total_epochs - warmup_epochs)
            current_stage = "finetune"
            # Reiniciar paciencia de early stopping al iniciar el fine-tuning completo
            early_stopping = EarlyStopping(patience=patience)
            p_info = count_parameters(model)
            print(f"\n[Etapa 2: Fine-tuning] trainable={p_info['trainable']:,} | lr={finetune_lr}\n")

        train_loss, train_acc = _run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{total_epochs} [Train]",
        )
        val_loss, val_acc = _run_epoch(
            model,
            loaders["val"],
            criterion,
            device,
            optimizer=None,
            use_amp=use_amp,
            desc=f"Epoch {epoch}/{total_epochs} [Val]",
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "stage": current_stage,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        improved_loss = early_stopping.step(val_loss)
        improved_acc = val_acc > best_val_acc
        saved_marker = ""

        # Guardar si mejora val_acc o mejora val_loss empatando en val_acc
        if improved_acc or (val_acc == best_val_acc and improved_loss):
            best_val_acc = max(best_val_acc, val_acc)
            model_cfg_ckpt = dict(cfg.get("model", {}))
            model_cfg_ckpt["name"] = model_name
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_cfg": model_cfg_ckpt,
                    "class_to_idx": class_to_idx,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                best_ckpt_path,
            )
            saved_marker = " *"

        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} [{current_stage:<11}] "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{saved_marker}"
        )

        if current_stage == "finetune" and early_stopping.should_stop:
            print(f"\n[EarlyStopping] Sin mejora en val_loss durante {patience} épocas. Deteniendo.")
            break

    _save_history_and_plot(history, metrics_dir, figures_dir, model_name)
    print(f"\nEntrenamiento finalizado. Mejor val_acc={best_val_acc:.4f}")
    print(f"Checkpoint guardado en: {best_ckpt_path}")
    print(f"Historial y curvas en:  {metrics_dir} / {figures_dir}")
    return best_ckpt_path


def main() -> None:
    args = _parse_args()
    train_model(
        config_path=args.config,
        model_name_override=args.model_name,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        no_warmup=args.no_warmup,
    )


if __name__ == "__main__":
    main()
