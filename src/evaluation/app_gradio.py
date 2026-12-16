from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch

from src.data import load_config
from src.models import build_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interfaz Gradio para inferencia de video HAR.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Ruta al YAML de configuración.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Ruta a checkpoint (.pt / .pth).")
    parser.add_argument("--model-name", type=str, default=None, help="Sobrescribe model.name del config.")
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Permite levantar la interfaz sin checkpoint para pruebas de UI.",
    )
    parser.add_argument("--port", type=int, default=7860, help="Puerto local para Gradio.")
    parser.add_argument("--share", action="store_true", help="Crea enlace público temporal de Gradio.")
    return parser.parse_args()


def _load_model(
    cfg: dict[str, Any],
    checkpoint_path: str | None,
    model_name_override: str | None,
    allow_untrained: bool,
    device: torch.device,
) -> torch.nn.Module:
    ckpt_obj: Any = None
    eval_cfg = dict(cfg)

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"No se encontró el checkpoint: {ckpt_file}")
        ckpt_obj = torch.load(ckpt_file, map_location="cpu")
        if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("model_cfg"), dict):
            merged = dict(ckpt_obj["model_cfg"])
            if model_name_override:
                merged["name"] = model_name_override
            eval_cfg["model"] = merged
    elif not allow_untrained:
        raise ValueError(
            "Debes pasar --checkpoint <ruta.pt> o --allow-untrained para iniciar la demo."
        )

    model = build_model(eval_cfg, name=model_name_override, pretrained=False)
    if ckpt_obj is not None:
        state_dict = ckpt_obj["state_dict"] if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj else ckpt_obj
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Incompatibilidad al cargar state_dict. Missing={missing}, Unexpected={unexpected}"
            )

    model.to(device)
    model.eval()
    return model


def _sample_video_clip(
    video_path: str,
    num_frames: int,
    image_size: int,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    frames_rgb: list[np.ndarray] = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        frames_rgb.append(resized)
    cap.release()

    if not frames_rgb:
        raise ValueError("El video no contiene frames legibles.")

    total = len(frames_rgb)
    indices = np.linspace(0, total - 1, num=num_frames, dtype=np.int64)
    sampled = np.stack([frames_rgb[i] for i in indices], axis=0).astype(np.float32) / 255.0  # (T, H, W, C)

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, 3)
    normed = (sampled - mean_arr) / std_arr

    # (T, H, W, C) -> (1, C, T, H, W)
    tensor = torch.from_numpy(normed).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return tensor


def build_demo(
    cfg: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
) -> gr.Blocks:
    class_names: list[str] = list(cfg["classes"])
    video_cfg: dict[str, Any] = cfg.get("video", {})
    num_frames = int(video_cfg.get("num_frames", 16))
    image_size = int(video_cfg.get("image_size", 112))
    mean = list(video_cfg.get("mean", [0.43216, 0.394666, 0.37645]))
    std = list(video_cfg.get("std", [0.22803, 0.22145, 0.216989]))

    def predict(video_file: str | None) -> dict[str, float]:
        if not video_file:
            return {cls: 0.0 for cls in class_names}
        clip = _sample_video_clip(
            video_path=video_file,
            num_frames=num_frames,
            image_size=image_size,
            mean=mean,
            std=std,
        ).to(device)

        with torch.no_grad():
            logits = model(clip)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        return {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    with gr.Blocks(title="HAR Video Recognition") as demo:
        gr.Markdown("# Reconocimiento de Acciones en Video (HAR - UCF101 Subset)")
        gr.Markdown(
            f"Arquitectura activa: **{cfg.get('model', {}).get('name', 'r3d_18')}** · "
            f"Frames: **{num_frames}** · Resolución: **{image_size}x{image_size}**"
        )
        with gr.Row():
            video_input = gr.Video(label="Sube un video", sources=["upload"])
            label_output = gr.Label(num_top_classes=5, label="Probabilidades por clase")

        predict_btn = gr.Button("Clasificar video", variant="primary")
        predict_btn.click(fn=predict, inputs=video_input, outputs=label_output)
        video_input.change(fn=predict, inputs=video_input, outputs=label_output)

    return demo


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        model_name_override=args.model_name,
        allow_untrained=args.allow_untrained,
        device=device,
    )
    demo = build_demo(cfg=cfg, model=model, device=device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()