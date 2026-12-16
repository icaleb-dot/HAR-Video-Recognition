"""
Interfaz de escritorio minimalista (sin frameworks externos) para inferencia HAR.

Usa únicamente ``tkinter`` (incluido en Python), ``OpenCV`` y ``PyTorch``.

Ejecución desde la raíz del repositorio:
    python -m src.evaluation.app_ui --checkpoint checkpoints/best_model.pt
    python -m src.evaluation.app_ui --allow-untrained   # prueba de UI sin pesos
"""

from __future__ import annotations

import argparse
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import cv2
import numpy as np
import torch

from src.data import VideoClipTransform, load_config, sample_video_frames
from src.models import build_model

try:
    from PIL import Image, ImageTk

    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# Paleta minimalista oscura
BG_MAIN = "#0F1117"
BG_CARD = "#171A23"
BG_ACCENT = "#222633"
FG_TEXT = "#F1F5F9"
FG_MUTED = "#94A3B8"
ACCENT = "#3B82F6"
ACCENT_HOVER = "#2563EB"
SUCCESS = "#10B981"
BAR_BG = "#262B3A"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ventana minimalista Tkinter para clasificación de video HAR.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Ruta al YAML de configuración.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Ruta a checkpoint (.pt / .pth).")
    parser.add_argument("--model-name", type=str, default=None, help="Sobrescribe model.name del config.")
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Permite abrir la UI sin checkpoint para pruebas visuales.",
    )
    return parser.parse_args()


def _load_model(
    cfg: dict[str, Any],
    checkpoint_path: str | None,
    model_name_override: str | None,
    allow_untrained: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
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
            "Debes pasar --checkpoint <ruta.pt> o --allow-untrained para iniciar la interfaz."
        )

    model = build_model(eval_cfg, name=model_name_override, pretrained=False)
    if ckpt_obj is not None:
        state_dict = ckpt_obj["state_dict"] if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj else ckpt_obj
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Incompatibilidad al cargar state_dict. Missing={missing}, Unexpected={unexpected}")

    resolved_name = (
        model_name_override
        or (eval_cfg.get("model", {}).get("name") if isinstance(eval_cfg.get("model"), dict) else None)
        or "r3d_18"
    )
    model.to(device)
    model.eval()
    return model, str(resolved_name)


class HARMinimalApp(tk.Tk):
    """Ventana minimalista para cargar un video y clasificar la actividad."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model: torch.nn.Module,
        model_name: str,
        device: torch.device,
        has_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.model_name = model_name
        self.device = device
        self.has_checkpoint = has_checkpoint

        self.class_names: list[str] = list(cfg["classes"])
        video_cfg = cfg.get("video", {})
        self.num_frames = int(video_cfg.get("num_frames", 16))
        raw_size = video_cfg.get("image_size", 112)
        self.image_size = int(raw_size[0] if isinstance(raw_size, (list, tuple)) else raw_size)
        self.transform = VideoClipTransform(
            image_size=self.image_size,
            mean=video_cfg.get("mean", [0.43216, 0.394666, 0.37645]),
            std=video_cfg.get("std", [0.22803, 0.22145, 0.216989]),
            augment=False,
        )

        self.selected_video: Path | None = None
        self._preview_photo: Any = None

        self.title("HAR · Reconocimiento de Actividades")
        self.geometry("760x480")
        self.minsize(680, 440)
        self.configure(bg=BG_MAIN)

        self._build_ui()

    def _build_ui(self) -> None:
        # Encabezado
        header = tk.Frame(self, bg=BG_MAIN)
        header.pack(fill="x", padx=24, pady=(20, 12))

        tk.Label(
            header,
            text="Reconocimiento de Actividades en Video",
            font=("Segoe UI", 16, "bold"),
            fg=FG_TEXT,
            bg=BG_MAIN,
        ).pack(anchor="w")

        status_weights = "pesos cargados" if self.has_checkpoint else "sin checkpoint (modo prueba)"
        tk.Label(
            header,
            text=f"Modelo: {self.model_name}  ·  {self.num_frames} frames @ {self.image_size}x{self.image_size}  ·  {self.device}  ·  {status_weights}",
            font=("Segoe UI", 9),
            fg=FG_MUTED,
            bg=BG_MAIN,
        ).pack(anchor="w", pady=(2, 0))

        # Contenedor principal de 2 columnas
        body = tk.Frame(self, bg=BG_MAIN)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 20))
        body.columnconfigure(0, weight=1, uniform="col")
        body.columnconfigure(1, weight=1, uniform="col")
        body.rowconfigure(0, weight=1)

        # Panel izquierdo: selección y vista previa
        left_card = tk.Frame(body, bg=BG_CARD, highlightbackground=BG_ACCENT, highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.preview_label = tk.Label(
            left_card,
            text="Ningún video seleccionado",
            font=("Segoe UI", 10),
            fg=FG_MUTED,
            bg=BG_ACCENT,
            width=36,
            height=11,
        )
        self.preview_label.pack(fill="both", expand=True, padx=16, pady=(16, 10))

        self.file_info_label = tk.Label(
            left_card,
            text="Formatos: .avi, .mp4, .mov",
            font=("Segoe UI", 9),
            fg=FG_MUTED,
            bg=BG_CARD,
            anchor="w",
        )
        self.file_info_label.pack(fill="x", padx=16, pady=(0, 10))

        btn_row = tk.Frame(left_card, bg=BG_CARD)
        btn_row.pack(fill="x", padx=16, pady=(0, 16))

        self.select_btn = tk.Button(
            btn_row,
            text="Cargar video",
            command=self._on_select_video,
            font=("Segoe UI", 10, "bold"),
            fg=FG_TEXT,
            bg=BG_ACCENT,
            activebackground="#2E3446",
            activeforeground=FG_TEXT,
            relief="flat",
            cursor="hand2",
            padx=14,
            pady=8,
        )
        self.select_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.classify_btn = tk.Button(
            btn_row,
            text="Clasificar",
            command=self._on_classify,
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg=ACCENT,
            activebackground=ACCENT_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            state="disabled",
            padx=14,
            pady=8,
        )
        self.classify_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))

        # Panel derecho: predicción
        right_card = tk.Frame(body, bg=BG_CARD, highlightbackground=BG_ACCENT, highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        tk.Label(
            right_card,
            text="PREDICCIÓN",
            font=("Segoe UI", 9, "bold"),
            fg=FG_MUTED,
            bg=BG_CARD,
        ).pack(anchor="w", padx=16, pady=(16, 4))

        self.top_pred_label = tk.Label(
            right_card,
            text="—",
            font=("Segoe UI", 18, "bold"),
            fg=SUCCESS,
            bg=BG_CARD,
            anchor="w",
        )
        self.top_pred_label.pack(fill="x", padx=16, pady=(0, 12))

        tk.Label(
            right_card,
            text="Top-5 probabilidades",
            font=("Segoe UI", 9),
            fg=FG_MUTED,
            bg=BG_CARD,
        ).pack(anchor="w", padx=16, pady=(0, 8))

        self.bars_canvas = tk.Canvas(
            right_card,
            bg=BG_CARD,
            highlightthickness=0,
        )
        self.bars_canvas.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.bars_canvas.bind("<Configure>", lambda _e: self._draw_empty_bars())
        self._last_probs: list[tuple[str, float]] = []

    def _on_select_video(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Videos", "*.avi *.mp4 *.mov *.mkv"), ("Todos los archivos", "*.*")],
        )
        if not path_str:
            return

        video_path = Path(path_str)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            messagebox.showerror("Error", f"No se pudo abrir el video:\n{video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if fps > 0 else 0.0

        # Leer frame intermedio para vista previa
        if total_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        ok, frame_bgr = cap.read()
        cap.release()

        self.selected_video = video_path
        self.file_info_label.config(
            text=f"{video_path.name}  ·  {total_frames} frames  ·  {duration:.1f}s"
        )
        self.classify_btn.config(state="normal")
        self.top_pred_label.config(text="Listo para clasificar", fg=FG_TEXT)
        self._last_probs = []
        self._draw_empty_bars()

        if ok and frame_bgr is not None and HAS_PIL:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img.thumbnail((320, 210))
            self._preview_photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self._preview_photo, text="")
        else:
            self.preview_label.config(image="", text=f"Video cargado:\n{video_path.name}")

    def _on_classify(self) -> None:
        if self.selected_video is None:
            return
        self.classify_btn.config(state="disabled", text="Analizando...")
        self.select_btn.config(state="disabled")
        self.top_pred_label.config(text="Procesando...", fg=FG_MUTED)

        thread = threading.Thread(target=self._run_inference, args=(self.selected_video,), daemon=True)
        thread.start()

    def _center_crop_square(self, frames: torch.Tensor) -> torch.Tensor:
        """Recorta al cuadrado central si el video es vertical o muy panorámico."""
        _, h, w, _ = frames.shape
        if h == w:
            return frames
        side = min(h, w)
        top = (h - side) // 2
        left = (w - side) // 2
        return frames[:, top : top + side, left : left + side, :]

    def _run_inference(self, video_path: Path) -> None:
        try:
            frames = sample_video_frames(video_path, num_frames=self.num_frames)
            frames = self._center_crop_square(frames)
            clip_tensor = self.transform(frames).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(clip_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            ranked = sorted(
                [(self.class_names[i], float(probs[i])) for i in range(len(self.class_names))],
                key=lambda item: item[1],
                reverse=True,
            )[:5]
            self.after(0, lambda: self._show_results(ranked))
        except Exception as exc:
            self.after(0, lambda: self._show_error(str(exc)))

    def _show_results(self, ranked: list[tuple[str, float]]) -> None:
        self.classify_btn.config(state="normal", text="Clasificar")
        self.select_btn.config(state="normal")
        top_cls, top_prob = ranked[0]
        self.top_pred_label.config(text=f"{top_cls} ({top_prob * 100:.1f}%)", fg=SUCCESS)
        self._last_probs = ranked
        self._draw_bars(ranked)

    def _show_error(self, msg: str) -> None:
        self.classify_btn.config(state="normal", text="Clasificar")
        self.select_btn.config(state="normal")
        self.top_pred_label.config(text="Error", fg="#EF4444")
        messagebox.showerror("Error en inferencia", msg)

    def _draw_empty_bars(self) -> None:
        if self._last_probs:
            self._draw_bars(self._last_probs)
            return
        self.bars_canvas.delete("all")

    def _draw_bars(self, ranked: list[tuple[str, float]]) -> None:
        c = self.bars_canvas
        c.delete("all")
        width = max(c.winfo_width(), 220)
        row_h = 46

        for idx, (cls_name, prob) in enumerate(ranked):
            y0 = idx * row_h + 4
            c.create_text(
                0,
                y0,
                text=cls_name,
                anchor="nw",
                fill=FG_TEXT if idx == 0 else FG_MUTED,
                font=("Segoe UI", 10, "bold" if idx == 0 else "normal"),
            )
            c.create_text(
                width,
                y0,
                text=f"{prob * 100:.1f}%",
                anchor="ne",
                fill=FG_TEXT if idx == 0 else FG_MUTED,
                font=("Segoe UI", 10),
            )
            bar_y = y0 + 22
            c.create_rectangle(0, bar_y, width, bar_y + 10, fill=BAR_BG, outline="")
            fill_w = max(int(width * prob), 2)
            bar_color = SUCCESS if idx == 0 else ACCENT
            c.create_rectangle(0, bar_y, fill_w, bar_y + 10, fill=bar_color, outline="")


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, resolved_name = _load_model(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        model_name_override=args.model_name,
        allow_untrained=args.allow_untrained,
        device=device,
    )
    app = HARMinimalApp(
        cfg=cfg,
        model=model,
        model_name=resolved_name,
        device=device,
        has_checkpoint=args.checkpoint is not None,
    )
    app.mainloop()


if __name__ == "__main__":
    main()
