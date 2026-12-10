"""Prueba de humo de ``src/models``: formas, dtype, NaN/Inf, gradientes y compatibilidad.

Ejecutar desde la raíz del repositorio (no requiere datos ni internet)::

    python -m src.models.test_models
    python -m unittest src.models.test_models -v      # equivalente
    pytest src/models/test_models.py                  # también funciona

Si ``data/processed/UCF101_subset`` existe, ``test_real_dataloader_batch`` además
valida el modelo con un batch real de ``create_dataloaders``.
"""
from __future__ import annotations

import copy
import unittest
from pathlib import Path

import torch
from torch import nn

from src.models import (
    CNNRNNClassifier,
    R3D18Classifier,
    available_models,
    build_model,
    count_parameters,
)
from src.models.factory import _as_mapping

CONFIG_PATH = Path("config/config.yaml")
CLASSES = [f"clase_{i}" for i in range(9)]  # 9 clases, igual que config/config.yaml
NUM_CLASSES = len(CLASSES)

# (nombre, overrides). pretrained=False: la prueba no debe depender de la red.
MODEL_VARIANTS = [
    ("cnn_pool", {"pooling": "mean"}),
    ("cnn_pool", {"pooling": "max"}),
    ("cnn_rnn", {"rnn_type": "gru"}),
    ("cnn_rnn", {"rnn_type": "lstm", "num_layers": 2, "rnn_dropout": 0.1, "bidirectional": True}),
    ("r3d_18", {}),
]


def make(name: str, cfg=None, **overrides) -> nn.Module:
    cfg = cfg if cfg is not None else {"classes": CLASSES}
    overrides.setdefault("pretrained", False)
    return build_model(cfg, name=name, **overrides)


def synthetic_batch(batch=2, frames=16, size=112):
    return torch.randn(batch, 3, frames, size, size, dtype=torch.float32)


class ForwardAndGradientTests(unittest.TestCase):
    def test_shapes_dtype_finite_and_gradients(self):
        torch.manual_seed(0)
        clips = synthetic_batch()
        labels = torch.tensor([0, NUM_CLASSES - 1], dtype=torch.int64)
        for name, kwargs in MODEL_VARIANTS:
            with self.subTest(model=name, **kwargs):
                model = make(name, **kwargs).train()
                logits = model(clips)
                self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))
                self.assertTrue(logits.is_floating_point())
                self.assertEqual(logits.dtype, torch.float32)
                self.assertTrue(torch.isfinite(logits).all(), "logits con NaN/Inf")

                loss = nn.CrossEntropyLoss()(logits, labels)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
                self.assertGreater(len(trainable), 0)
                for pname, param in trainable:
                    self.assertIsNotNone(param.grad, f"sin gradiente: {pname}")
                    self.assertTrue(torch.isfinite(param.grad).all(), f"gradiente NaN/Inf: {pname}")

    def test_flexible_batch_and_spatiotemporal_sizes(self):
        """El pooling adaptativo evita asumir B, T, H, W concretos."""
        for name, kwargs in [("cnn_pool", {}), ("cnn_rnn", {}), ("r3d_18", {})]:
            model = make(name, **kwargs).eval()
            for shape in [(1, 16, 112), (3, 8, 64), (2, 4, 96)]:
                with self.subTest(model=name, B_T_HW=shape), torch.no_grad():
                    batch, frames, size = shape
                    out = model(synthetic_batch(batch, frames, size))
                    self.assertEqual(tuple(out.shape), (batch, NUM_CLASSES))
                    self.assertTrue(torch.isfinite(out).all())

    def test_other_2d_backbones(self):
        for backbone in ("resnet34", "resnet50", "mobilenet_v3_small", "efficientnet_b0"):
            with self.subTest(backbone=backbone), torch.no_grad():
                model = make("cnn_pool", backbone=backbone).eval()
                self.assertEqual(tuple(model(synthetic_batch(1, 4, 64)).shape), (1, NUM_CLASSES))


class CompatibilityTests(unittest.TestCase):
    def test_state_dict_roundtrip(self):
        clips = synthetic_batch(1, 4, 64)
        for name, kwargs in MODEL_VARIANTS:
            with self.subTest(model=name, **kwargs):
                source = make(name, **kwargs).eval()
                target = make(name, **kwargs).eval()
                result = target.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)
                self.assertFalse(result.missing_keys or result.unexpected_keys)
                with torch.no_grad():
                    self.assertTrue(torch.allclose(source(clips), target(clips), atol=1e-5))

    def test_autocast(self):
        """``torch.autocast`` (CPU/bfloat16 y, si hay GPU, CUDA/float16) produce logits finitos."""
        clips = synthetic_batch(1, 4, 64)
        for name, kwargs in [("cnn_pool", {}), ("cnn_rnn", {}), ("r3d_18", {})]:
            with self.subTest(model=name, device="cpu"), torch.no_grad():
                model = make(name, **kwargs).eval()
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = model(clips)
                self.assertEqual(tuple(out.shape), (1, NUM_CLASSES))
                self.assertTrue(torch.isfinite(out.float()).all())
            if torch.cuda.is_available():
                with self.subTest(model=name, device="cuda"), torch.no_grad():
                    model = make(name, **kwargs).cuda().eval()
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(clips.cuda())
                    self.assertTrue(torch.isfinite(out.float()).all())

    def test_frozen_backbone_stays_frozen(self):
        clips = synthetic_batch(2, 4, 64)
        for name, kwargs in [("cnn_pool", {}), ("cnn_rnn", {}), ("r3d_18", {})]:
            with self.subTest(model=name):
                model = make(name, freeze_backbone=True, **kwargs).train()
                self.assertTrue(all(not p.requires_grad for p in model.backbone_parameters()))
                self.assertTrue(all(p.requires_grad for p in model.head_parameters()))
                before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
                model(clips).sum().backward()  # una pasada en train(): las BN congeladas no deben cambiar
                for key, value in model.backbone.state_dict().items():
                    self.assertTrue(torch.equal(before[key], value), f"el backbone congelado cambió: {key}")
                stats = count_parameters(model)
                self.assertGreater(stats["frozen"], 0)
                self.assertEqual(stats["trainable"], sum(p.numel() for p in model.head_parameters()))
                model.unfreeze_backbone()
                self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_r3d_partial_unfreeze(self):
        model = R3D18Classifier(NUM_CLASSES, freeze_backbone=True, unfreeze_layers=["layer4"])
        self.assertTrue(all(p.requires_grad for p in model.backbone.layer4.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.backbone.layer3.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.backbone.stem.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))


class FactoryTests(unittest.TestCase):
    def test_num_classes_from_cfg(self):
        for count in (3, 9):
            with self.subTest(count=count):
                cfg = {"classes": [f"c{i}" for i in range(count)]}
                for name in ("cnn_pool", "cnn_rnn", "r3d_18"):
                    model = make(name, cfg)
                    self.assertEqual(model.num_classes, count)
                    self.assertEqual(model.classifier[-1].out_features, count)

    def test_repo_config_builds_every_model(self):
        if not CONFIG_PATH.is_file():
            self.skipTest("config/config.yaml no encontrado (ejecutar desde la raíz del repo)")
        cfg = _as_mapping(CONFIG_PATH)
        for name in available_models():
            with self.subTest(model=name):
                model = build_model(cfg, name=name, pretrained=False)
                self.assertEqual(model.num_classes, len(cfg["classes"]))
        # YAML sin overrides: la sección model del repo se respeta (aquí solo se comprueba el tipo)
        self.assertIn(cfg["model"]["name"], available_models())
        self.assertIsInstance(build_model(str(CONFIG_PATH), pretrained=False), nn.Module)

    def test_config_values_reach_the_model(self):
        cfg = {
            "classes": CLASSES,
            "model": {
                "name": "cnn_rnn",
                "pretrained": False,
                "dropout": 0.5,
                "cnn_rnn": {"rnn_type": "lstm", "hidden_size": 64, "bidirectional": True},
            },
        }
        model = build_model(cfg)
        self.assertIsInstance(model, CNNRNNClassifier)
        self.assertIsInstance(model.rnn, nn.LSTM)
        self.assertEqual(model.rnn.hidden_size, 64)
        self.assertEqual(model.classifier[0].p, 0.5)
        self.assertEqual(model.classifier[1].in_features, 128)
        # cambiar de arquitectura por override no exige tocar el resto de la sección
        self.assertEqual(type(build_model(cfg, name="cnn_pool")).__name__, "CNNPoolClassifier")

    def test_invalid_configs_raise_clear_errors(self):
        base = {"classes": CLASSES}
        bad_value_errors = [
            ("modelo desconocido", dict(cfg=base, name="vit")),
            ("dropout fuera de rango", dict(cfg=base, name="r3d_18", dropout=1.5)),
            ("clave desconocida", dict(cfg=base, name="r3d_18", hiden_size=3)),
            ("pooling inválido", dict(cfg=base, name="cnn_pool", pooling="median")),
            ("rnn inválida", dict(cfg=base, name="cnn_rnn", rnn_type="transformer")),
            ("backbone inválido", dict(cfg=base, name="cnn_pool", backbone="vgg16")),
            ("capa r3d inválida", dict(cfg=base, name="r3d_18", unfreeze_layers=["layer9"])),
            ("pretrained no booleano", dict(cfg=base, name="r3d_18", pretrained="yes")),
            ("rnn_dropout con 1 capa", dict(cfg=base, name="cnn_rnn", rnn_dropout=0.2)),
            ("hidden_size inválido", dict(cfg=base, name="cnn_rnn", hidden_size=0)),
            ("classes duplicadas", dict(cfg={"classes": ["a", "a"]}, name="r3d_18")),
            ("classes vacías", dict(cfg={"classes": []}, name="r3d_18")),
            ("num_classes != len(classes)", dict(cfg=base, name="r3d_18", num_classes=5)),
            ("cfg de tipo inválido", dict(cfg=42, name="r3d_18")),
            ("model no es mapeo", dict(cfg={**base, "model": ["r3d_18"]})),
            ("clave desconocida en model", dict(cfg={**base, "model": {"nmae": "r3d_18"}})),
            ("typo en subsección", dict(cfg={**base, "model": {"cnn_rnn": {"hidden": 8}}}, name="r3d_18")),
        ]
        for label, kwargs in bad_value_errors:
            with self.subTest(label), self.assertRaises(ValueError):
                build_model(**kwargs)
        with self.subTest("sin classes ni num_classes"), self.assertRaises(KeyError):
            build_model({}, name="r3d_18")
        with self.subTest("YAML inexistente"), self.assertRaises(FileNotFoundError):
            build_model("no/existe.yaml")

    def test_explicit_parameters_without_cfg(self):
        model = build_model(name="cnn_pool", num_classes=4, pretrained=False)
        self.assertEqual(model.num_classes, 4)

    def test_input_validation(self):
        model = make("cnn_pool").eval()
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 112, 112))  # 4D
        with self.assertRaises(ValueError):
            model(torch.randn(2, 16, 3, 112, 112))  # (B, T, C, H, W): canales mal ubicados
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 4, 32, 32, dtype=torch.uint8))  # no flotante


class RealDataLoaderTests(unittest.TestCase):
    def test_real_dataloader_batch(self):
        """Compatibilidad con un batch real (se omite si el dataset no está extraído)."""
        if not CONFIG_PATH.is_file():
            self.skipTest("config/config.yaml no encontrado")
        cfg = _as_mapping(CONFIG_PATH)
        if not Path(cfg["paths"]["extracted_root"], "train").is_dir():
            self.skipTest("Dataset no extraído: ejecutar python -m src.data.extract_dataset")
        from src.data import create_dataloaders  # import tardío: requiere cv2

        loaders, class_to_idx = create_dataloaders(str(CONFIG_PATH))
        clips, labels = next(iter(loaders["train"]))
        model = build_model(cfg, pretrained=False)
        logits = model(clips)
        self.assertEqual(tuple(logits.shape), (clips.shape[0], len(class_to_idx)))
        self.assertTrue(torch.isfinite(logits).all())
        nn.CrossEntropyLoss()(logits, labels).backward()


if __name__ == "__main__":
    print(f"Modelos disponibles: {available_models()}")
    unittest.main(verbosity=2)
