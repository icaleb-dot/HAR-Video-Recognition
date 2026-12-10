# `src/models/` — Arquitecturas y fábrica `build_model`

Capa de modelos del proyecto. Punto de entrada único: **`build_model`**.

```python
from src.models import build_model, available_models
model = build_model("config/config.yaml")   # ruta al YAML, o un dict ya cargado
```

## Contrato

| | Forma | dtype | Notas |
|---|---|---|---|
| **Entrada** `clips` | `(B, C, T, H, W)` | `float32` | `C=3` RGB normalizado (Kinetics-400). Por defecto `T=16`, `H=W=112`. `B` libre. |
| **Salida** `logits` | `(B, num_classes)` | `float` | Logits **crudos**, sin softmax. |

* `num_classes = len(cfg["classes"])` se calcula siempre dentro de `build_model` (9 con la configuración actual).
* Los modelos **no leen archivos ni rutas de disco**: solo reciben tensores de los `DataLoader`s de `src.data.create_dataloaders`.
* `class_to_idx` **no se redefine aquí**: lo entrega `create_dataloaders`. La capa de salida usa esos mismos índices
  (el índice `i` de los logits corresponde a `cfg["classes"][i]`).
* Entradas inválidas (no 5D, canales ≠ 3, dtype no flotante) lanzan `ValueError` con la forma recibida.

## Arquitecturas

| `name` | Descripción | Preentrenado (`pretrained: true`) | Params (9 clases) |
|---|---|---|---|
| `cnn_pool` | Backbone 2D por frame → pooling temporal `mean`/`max` → `Dropout` → `Linear` | ImageNet-1k | ≈ 11.2 M (resnet18) |
| `cnn_rnn` | Backbone 2D por frame → `GRU`/`LSTM` (opcional bidireccional) → `Dropout` → `Linear` | ImageNet-1k | ≈ 11.8 M (resnet18) |
| `r3d_18` | `torchvision.models.video.r3d_18`, `fc` reemplazada por `Dropout` → `Linear(512, num_classes)` | Kinetics-400 | ≈ 33.2 M |

Flujo de los modelos 2D: `(B,C,T,H,W) → permute/reshape (B·T,C,H,W) → backbone → (B·T,D) → (B,T,D) → pooling/RNN → logits`.
Con `GRU`/`LSTM` se usa el último estado oculto de la última capa (concatenando ambas direcciones si `bidirectional: true`).

## Claves de configuración (`model:` en `config/config.yaml`)

La sección `model` es opcional; si falta se usa `r3d_18` con los valores por defecto de la tabla (con `pretrained: false`).
Las claves comunes aplican a cualquier modelo y cada arquitectura tiene su propia subsección, de modo que **cambiar `name`
no obliga a editar nada más**. Claves desconocidas (typos) lanzan `ValueError` indicando las válidas.

| Clave | Aplica a | Por defecto (código) | Significado |
|---|---|---|---|
| `name` | todos | `r3d_18` | `cnn_pool` \| `cnn_rnn` \| `r3d_18` |
| `pretrained` | todos | `false` | Carga pesos preentrenados (ver más abajo) |
| `dropout` | todos | `0.3` | Dropout antes de la capa lineal final, en `[0, 1)` |
| `freeze_backbone` | todos | `false` | Congela el backbone; solo entrena la cabeza |
| `cnn_pool.backbone` / `cnn_rnn.backbone` | 2D | `resnet18` | `resnet18`, `resnet34`, `resnet50`, `mobilenet_v3_small`, `efficientnet_b0` |
| `cnn_pool.pooling` | `cnn_pool` | `mean` | `mean` \| `max` |
| `cnn_rnn.rnn_type` | `cnn_rnn` | `gru` | `gru` \| `lstm` |
| `cnn_rnn.hidden_size` | `cnn_rnn` | `256` | Tamaño oculto de la RNN |
| `cnn_rnn.num_layers` | `cnn_rnn` | `1` | Capas de la RNN |
| `cnn_rnn.bidirectional` | `cnn_rnn` | `false` | Duplica la dimensión de salida de la RNN |
| `cnn_rnn.rnn_dropout` | `cnn_rnn` | `0.0` | Dropout entre capas de la RNN (requiere `num_layers >= 2`) |
| `r3d_18.unfreeze_layers` | `r3d_18` | `[]` | Bloques a descongelar: `stem`, `layer1`…`layer4` |

Orden de prioridad (de menor a mayor): claves comunes → subsección del modelo → argumentos de `build_model(...)`.

```python
cfg = load_config("config/config.yaml")                          # src.data.load_config o yaml.safe_load
build_model(cfg)                                                 # según cfg["model"]["name"]
build_model(cfg, name="cnn_rnn", rnn_type="lstm", hidden_size=128)   # override puntual
build_model(cfg, name="r3d_18", pretrained=False)                # p. ej. al cargar un checkpoint
build_model(name="cnn_pool", num_classes=9)                      # sin cfg: num_classes explícito
```

Errores: `ValueError` (modelo/clave/valor inválido, `classes` vacías o duplicadas, `num_classes` ≠ `len(classes)`),
`KeyError` (no hay `classes` ni `num_classes`), `FileNotFoundError` (ruta YAML inexistente).

## Uso desde `src/training/`

```python
import torch
from torch import nn
from src.data import create_dataloaders, load_config
from src.models import build_model, count_parameters

cfg = load_config("config/config.yaml")
loaders, class_to_idx = create_dataloaders("config/config.yaml")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(cfg).to(device)
print(count_parameters(model))                   # {'total': ..., 'trainable': ..., 'frozen': ...}

# Learning rates distintos para backbone preentrenado y cabeza nueva (opcional):
optimizer = torch.optim.AdamW(
    [
        {"params": [p for p in model.backbone_parameters() if p.requires_grad], "lr": cfg["training"]["learning_rate"] * 0.1},
        {"params": list(model.head_parameters()), "lr": cfg["training"]["learning_rate"]},
    ],
    weight_decay=cfg["training"]["weight_decay"],
)
criterion = nn.CrossEntropyLoss()                # recibe logits crudos y labels int64
scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

model.train()                                    # importante: reactiva el modo train tras eval()
for clips, labels in loaders["train"]:
    clips, labels = clips.to(device, non_blocking=True), labels.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, enabled=device == "cuda"):
        loss = criterion(model(clips), labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

torch.save({"state_dict": model.state_dict(), "model_cfg": cfg["model"], "class_to_idx": class_to_idx},
           "checkpoints/best.pt")                # checkpoints/ está en .gitignore
```

* Si usas `freeze_backbone` o un descongelamiento parcial, las capas `BatchNorm` congeladas se mantienen en `eval()` aunque llames a
  `model.train()`, para que sus estadísticas no cambien. Métodos útiles: `freeze_backbone()`, `unfreeze_backbone()`,
  `backbone_parameters()`, `head_parameters()` y (solo `r3d_18`) `unfreeze_layers([...])`. Si cambias `requires_grad` a mano
  después de crear el modelo, vuelve a llamar a `model.train()`.
* Con `torch.cuda.amp.autocast` (API antigua) también funciona; se recomienda `torch.amp.autocast`.

## Uso desde `src/evaluation/`

```python
import torch
from src.data import create_dataloaders, load_config
from src.models import build_model

cfg = load_config("config/config.yaml")
loaders, class_to_idx = create_dataloaders("config/config.yaml")
idx_to_class = {i: name for name, i in class_to_idx.items()}

ckpt = torch.load("checkpoints/best.pt", map_location="cpu")
model = build_model(cfg, pretrained=False)       # pretrained=False: los pesos vienen del checkpoint (sin descargas)
model.load_state_dict(ckpt["state_dict"])
model.eval()

with torch.no_grad():
    for clips, labels in loaders["test"]:
        probs = model(clips).softmax(dim=1)      # el softmax se aplica aquí, no dentro del modelo
        preds = probs.argmax(dim=1)              # índices de clase; idx_to_class[int(preds[0])] -> nombre
```

> Debe construirse la **misma arquitectura** (`name` y subsección del modelo) con la que se entrenó; `load_state_dict`
> falla con `Missing/Unexpected keys` en caso contrario. Se puede guardar `cfg["model"]` en el checkpoint, como arriba.

## Dependencias y pesos preentrenados

* `torch` y `torchvision` (ver `requirements.txt` / README para instalarlos según tu hardware). Se requiere `torchvision >= 0.14`
  (usa `models.get_model` y `weights="DEFAULT"`). `PyYAML` para leer el YAML. No hay otras dependencias.
* **Sin pesos preentrenados** (`pretrained: false`): inicialización aleatoria de torchvision; no necesita internet.
  Es lo que usan las pruebas.
* **Con pesos preentrenados** (`pretrained: true`): torchvision descarga los pesos la primera vez a `~/.cache/torch/hub/checkpoints/`
  (ResNet/MobileNet/EfficientNet: ImageNet-1k; `r3d_18`: Kinetics-400). Sin conexión se lanza `RuntimeError` con un mensaje claro;
  en ese caso usa `pretrained: false` o precarga el caché.
* Las medias/desviaciones del `config.yaml` son las de Kinetics-400, correctas para `r3d_18`. Los backbones 2D de ImageNet esperan
  estadísticas muy parecidas (no idénticas); la diferencia es pequeña y no se ajusta en el modelo para mantener un único contrato de datos.
* Los pesos de `r3d_18` se entrenaron con clips de 16 frames a 112×112, pero el modelo acepta otros `T`/`H`/`W` gracias al pooling adaptativo
  (se prueba con `T∈{4,8,16}` y `H=W∈{64,96,112}`).

## Pruebas

```bash
python -m src.models.test_models        # o: python -m unittest src.models.test_models -v
```

No requieren datos ni internet. Verifican, para `cnn_pool` (mean/max), `cnn_rnn` (GRU/LSTM/bidireccional) y `r3d_18` con tensores
sintéticos `(2, 3, 16, 112, 112)`: forma de salida `(2, num_classes)`, dtype flotante, ausencia de NaN/Inf, gradientes finitos en
todos los parámetros entrenables tras `loss.backward()`, tamaños flexibles de batch/T/H/W, `state_dict`/`load_state_dict`,
`torch.autocast`, congelamiento y errores de configuración. Si el dataset está extraído, también prueban un batch real de
`create_dataloaders`.

## Estructura

```text
src/models/
├── __init__.py        # API pública: build_model, available_models, clases de modelos
├── base.py            # BaseVideoClassifier (validación de entrada, congelamiento), count_parameters
├── cnn_temporal.py    # CNNPoolClassifier (cnn_pool) y CNNRNNClassifier (cnn_rnn)
├── r3d.py             # R3D18Classifier (r3d_18)
├── factory.py         # build_model, available_models, MODEL_REGISTRY
├── test_models.py     # Prueba de humo / validación de formas
└── README.md
```
