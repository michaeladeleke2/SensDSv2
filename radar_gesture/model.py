"""Network (ResNet-18, 1 input channel, cosine classifier head) and saving / loading model folders.

A model folder holds
    model.safetensors          weights (encoder folder: backbone only; fine-tuned folder: backbone + head)
    config.json                architecture, labels (id2label / label2id), training details
    preprocessor_config.json   how clips are turned into the 1 x 128 x 128 input
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from safetensors.torch import load_file, save_file


class CosHead(nn.Module):
    """Logits = scale * cosine(feature, class weight). Initialised from class-mean features (prototypes)."""

    def __init__(self, dim: int = 512, n_cls: int = 6, scale: float = 10.0):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_cls, dim))
        self.scale = scale

    def forward(self, f):
        return self.scale * F.normalize(f, dim=1) @ F.normalize(self.w, dim=1).t()


def build_backbone() -> nn.Module:
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.fc = nn.Identity()
    return m


class GestureModel(nn.Module):
    """ResNet-18 backbone + cosine head. forward(x: (B, 1, 128, 128)) -> logits (B, n_classes)."""

    def __init__(self, class_names: list[str] | None = None, config: dict | None = None,
                 preprocessor: dict | None = None):
        super().__init__()
        self.net = build_backbone()
        self.class_names = list(class_names or [])
        self.head = CosHead(512, max(len(self.class_names), 1))
        self.config = dict(config or {})
        self.preprocessor = dict(preprocessor or {})

    def features(self, x):
        return self.net(x)

    def forward(self, x):
        return self.head(self.net(x))

    def set_classes(self, class_names: list[str]) -> None:
        self.class_names = list(class_names)
        self.head = CosHead(512, len(class_names)).to(next(self.net.parameters()).device)

    @property
    def device(self):
        return next(self.parameters()).device


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def load_encoder(folder: str | Path, device: str | torch.device = "cpu") -> GestureModel:
    """Pretrained encoder folder (no classes yet) -> GestureModel with an empty head."""
    folder = Path(folder)
    model = GestureModel(config=_read_json(folder / "config.json"),
                         preprocessor=_read_json(folder / "preprocessor_config.json"))
    sd = load_file(str(folder / "model.safetensors"))
    sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    model.net.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def load_model(folder: str | Path, device: str | torch.device = "cpu") -> GestureModel:
    """Fine-tuned model folder -> GestureModel ready for predict_clip / StreamingPredictor."""
    folder = Path(folder)
    cfg = _read_json(folder / "config.json")
    if "id2label" not in cfg:
        raise ValueError(f"{folder} has no labels (id2label): it is an encoder folder, use load_encoder or finetune")
    names = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
    model = GestureModel(names, cfg, _read_json(folder / "preprocessor_config.json"))
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    model.head.scale = float(cfg.get("head_scale", 10.0))
    return model.to(device).eval()


def save_model(model: GestureModel, folder: str | Path, extra_config: dict | None = None) -> Path:
    """Write model.safetensors, config.json (with id2label / label2id) and preprocessor_config.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(folder / "model.safetensors"), metadata={"format": "pt"})
    cfg = dict(model.config)
    cfg.update({
        "architectures": ["GestureModel"],
        "backbone": "resnet18",
        "num_channels": 1,
        "image_size": [128, 128],
        "head": "cosine",
        "head_scale": model.head.scale,
        "id2label": {str(i): n for i, n in enumerate(model.class_names)},
        "label2id": {n: i for i, n in enumerate(model.class_names)},
    })
    cfg.update(extra_config or {})
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    (folder / "preprocessor_config.json").write_text(json.dumps(model.preprocessor, indent=2))
    return folder
