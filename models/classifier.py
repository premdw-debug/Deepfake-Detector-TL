"""Deepfake classifier wrapper around a HuggingFace image-classification model.

Key safety rule: we NEVER assume "index 0 = real". We read id2label from the model config and
resolve which index means real and which means fake by NAME; if that is ambiguous we raise.
(Real example: two models in this project have the SAME architecture but opposite orderings in the
configs we inspected - see docs/methodology.md.)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import config.settings  # noqa: F401  (must come before torch)
import torch
from PIL import Image

from utils.device import describe_device, select_device
from utils.logging_config import get_logger

log = get_logger(__name__)

_FAKE_NAMES = {"fake", "deepfake", "aigenerated", "ai", "manipulated", "synthetic"}
_REAL_NAMES = {"real", "realism", "authentic", "genuine"}


class LabelMappingError(ValueError):
    """Raised when we cannot tell, from the config alone, which output means real / fake."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_label_indices(id2label: dict) -> tuple[int, int]:
    """Return (real_index, fake_index) from a config's id2label, or raise LabelMappingError."""
    items = {int(k): str(v) for k, v in id2label.items()}
    if len(items) != 2:
        raise LabelMappingError(f"Expected 2 labels, got {items}")
    real = [i for i, n in items.items() if _norm(n) in _REAL_NAMES]
    fake = [i for i, n in items.items() if _norm(n) in _FAKE_NAMES]
    if len(real) != 1 or len(fake) != 1 or real[0] == fake[0]:
        raise LabelMappingError(f"Cannot unambiguously map labels {items} to real/fake")
    return real[0], fake[0]


@dataclass(frozen=True)
class Prediction:
    p_fake: float   # softmax score for the model's "fake" class (NOT a calibrated probability)
    p_real: float
    top_label: str  # raw label name from the model config


class DeepfakeClassifier:
    def __init__(self, model, processor, device: torch.device, model_id: str, revision: str | None = None):
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.model_id = model_id
        self.revision = revision
        self.id2label = {int(k): v for k, v in model.config.id2label.items()}
        self.real_idx, self.fake_idx = resolve_label_indices(self.id2label)

    @classmethod
    def from_pretrained(cls, model_id: str, revision: str | None = None, device: str | None = None):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        dev = select_device(device)
        log.info("Loading %s (revision %s) on %s", model_id, (revision or "latest")[:8], describe_device(dev))
        processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        # use_safetensors=True refuses pickle weights (pickle files can execute code when loaded)
        model = AutoModelForImageClassification.from_pretrained(model_id, revision=revision, use_safetensors=True)
        log.info("Image processor class: %s", type(processor).__name__)
        return cls(model, processor, dev, model_id, revision)

    @torch.inference_mode()
    def _forward(self, images: Sequence[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=torch.float32)
        logits = self.model(pixel_values=pixel_values).logits
        return torch.softmax(logits.float(), dim=-1).cpu()

    def predict(self, images: Sequence[Image.Image], batch_size: int = 8) -> list[Prediction]:
        rgb = [im.convert("RGB") for im in images]  # model expects 3 channels; PNGs may be RGBA/L
        out: list[Prediction] = []
        for start in range(0, len(rgb), batch_size):
            batch = rgb[start:start + batch_size]
            try:
                probs = self._forward(batch)
            except RuntimeError as exc:
                if self.device.type == "cpu":
                    raise
                log.warning("Inference failed on %s (%s); retrying on CPU", self.device.type, exc)
                self.model.to("cpu")
                self.device = torch.device("cpu")
                probs = self._forward(batch)
            for row in probs:
                top = int(row.argmax())
                out.append(Prediction(float(row[self.fake_idx]), float(row[self.real_idx]), self.id2label[top]))
        return out


@lru_cache(maxsize=4)
def get_classifier(model_id: str, revision: str | None = None, device: str | None = None) -> DeepfakeClassifier:
    """Load once, reuse afterwards (loading a ViT takes seconds; inference takes milliseconds)."""
    return DeepfakeClassifier.from_pretrained(model_id, revision, device)
