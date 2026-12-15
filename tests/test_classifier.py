"""Classifier tests.

  * Label-mapping tests use the REAL id2label dicts from the two models' config.json (fixtures).
  * "Wiring" tests build a tiny ViT with RANDOM weights from the real config. They prove our code
    (processor -> model -> softmax -> label mapping) runs under the installed Transformers/PyTorch.
    Their predictions are meaningless. They say nothing about detection quality.
  * The real-weights test needs the Hub: RUN_REAL_MODEL=1 pytest -m real_model
"""
import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from models.classifier import DeepfakeClassifier, LabelMappingError, resolve_label_indices
from tests.conftest import require_module

FIX = Path(__file__).parent / "fixtures"


def _cfg(name):
    return json.loads((FIX / name).read_text())


def test_primary_label_mapping_from_real_config():
    assert resolve_label_indices(_cfg("primary_config.json")["id2label"]) == (0, 1)   # Realism, Deepfake


def test_secondary_label_mapping_from_real_config():
    assert resolve_label_indices(_cfg("secondary_config.json")["id2label"]) == (0, 1)  # Real, Fake


def test_reversed_order_is_handled_by_name_not_position():
    # A fine-tuned copy of one of these models was seen on the Hub with Fake=0 / Real=1.
    assert resolve_label_indices({"0": "Fake", "1": "Real"}) == (1, 0)


@pytest.mark.parametrize("bad", [{"0": "cat", "1": "dog"}, {"0": "Real", "1": "Real"},
                                 {"0": "a", "1": "b", "2": "c"}, {"0": "Fake", "1": "Deepfake"}])
def test_ambiguous_labels_raise_instead_of_guessing(bad):
    with pytest.raises(LabelMappingError):
        resolve_label_indices(bad)


def test_loading_without_transformers_raises_import_error_not_something_else(monkeypatch):
    """Error-handling test: must run (not skip) on machines with and without transformers."""
    import sys
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        DeepfakeClassifier.from_pretrained("any/model", device="cpu")


def _tiny_random_model(cfg_name: str):
    require_module("transformers", "building the random-weight wiring model")
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    cfg = _cfg(cfg_name)
    cfg["num_hidden_layers"] = 2  # shrink depth for speed; everything else is the real config
    torch.manual_seed(0)
    model = ViTForImageClassification(ViTConfig.from_dict(cfg))
    pre = _cfg("preprocessor_config.json")
    pre.pop("image_processor_type", None)
    return model, ViTImageProcessor(**pre)


@pytest.mark.parametrize("cfg_name", ["primary_config.json", "secondary_config.json"])
def test_wiring_random_weights_end_to_end(cfg_name):
    model, proc = _tiny_random_model(cfg_name)
    clf = DeepfakeClassifier(model, proc, torch.device("cpu"), "random-weights-test")
    imgs = [Image.new("RGB", (300, 200), "white"), Image.new("RGBA", (64, 64), (10, 20, 30, 255)),
            Image.new("L", (50, 80), 90)]
    preds = clf.predict(imgs, batch_size=2)
    assert len(preds) == 3
    for p in preds:
        assert 0.0 <= p.p_fake <= 1.0 and abs(p.p_fake + p.p_real - 1.0) < 1e-5


def test_p_fake_uses_resolved_index_not_position():
    """Force logits that strongly favour index 0, then check that p_fake follows the label NAMES."""
    require_module("transformers", "ViTConfig / ViTImageProcessor used by the stub model")
    from transformers import ViTConfig, ViTImageProcessor

    class Stub(torch.nn.Module):
        def __init__(self, id2label):
            super().__init__()
            self.config = ViTConfig(id2label=id2label, label2id={v: int(k) for k, v in id2label.items()})
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, pixel_values):
            n = pixel_values.shape[0]
            return type("O", (), {"logits": torch.tensor([[10.0, -10.0]] * n)})()

    proc = ViTImageProcessor(size={"height": 224, "width": 224})
    img = Image.new("RGB", (64, 64), "gray")
    fake_first = DeepfakeClassifier(Stub({0: "Fake", 1: "Real"}), proc, torch.device("cpu"), "stub")
    real_first = DeepfakeClassifier(Stub({0: "Real", 1: "Fake"}), proc, torch.device("cpu"), "stub")
    assert fake_first.predict([img])[0].p_fake > 0.99   # index 0 is "Fake" here
    assert real_first.predict([img])[0].p_fake < 0.01   # index 0 is "Real" here


@pytest.mark.real_model
@pytest.mark.skipif(os.getenv("RUN_REAL_MODEL") != "1", reason="OPT-IN: set RUN_REAL_MODEL=1 (needs Hub access and ~343 MB weights per model)")
@pytest.mark.parametrize("which", ["primary", "secondary"])
def test_real_weights_run_and_return_valid_probabilities(which):
    require_module("transformers", "loading the real model")
    from models.model_loader import load_primary, load_secondary
    clf = (load_primary if which == "primary" else load_secondary)()
    preds = clf.predict([Image.new("RGB", (256, 256), (120, 120, 120))])
    assert 0.0 <= preds[0].p_fake <= 1.0 and abs(preds[0].p_fake + preds[0].p_real - 1) < 1e-5


@pytest.mark.real_model
@pytest.mark.skipif(os.getenv("RUN_REAL_MODEL") != "1", reason="OPT-IN: set RUN_REAL_MODEL=1 (needs Hub access and ~343 MB weights per model)")
@pytest.mark.parametrize("which,fixture", [("primary", "primary_config.json"), ("secondary", "secondary_config.json")])
def test_real_pinned_revision_matches_the_config_we_inspected(which, fixture):
    require_module("transformers", "loading the real model")
    from models.model_loader import load_primary, load_secondary
    clf = (load_primary if which == "primary" else load_secondary)()
    expected = _cfg(fixture)
    assert {str(k): v for k, v in clf.model.config.id2label.items()} == expected["id2label"]
    assert clf.model.config.image_size == 224
    out = clf.processor(images=Image.new("RGB", (500, 300)), return_tensors="pt")["pixel_values"]
    assert tuple(out.shape) == (1, 3, 224, 224)
