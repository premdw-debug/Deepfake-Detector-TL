"""Device-selection logic. Uses monkeypatching to simulate CUDA / MPS machines."""
import torch

import utils.device as dev


def _patch(monkeypatch, cuda=False, mps_built=False, mps_avail=False, mps_works=True):
    monkeypatch.delenv("DEEPGUARD_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mps_built)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_avail)
    monkeypatch.setattr(dev, "_mps_works", lambda: mps_works)


def test_cuda_wins_over_mps(monkeypatch):
    _patch(monkeypatch, cuda=True, mps_built=True, mps_avail=True)
    assert dev.select_device().type == "cuda"


def test_mps_used_when_no_cuda(monkeypatch):
    _patch(monkeypatch, mps_built=True, mps_avail=True)
    assert dev.select_device().type == "mps"


def test_mps_smoke_test_failure_falls_back_to_cpu(monkeypatch):
    _patch(monkeypatch, mps_built=True, mps_avail=True, mps_works=False)
    assert dev.select_device().type == "cpu"


def test_cpu_when_nothing_available(monkeypatch):
    _patch(monkeypatch)
    assert dev.select_device().type == "cpu"


def test_forced_unavailable_device_falls_back(monkeypatch):
    _patch(monkeypatch)
    assert dev.select_device("cuda").type == "cpu"
    assert dev.select_device("mps").type == "cpu"


def test_real_selection_on_this_machine_runs():
    # No monkeypatching: whatever machine runs this must get a usable device.
    d = dev.select_device()
    assert d.type in {"cuda", "mps", "cpu"}
    assert (torch.ones(2, device=d) + 1).cpu().tolist() == [2.0, 2.0]
