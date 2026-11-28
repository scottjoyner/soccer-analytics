import pytest

# torch is an optional dependency of the model stack. Skip this module cleanly
# when it is absent; all tests run normally when it is installed.
pytest.importorskip("torch")

import torch  # noqa: E402

from soccer_edge.models.device import resolve_device  # noqa: E402


def test_resolve_device_preferred_is_honored() -> None:
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_is_valid_torch_device() -> None:
    device = resolve_device()
    assert torch.device(device) is not None


def test_resolve_device_invalid_preferred_falls_back() -> None:
    device = resolve_device("not-a-real-device")
    assert device in {"cuda", "mps", "cpu"}
