"""Test CPU, CUDA and absent PyTorch runtime reporting without requiring hardware."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cpatk.runtime_info import collect_runtime_info


@pytest.mark.parametrize("available,device", [(False, "cpu"), (True, "Test GPU")])
def test_device_provenance(available, device, monkeypatch) -> None:
    """Record the device reported by the selected PyTorch installation.

    Args:
        available: Whether the optional dependency is available in this case.
        device: Requested computation device.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    cuda = SimpleNamespace(
        is_available=Mock(return_value=available), get_device_name=Mock(return_value=device)
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    values = collect_runtime_info(check_device=True).set_index("item")["value"]
    assert values["torch_cuda_available"] == str(available)
    assert values["torch_device"] == device


def test_device_without_torch(monkeypatch) -> None:
    """Record an unavailable optional runtime while retaining all other provenance.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    monkeypatch.setitem(sys.modules, "torch", None)
    values = collect_runtime_info(check_device=True).set_index("item")["value"]
    assert values["torch_cuda_available"] == "False"
    assert values["torch_device"].startswith("unavailable:")
