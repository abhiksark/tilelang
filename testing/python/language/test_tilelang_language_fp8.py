from types import SimpleNamespace

import pytest
import torch

from tilelang import language as T
from tilelang import tvm
from tilelang.language.fp8 import determine_fp8_type, determine_torch_fp8_type, rocm_arch_uses_ocp_fp8


def test_determine_fp8_type_uses_requested_rocm_device(monkeypatch):
    """Select FNUZ or OCP FP8 from the requested device, not fixed device 0."""
    properties = {
        0: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
        1: SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
        2: SimpleNamespace(gcnArchName="gfx1200"),
    }
    requested = []

    def get_device_properties(device):
        requested.append(device)
        if isinstance(device, str):
            idx = int(device.split(":")[1])
        elif isinstance(device, torch.device):
            idx = int(device.index)
        else:
            idx = device
        return properties[idx]

    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties)

    assert determine_fp8_type(device=1) == T.float8_e4m3fn
    assert determine_fp8_type(device="cuda:1") == T.float8_e4m3fn
    assert determine_fp8_type(device=torch.device("cuda", 1)) == T.float8_e4m3fn
    assert determine_fp8_type(device=0) == T.float8_e4m3fnuz
    assert determine_fp8_type(device=2) == T.float8_e4m3fn
    assert determine_fp8_type("e5m2", device=1) == T.float8_e5m2
    assert determine_fp8_type("e5m2", device=0) == T.float8_e5m2fnuz
    assert determine_fp8_type("e5m2", device=2) == T.float8_e5m2
    assert determine_torch_fp8_type(device=1) == torch.float8_e4m3fn
    assert determine_torch_fp8_type(device=0) == torch.float8_e4m3fnuz
    assert determine_torch_fp8_type("e5m2", device=2) == torch.float8_e5m2
    assert requested == [1, "cuda:1", torch.device("cuda", 1), 0, 2, 1, 0, 2, 1, 0, 2]


@pytest.mark.parametrize(
    "arch, expected_ocp",
    [
        ("gfx940", False),
        ("gfx941", False),
        ("gfx942:sramecc+:xnack-", False),
        ("gfx9-4-generic:sramecc+:xnack-", False),
        ("gfx9_4_generic", False),
        ("gfx950:sramecc+:xnack-", True),
        ("gfx1200", True),
        ("gfx1201", True),
        (None, False),
        ("", False),
    ],
)
def test_rocm_arch_uses_ocp_fp8(arch, expected_ocp):
    assert rocm_arch_uses_ocp_fp8(arch) is expected_ocp


def test_determine_fp8_type_honors_explicit_and_active_target(monkeypatch):
    """Resolve FP8 dtypes from explicit or active TVM Target before runtime fallback."""
    properties = {
        0: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
        1: SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
    }
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: properties[0 if dev is None else dev])

    assert determine_fp8_type("e4m3", target={"kind": "hip", "mcpu": "gfx950"}) == T.float8_e4m3fn
    assert determine_fp8_type("e5m2", target={"kind": "hip", "mcpu": "gfx950"}) == T.float8_e5m2
    assert determine_fp8_type("e4m3", target={"kind": "hip", "mcpu": "gfx1200"}) == T.float8_e4m3fn
    assert determine_fp8_type("e4m3", target={"kind": "hip", "mcpu": "gfx942"}) == T.float8_e4m3fnuz
    assert determine_fp8_type("e5m2", target={"kind": "hip", "mcpu": "gfx942"}) == T.float8_e5m2fnuz
    assert determine_fp8_type("e4m3", target="cuda") == T.float8_e4m3fn
    assert determine_torch_fp8_type("e4m3", target={"kind": "hip", "mcpu": "gfx950"}) is torch.float8_e4m3fn
    assert determine_torch_fp8_type("e4m3", target={"kind": "hip", "mcpu": "gfx942"}) is torch.float8_e4m3fnuz

    with tvm.target.Target({"kind": "hip", "mcpu": "gfx950"}):
        assert determine_fp8_type("e4m3") == T.float8_e4m3fn
        assert determine_fp8_type("e5m2") == T.float8_e5m2
        # Explicit device argument still inspects that device rather than ambient Target.current().
        assert determine_fp8_type("e4m3", device=0) == T.float8_e4m3fnuz

    with tvm.target.Target({"kind": "hip", "mcpu": "gfx942"}):
        assert determine_fp8_type("e4m3") == T.float8_e4m3fnuz
        assert determine_fp8_type("e5m2") == T.float8_e5m2fnuz
        assert determine_fp8_type("e4m3", device=1) == T.float8_e4m3fn

    # Bare "hip"/"rocm" targets (and TVM UpdateROCmAttrs's placeholder gfx900)
    # consult the active ROCm device when available and fall back to FNUZ offline.
    assert determine_fp8_type("e4m3", target="hip") == T.float8_e4m3fnuz
    assert determine_fp8_type("e4m3", target={"kind": "hip"}) == T.float8_e4m3fnuz
    assert determine_fp8_type("e4m3", target="hip", device=1) == T.float8_e4m3fn
    assert determine_fp8_type("e4m3", target={"kind": "hip"}, device=1) == T.float8_e4m3fn
    assert determine_fp8_type("e4m3", target="rocm", device=1) == T.float8_e4m3fn
    assert determine_fp8_type("e4m3", target={"kind": "rocm", "mcpu": "gfx950"}) == T.float8_e4m3fn
    with tvm.target.Target({"kind": "hip", "mcpu": "gfx900"}):
        assert determine_fp8_type("e4m3") == T.float8_e4m3fnuz
        assert determine_fp8_type("e4m3", device=1) == T.float8_e4m3fn

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert determine_fp8_type("e4m3", target="hip") == T.float8_e4m3fnuz
    assert determine_fp8_type("e4m3", target={"kind": "hip"}) == T.float8_e4m3fnuz
    assert determine_fp8_type("e5m2", target="rocm") == T.float8_e5m2fnuz
    with tvm.target.Target({"kind": "hip", "mcpu": "gfx900"}):
        assert determine_fp8_type("e4m3") == T.float8_e4m3fnuz
