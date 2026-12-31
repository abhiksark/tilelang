from types import SimpleNamespace

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.jit.abi import prepare_tvm_ffi_callee_allocated_outputs
from tilelang.language.dtypes import resolve_torch_storage_dtype


@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_float4_e2m1fnx2_as_torch_uses_storage_dtype_name():
    assert T.float4_e2m1fnx2.as_torch() is torch.float4_e2m1fn_x2
    assert T.float4_e2m1fn.as_torch() is torch.float4_e2m1fn_x2


def test_resolve_torch_storage_dtype_round_trips_through_torch():
    assert resolve_torch_storage_dtype(T.float16) == T.float16
    assert resolve_torch_storage_dtype(T.int4) == T.int8
    assert resolve_torch_storage_dtype(T.dtype("uint4")) == T.uint8

    expected_fp4 = T.float4_e2m1fnx2 if hasattr(torch, "float4_e2m1fn_x2") else T.int8
    assert resolve_torch_storage_dtype(T.float4_e2m1fn) == expected_fp4


def test_float8_e4m3_as_torch_tracks_target_and_rocm_arch_without_stale_cache(monkeypatch):
    """T.float8_e4m3.as_torch() and storage resolution must follow target/device FP8 encoding."""
    target_cases = [
        ("cuda", torch.float8_e4m3fn, T.float8_e4m3fn),
        ({"kind": "hip", "mcpu": "gfx942"}, torch.float8_e4m3fnuz, T.float8_e4m3fnuz),
        ({"kind": "hip", "mcpu": "gfx950"}, torch.float8_e4m3fn, T.float8_e4m3fn),
        ({"kind": "hip", "mcpu": "gfx1200"}, torch.float8_e4m3fn, T.float8_e4m3fn),
    ]
    for target, expected_torch, expected_tl in target_cases:
        with tvm.target.Target(target):
            assert T.float8_e4m3.as_torch() is expected_torch
            assert resolve_torch_storage_dtype(T.float8_e4m3) == expected_tl
            assert T.float8_e5m2.as_torch() is torch.float8_e5m2
            assert resolve_torch_storage_dtype(T.float8_e5m2) == T.float8_e5m2

    active_arch = {"name": "gfx942:sramecc+:xnack-"}
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device=None: SimpleNamespace(gcnArchName=active_arch["name"]),
    )

    assert T.float8_e4m3.as_torch() is torch.float8_e4m3fnuz
    assert resolve_torch_storage_dtype(T.float8_e4m3) == T.float8_e4m3fnuz

    active_arch["name"] = "gfx950:sramecc+:xnack-"
    assert T.float8_e4m3.as_torch() is torch.float8_e4m3fn
    assert resolve_torch_storage_dtype(T.float8_e4m3) == T.float8_e4m3fn

    active_arch["name"] = "gfx1200"
    assert T.float8_e4m3.as_torch() is torch.float8_e4m3fn
    assert resolve_torch_storage_dtype(T.float8_e4m3) == T.float8_e4m3fn


@pytest.mark.parametrize(
    "mcpu, expected_storage_dtype",
    [
        ("gfx942", T.float8_e4m3fnuz),
        ("gfx950", T.float8_e4m3fn),
        ("gfx1200", T.float8_e4m3fn),
    ],
)
def test_float8_e4m3_callee_allocated_output_stamps_target_dlpack_dtype(mcpu, expected_storage_dtype):
    """Callee-allocated T.float8_e4m3 outputs must allocate FNUZ on gfx942 and OCP FN on gfx950/gfx1200."""
    if tvm.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang HIP codegen is not enabled")

    @T.prim_func
    def cast_fp8(X: T.Tensor((16,), T.float32), Y: T.Tensor((16,), T.float8_e4m3)):
        with T.Kernel(1, threads=64):
            for i in T.Parallel(16):
                Y[i] = T.cast(X[i], T.float8_e4m3)

    func, _ = prepare_tvm_ffi_callee_allocated_outputs(
        cast_fp8,
        [1],
        supports_callee_allocated_outputs=True,
    )
    target = {"kind": "hip", "mcpu": mcpu}
    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        artifact = tilelang.lower(func, target=target, enable_device_compile=False)

    entry_func = artifact.host_mod["cast_fp8"]
    prototype_type_codes = []

    def visit(node):
        if (
            isinstance(node, tvm.tirx.Call)
            and isinstance(node.op, tvm.ir.Op)
            and node.op.name == "tirx.tvm_struct_set"
            and isinstance(node.args[0], tvm.tirx.Var)
            and node.args[0].name == "callee_allocated_output_prototype_storage"
            and int(node.args[2]) == 5
        ):
            prototype_type_codes.append(int(node.args[3]))

    tvm.tirx.stmt_functor.post_order_visit(entry_func.body, visit)
    assert prototype_type_codes == [int(expected_storage_dtype.type_code)]
