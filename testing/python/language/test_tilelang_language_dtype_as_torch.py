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
def test_float8_e4m3_callee_allocated_output_stamps_target_dlpack_dtype(monkeypatch, mcpu, expected_storage_dtype):
    """Callee-allocated T.float8_e4m3 outputs must allocate FNUZ on gfx942 and OCP FN on gfx950/gfx1200."""
    # Point ambient PyTorch ROCm runtime at the opposite FP8 encoding so MakePackedAPI
    # can only succeed by scoping ResolveOutputStorage to the PrimFunc's kTarget attr.
    opposite_arch = "gfx950:sramecc+:xnack-" if mcpu == "gfx942" else "gfx942:sramecc+:xnack-"
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(gcnArchName=opposite_arch),
    )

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
    func = func.with_attrs(
        {
            "target": tvm.target.Target({"kind": "hip", "mcpu": mcpu}, host="llvm"),
            "tirx.is_entry_func": True,
            "global_symbol": "cast_fp8",
        }
    )
    assert tvm.target.Target.current(allow_none=True) is None
    entry_func = tilelang.transform.MakePackedAPI()(tvm.IRModule.from_expr(func))["cast_fp8"]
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


def test_profiler_and_autotuner_scope_fp8_e4m3_to_adapter_target(monkeypatch):
    """Profiler and AutoTuner must honor the kernel/compile target for T.float8_e4m3."""
    from tilelang.autotuner.tuner import AutoTuner, _can_reuse_inputs
    from tilelang.engine.param import KernelParam
    from tilelang.profiler import Profiler

    # Simulate a host whose ambient default device is gfx942 (FNUZ) while profiling a gfx950 (OCP) kernel.
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
    )

    gfx950_target = tvm.target.Target({"kind": "hip", "mcpu": "gfx950"})

    class _FakeAdapter:
        target = gfx950_target

        def __call__(self, x):
            return x

    param = KernelParam(dtype=T.float8_e4m3, shape=[16])
    seen_dtypes = []
    profiler = Profiler([param], result_idx=[], supply_type=tilelang.TensorSupplyType.Zero).with_default_adapter(_FakeAdapter())
    profiler.supply = lambda p: seen_dtypes.append(p.torch_dtype()) or torch.zeros(16, dtype=p.torch_dtype())

    inputs = profiler._get_inputs()
    assert seen_dtypes == [torch.float8_e4m3fn]
    assert inputs[0].dtype is torch.float8_e4m3fn

    ref_seen_dtypes = []
    profiler.assert_allclose(lambda x: ref_seen_dtypes.append(T.float8_e4m3.as_torch()) or x, input_tensors=inputs)
    assert ref_seen_dtypes == [torch.float8_e4m3fn]

    assert _can_reuse_inputs([param], [param], inputs, target=gfx950_target)
    assert not _can_reuse_inputs([param], [param], inputs, target=tvm.target.Target({"kind": "hip", "mcpu": "gfx942"}))

    worker_seen_dtypes = []
    tuner = AutoTuner(lambda n: None, configs=[{"n": 16}]).set_compile_args(target={"kind": "hip", "mcpu": "gfx950"})
    pool, futures, _, _ = tuner._prepare_compile_execution(
        config_args=[{"n": 16}],
        grouped_compile_active=False,
        group_compile_size=1,
        compile_func=lambda n: worker_seen_dtypes.append(T.float8_e4m3.as_torch()),
        elaborate_func=lambda n: None,
    )
    try:
        for fut in futures:
            fut.result()
    finally:
        pool.shutdown(wait=True)
    assert worker_seen_dtypes == [torch.float8_e4m3fn]
