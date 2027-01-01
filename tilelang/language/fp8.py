from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from tilelang.rocm.target import normalize_rocm_arch, target_get_mcpu

if TYPE_CHECKING:
    import torch
    from tvm.target import Target


_ROCM_FNUZ_ARCHES = frozenset({"gfx940", "gfx941", "gfx942", "gfx9-4-generic", "gfx9_4_generic"})
_ROCM_TARGET_KINDS = frozenset({"hip", "rocm"})


def rocm_arch_uses_ocp_fp8(arch: str | None) -> bool:
    """Return whether a ROCm architecture uses OCP FP8 (FN) rather than FNUZ.

    Matches ``src/tl_templates/hip/hip_fp8.h``: CDNA3 (``gfx940``, ``gfx941``,
    ``gfx942``, ``gfx9-4-generic``) uses FNUZ, while all other known ROCm
    ``gfx*`` targets (such as ``gfx950`` and ``gfx12xx``) use OCP FP8. Returns
    ``False`` when *arch* is unknown or unset.
    """
    normalized = normalize_rocm_arch(arch)
    if normalized is None:
        return False
    return normalized not in _ROCM_FNUZ_ARCHES


def _fp8_type_for_rocm_arch(
    fp8_format: Literal["e4m3", "e5m2"],
    arch: str | None,
):
    from tilelang import language as T

    uses_ocp = rocm_arch_uses_ocp_fp8(arch)
    if fp8_format == "e4m3":
        return T.float8_e4m3fn if uses_ocp else T.float8_e4m3fnuz
    return T.float8_e5m2 if uses_ocp else T.float8_e5m2fnuz


def _is_unpinned_rocm_target_spec(target: str | dict[str, Any] | Target | None) -> bool:
    if isinstance(target, str):
        return target.strip() in _ROCM_TARGET_KINDS
    if isinstance(target, dict):
        return target.get("kind") in _ROCM_TARGET_KINDS and not target.get("mcpu")
    return False


def determine_fp8_type(
    fp8_format: Literal["e4m3", "e5m2"] = "e4m3",
    device: torch.device | int | str | None = None,
    target: str | dict[str, Any] | Target | None = None,
) -> str:
    """
    Select the correct FP8 dtype string for the target or current platform.
    - Non-HIP targets and CUDA defaults use OCP FP8 (E4M3FN / E5M2).
    - ROCm uses FNUZ on CDNA3 (gfx94x) and OCP FP8 on CDNA4 (gfx950) / RDNA4 (gfx12xx).
    """
    import torch
    from tvm.target import Target

    from tilelang import language as T

    if fp8_format not in {"e4m3", "e5m2"}:
        raise ValueError(f"Unsupported FP8 format: {fp8_format}")

    rocm_runtime_available = getattr(torch.version, "hip", None) is not None and torch.cuda.is_available()

    if _is_unpinned_rocm_target_spec(target):
        if not rocm_runtime_available:
            return T.float8_e4m3fnuz if fp8_format == "e4m3" else T.float8_e5m2fnuz
        props = torch.cuda.get_device_properties(device)
        return _fp8_type_for_rocm_arch(fp8_format, getattr(props, "gcnArchName", ""))

    resolved_target = Target(target) if isinstance(target, (str, dict)) else target
    if resolved_target is None and device is None:
        resolved_target = Target.current(allow_none=True)

    if resolved_target is not None:
        if resolved_target.kind.name not in _ROCM_TARGET_KINDS:
            return T.float8_e4m3fn if fp8_format == "e4m3" else T.float8_e5m2
        mcpu = target_get_mcpu(resolved_target)
        # TVM's UpdateROCmAttrs stamps placeholder mcpu="gfx900" (Vega 10, pre-FP8)
        # on bare Target("hip") / Target("rocm") when mcpu is omitted and
        # tvm_callback_rocm_get_arch is unregistered or no ROCm toolchain is found.
        if mcpu is not None and mcpu != "gfx900":
            return _fp8_type_for_rocm_arch(fp8_format, mcpu)
        if not rocm_runtime_available:
            return T.float8_e4m3fnuz if fp8_format == "e4m3" else T.float8_e5m2fnuz

    if getattr(torch.version, "hip", None) is None:
        return T.float8_e4m3fn if fp8_format == "e4m3" else T.float8_e5m2
    if not torch.cuda.is_available():
        return T.float8_e4m3fnuz if fp8_format == "e4m3" else T.float8_e5m2fnuz
    props = torch.cuda.get_device_properties(device)
    gcn_arch = getattr(props, "gcnArchName", "")
    return _fp8_type_for_rocm_arch(fp8_format, gcn_arch)


def determine_torch_fp8_type(
    fp8_format: Literal["e4m3", "e5m2"] = "e4m3",
    device: torch.device | int | str | None = None,
    target: str | dict[str, Any] | Target | None = None,
) -> torch.dtype:
    import torch

    dtype_name = str(determine_fp8_type(fp8_format, device=device, target=target))
    torch_dtype = getattr(torch, dtype_name, None)
    if torch_dtype is None:
        raise RuntimeError(f"PyTorch does not expose dtype {dtype_name}")
    return torch_dtype
