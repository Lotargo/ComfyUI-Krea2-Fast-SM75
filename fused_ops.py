from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

_LIB_NAME = "fused.dll" if os.name == "nt" else "libfused_sm75.so"
_lib = ctypes.CDLL(str(Path(__file__).with_name(_LIB_NAME)))
_ptr = ctypes.c_void_p
_lib.fused_silu_mul.argtypes = [_ptr, _ptr, _ptr, ctypes.c_int64, _ptr]
_lib.fused_silu_mul.restype = ctypes.c_int
_lib.fused_rotate_quant.argtypes = [_ptr, _ptr, _ptr, _ptr, ctypes.c_int, ctypes.c_int, _ptr]
_lib.fused_rotate_quant.restype = ctypes.c_int
_HAS_INT8 = hasattr(_lib, "fused_rotate_quant_int8")
if _HAS_INT8:
    _lib.fused_rotate_quant_int8.argtypes = [_ptr, _ptr, _ptr, _ptr, ctypes.c_int, ctypes.c_int, _ptr]
    _lib.fused_rotate_quant_int8.restype = ctypes.c_int


def eligible(x: torch.Tensor) -> bool:
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.float16
        and x.is_contiguous()
        and not x.requires_grad
        and x.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x.device) == (7, 5)
    )


def has_int8_kernels() -> bool:
    return _HAS_INT8


def _ptr_of(x: torch.Tensor) -> int:
    return x.data_ptr()


def _stream(x: torch.Tensor) -> int:
    return torch.cuda.current_stream(x.device).cuda_stream


def _check(code: int) -> None:
    if code:
        raise RuntimeError(f"Krea2-Fast-SM75 CUDA launch returned {code}")


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not (eligible(gate) and eligible(up) and gate.shape == up.shape and gate.device == up.device):
        return torch.nn.functional.silu(gate).mul_(up)
    with torch.cuda.device(gate.device):
        out = torch.empty_like(gate)
        _check(_lib.fused_silu_mul(_ptr_of(gate), _ptr_of(up), _ptr_of(out), gate.numel(), _stream(gate)))
    return out


def rotate_quant(x: torch.Tensor, up: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    assert eligible(x) and x.ndim == 2 and x.shape[-1] == 16384
    assert up is None or (eligible(up) and x.shape == up.shape and x.device == up.device)
    m, k = x.shape
    with torch.cuda.device(x.device):
        q = torch.empty((m, k // 2), dtype=torch.int8, device=x.device)
        scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        _check(
            _lib.fused_rotate_quant(
                _ptr_of(x),
                _ptr_of(up) if up is not None else None,
                _ptr_of(q),
                _ptr_of(scales),
                m,
                k,
                _stream(x),
            )
        )
    return q, scales


def rotate_quant_int8(x: torch.Tensor, up: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    assert _HAS_INT8, "fused.dll does not export fused_rotate_quant_int8; rebuild with python build.py"
    assert eligible(x) and x.ndim == 2 and x.shape[-1] in (6144, 16384)
    assert up is None or (x.shape[-1] == 16384 and eligible(up) and x.shape == up.shape and x.device == up.device)
    m, k = x.shape
    with torch.cuda.device(x.device):
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        _check(
            _lib.fused_rotate_quant_int8(
                _ptr_of(x),
                _ptr_of(up) if up is not None else None,
                _ptr_of(q),
                _ptr_of(scales),
                m,
                k,
                _stream(x),
            )
        )
    return q, scales
