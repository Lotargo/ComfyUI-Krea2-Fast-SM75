"""Optional per-model fast node for Krea 2 on SM75.

Combines:
- Step-hybrid comfy-kitchen INT8 Hadamard attention (exact FP16 on early steps)
- Residual step caching (skip46 / skip5 for 8-step schedules, adaptive fbc otherwise)
- Optional W4A4 fusion (shared INT4 quant cache + fused silu_mul + warp FHT+INT4 rotate)

Leaves stock ComfyUI and ComfyUI-Krea2-SM75 untouched. Only activates on models
passed through the "Krea2 Fast (SM75)" node.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import importlib.util
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger("Krea2.FastSM75")
_INSTALLED = False
_ACTIVE_STATE_KEY = "krea2_fast_sm75_state"
_ACTIVE_STATE_VAR: ContextVar[dict | None] = ContextVar("krea2_fast_sm75_state_var", default=None)
_SCOPE_VAR: ContextVar = ContextVar("krea2_fast_sm75_proj_scope", default=None)
_DOWN_VAR: ContextVar[bool] = ContextVar("krea2_fast_sm75_down_scope", default=False)

_OLD_ATTN_FWD = None
_OLD_BLOCK_FWD = None
_OLD_SWIGLU_FWD = None
_OLD_CK_QUANT = None
_OLD_CK_LINEAR = None
_EDGE_OPS = None
_FUSED_OPS = None
_CK = None


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _try_load_helpers():
    global _EDGE_OPS, _FUSED_OPS, _CK
    if _CK is None:
        try:
            import comfy_kitchen as ck
            if ck.int8_attention_is_available():
                _CK = ck
            else:
                log.warning("[Krea2-Fast-SM75] comfy-kitchen int8_attention unavailable on this GPU")
        except Exception as err:
            log.warning("[Krea2-Fast-SM75] comfy-kitchen unavailable: %s", err)
    here = Path(__file__).resolve().parent
    lib_name = "fused.dll" if os.name == "nt" else "libfused_sm75.so"
    if _FUSED_OPS is None and (here / lib_name).is_file() and (here / "fused_ops.py").is_file():
        try:
            _FUSED_OPS = _load_mod("_krea2_fast_sm75_fused_ops", here / "fused_ops.py")
        except Exception as err:
            log.warning("[Krea2-Fast-SM75] could not load bundled fused_ops: %s", err)
    if _EDGE_OPS is None:
        raw_parent = Path(__file__).parent.parent
        for sm75_dir in (raw_parent / "ComfyUI-Krea2-SM75", here.parent / "ComfyUI-Krea2-SM75"):
            if sm75_dir.is_dir() and (sm75_dir / "edge_ops.py").is_file():
                try:
                    _EDGE_OPS = _load_mod("_krea2_fast_sm75_edge_ops", sm75_dir / "edge_ops.py")
                except Exception as err:
                    log.warning("[Krea2-Fast-SM75] could not load ComfyUI-Krea2-SM75 edge_ops: %s", err)
                break


class _ProjectionScope:
    def __init__(self, x: torch.Tensor):
        self.pointer = x.data_ptr()
        self.dtype = x.dtype
        self.device = x.device
        self.elements = x.numel()
        self.width = x.shape[-1]
        self.stream = torch.cuda.current_stream(x.device).cuda_stream
        self.values = {}

    def matches(self, x: torch.Tensor) -> bool:
        return (
            x.is_contiguous()
            and x.dtype == self.dtype
            and x.device == self.device
            and x.data_ptr() == self.pointer
            and x.numel() == self.elements
            and x.shape[-1] == self.width
            and torch.cuda.current_stream(x.device).cuda_stream == self.stream
        )


@contextmanager
def _projection_scope(x: torch.Tensor):
    token = _SCOPE_VAR.set(_ProjectionScope(x))
    try:
        yield
    finally:
        _SCOPE_VAR.reset(token)


def _linear_eligible(module) -> bool:
    return (
        getattr(module, "quant_format", None) == "convrot_w4a4"
        and not module.training
        and not getattr(module, "_full_precision_mm", False)
        and not getattr(module, "_full_precision_mm_config", False)
        and not getattr(module, "comfy_force_cast_weights", False)
        and not getattr(module, "weight_function", ())
        and not getattr(module, "bias_function", ())
        and getattr(module, "pre_quant_scale", None) is None
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and getattr(getattr(module.weight, "_params", None), "linear_dtype", None) == "int4"
    )


def _fusion_enabled(st: dict | None, x: torch.Tensor, modules) -> bool:
    return (
        st is not None
        and st["w4a4_fusion"] != "off"
        and _FUSED_OPS is not None
        and _OLD_CK_QUANT is not None
        and torch.is_inference_mode_enabled()
        and _FUSED_OPS.eligible(x)
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and all(_linear_eligible(m) for m in modules)
    )


def _ensure_hooks():
    global _INSTALLED, _OLD_ATTN_FWD, _OLD_BLOCK_FWD, _OLD_SWIGLU_FWD, _OLD_CK_QUANT, _OLD_CK_LINEAR
    if _INSTALLED:
        return
    _try_load_helpers()
    import comfy.ldm.krea2.model as kmodel
    import comfy.model_management as mm

    try:
        from comfy_kitchen.backends import cuda as ck_cuda
    except Exception:
        ck_cuda = None

    has_ck_w4a4 = (
        ck_cuda is not None
        and hasattr(ck_cuda, "quantize_int4_rowwise_convrot64")
        and hasattr(ck_cuda, "convrot_w4a4_linear")
        and hasattr(ck_cuda, "int4_linear")
        and hasattr(ck_cuda, "_should_use_turing_int4")
    )

    _OLD_ATTN_FWD = kmodel.Attention.forward
    _OLD_BLOCK_FWD = kmodel.SingleStreamBlock.forward
    _OLD_SWIGLU_FWD = kmodel.SwiGLU.forward
    if has_ck_w4a4:
        _OLD_CK_QUANT = ck_cuda.quantize_int4_rowwise_convrot64
        _OLD_CK_LINEAR = ck_cuda.convrot_w4a4_linear

    def _project_qkv(q0, k0, norm, freqs):
        qs = mm.cast_to(norm.qnorm.scale, device=q0.device, dtype=torch.float32) + 1.0
        ks = mm.cast_to(norm.knorm.scale, device=k0.device, dtype=torch.float32) + 1.0
        q = _EDGE_OPS.norm_rope(q0, qs, freqs, norm.qnorm.eps, 1)
        k = _EDGE_OPS.norm_rope(k0, ks, freqs, norm.knorm.eps, 1)
        return q, k

    if has_ck_w4a4:
        @functools.wraps(_OLD_CK_QUANT)
        def shared_quant(x, group_size, stochastic_rounding=0):
            scope = _SCOPE_VAR.get()
            st = _ACTIVE_STATE_VAR.get()
            if st is None or scope is None or stochastic_rounding not in (0, None) or not scope.matches(x):
                return _OLD_CK_QUANT(x, group_size, stochastic_rounding)
            st["quant_calls"] += 1
            key = (group_size, tuple(x.shape))
            value = scope.values.get(key)
            if value is not None:
                st["quant_hits"] += 1
                return value
            value = _OLD_CK_QUANT(x, group_size, stochastic_rounding)
            scope.values[key] = value
            return value

        @functools.wraps(_OLD_CK_LINEAR)
        def fused_linear(x, qweight, wscales, bias=None, convrot_groupsize=256, quant_group_size=64, linear_dtype="int4"):
            st = _ACTIVE_STATE_VAR.get()
            if (
                st is not None
                and st["w4a4_fusion"] == "fused_rotate"
                and _DOWN_VAR.get()
                and _FUSED_OPS is not None
                and _FUSED_OPS.eligible(x)
                and x.shape[-1] == 16384
                and convrot_groupsize == 256
                and quant_group_size == 64
                and linear_dtype == "int4"
                and qweight.shape[-1] == 8192
                and ck_cuda._should_use_turing_int4(x.reshape(-1, 16384))
            ):
                q, scale = _FUSED_OPS.rotate_quant(x.reshape(-1, 16384))
                st["rotate_quant_calls"] += 1
                out = ck_cuda.int4_linear(q, qweight, scale, wscales, bias=bias, out_dtype=x.dtype)
                return out.reshape(*x.shape[:-1], qweight.shape[0])
            return _OLD_CK_LINEAR(
                x, qweight, wscales, bias=bias,
                convrot_groupsize=convrot_groupsize,
                quant_group_size=quant_group_size,
                linear_dtype=linear_dtype,
            )

        ck_cuda.quantize_int4_rowwise_convrot64 = shared_quant
        ck_cuda.convrot_w4a4_linear = fused_linear

    @functools.wraps(_OLD_SWIGLU_FWD)
    def fast_swiglu_forward(self, x):
        st = _ACTIVE_STATE_VAR.get()
        if not _fusion_enabled(st, x, (self.gate, self.up, self.down)):
            return _OLD_SWIGLU_FWD(self, x)
        with _projection_scope(x):
            gate = self.gate(x)
            up = self.up(x)
        middle = _FUSED_OPS.silu_mul(gate, up)
        st["silu_mul_calls"] += 1
        token = _DOWN_VAR.set(st["w4a4_fusion"] == "fused_rotate")
        try:
            return self.down(middle)
        finally:
            _DOWN_VAR.reset(token)

    @functools.wraps(_OLD_ATTN_FWD)
    def fast_attn_forward(self, x, freqs=None, mask=None, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        st = opts.get(_ACTIVE_STATE_KEY)
        if st is None:
            return _OLD_ATTN_FWD(self, x, freqs, mask, opts)

        use_ck = (
            _CK is not None
            and st["int8_from"] is not None
            and st["step"] >= st["int8_from"]
            and mask is None
            and not self.training
            and torch.is_inference_mode_enabled()
            and x.ndim == 3
            and x.shape[0] == 1
            and x.shape[2] == 6144
            and x.shape[1] >= st["int8_min_tokens"]
            and x.dtype == torch.float16
            and self.heads == 48
            and self.kvheads == 12
            and self.headdim == 128
            and not opts.get("patches")
            and not opts.get("patches_replace")
        )
        if not use_ck:
            st["fp16_attn_calls"] += 1
            if _fusion_enabled(st, x, (self.wq, self.wk, self.wv, self.gate)):
                with _projection_scope(x):
                    return _OLD_ATTN_FWD(self, x, freqs, mask, opts)
            return _OLD_ATTN_FWD(self, x, freqs, mask, opts)

        n = x.shape[1]
        if _fusion_enabled(st, x, (self.wq, self.wk, self.wv, self.gate)):
            with _projection_scope(x):
                q0, k0, v, g = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
        else:
            q0, k0, v, g = self.wq(x), self.wk(x), self.wv(x), self.gate(x)

        v_t = v.view(1, n, 12, 128).transpose(1, 2)
        if _EDGE_OPS is not None and freqs is not None and freqs.dtype == torch.float32 and freqs.is_contiguous():
            q, k = _project_qkv(q0, k0, self.qknorm, freqs)
            del q0, k0
            out = _CK.int8_attention(q, k, v_t.contiguous()).transpose(1, 2).reshape(1, n, 6144).contiguous()
            del q, k, v_t, v
            out = _EDGE_OPS.apply_gate(out, g)
        else:
            q, k = self.qknorm(q0.view(1, n, 48, 128).transpose(1, 2), k0.view(1, n, 12, 128).transpose(1, 2))
            q, k = kmodel.apply_rope(q, k, freqs)
            del q0, k0
            out = _CK.int8_attention(q, k, v_t.contiguous()).transpose(1, 2).reshape(1, n, 6144).contiguous()
            del q, k, v_t, v
            out = out * g.sigmoid()
        st["int8_attn_calls"] += 1
        return self.wo(out)

    @functools.wraps(_OLD_BLOCK_FWD)
    def fast_block_forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        st = opts.get(_ACTIVE_STATE_KEY)
        if st is None or st["cache_mode"] == "off" or mask is not None or timestep_zero_index is not None:
            return _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)

        bi = opts.get("block_index", -1)
        last_bi = opts.get("total_blocks", 28) - 1
        cm = st["cache_mode"]

        if cm in ("skip5", "skip46"):
            if bi == 0:
                can_skip = (
                    st["total_steps"] == 8
                    and st["step"] in st["skip_steps"]
                    and st["prev_full_res"] is not None
                    and st["prev_full_res"].shape == x.shape
                    and st["prev_full_res"].device == x.device
                )
                st["skip_this_step"] = can_skip
                st["x_in"] = x
                if can_skip:
                    st["skipped_steps"].append(st["step"])
                    return x
            if st["skip_this_step"]:
                if bi == last_bi:
                    out = st["x_in"] + st["prev_full_res"]
                    st["x_in"] = None
                    return out
                return x
            out = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
            if bi == last_bi:
                st["prev_full_res"] = (out - st["x_in"]).detach()
                st["x_in"] = None
            return out

        # Adaptive FirstBlockCache for arbitrary step counts
        if bi == 0:
            out0 = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
            b0_res = out0 - x
            can_check = (
                st["step"] >= 2
                and st["prev_b0_res"] is not None
                and st["prev_tail_res"] is not None
                and st["prev_b0_res"].shape == b0_res.shape
                and st["prev_b0_res"].device == b0_res.device
                and st["step"] < st["total_steps"] - 1
            )
            do_skip = False
            if can_check:
                denom = float(st["prev_b0_res"].abs().mean().item())
                drift = float((b0_res - st["prev_b0_res"]).abs().mean().item()) / max(denom, 1e-6)
                st["drifts"].append(round(drift, 4))
                do_skip = drift < st["fbc_threshold"]
            else:
                st["drifts"].append(None)
            st["skip_this_step"] = do_skip
            if do_skip:
                st["skipped_steps"].append(st["step"])
            else:
                st["prev_b0_res"] = b0_res.detach()
                st["b0_out"] = out0
            return out0

        if st["skip_this_step"]:
            if bi == last_bi:
                return x + st["prev_tail_res"]
            return x

        out = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
        if bi == last_bi:
            st["prev_tail_res"] = (out - st["b0_out"]).detach()
            st["b0_out"] = None
        return out

    kmodel.SwiGLU.forward = fast_swiglu_forward
    kmodel.Attention.forward = fast_attn_forward
    kmodel.SingleStreamBlock.forward = fast_block_forward
    _INSTALLED = True
    log.info(
        "[Krea2-Fast-SM75] hooks installed (ck_int8=%s, sm75_edge_ops=%s, w4a4_fused=%s)",
        _CK is not None, _EDGE_OPS is not None, _FUSED_OPS is not None and has_ck_w4a4,
    )


_ATTN_MAP = {
    "off": None,
    "ck_i8_s3": 3,
    "ck_i8_s2": 2,
    "ck_i8_s1": 1,
    "ck_i8_all": 0,
}
_SKIP_MAP = {
    "off": (),
    "skip5": (5,),
    "skip46": (4, 6),
    "fbc": (),
}


class Krea2FastSM75:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "attn_mode": (["ck_i8_s2", "ck_i8_s3", "ck_i8_all", "ck_i8_s1", "off"], {"default": "ck_i8_s2"}),
                "cache_mode": (["skip46", "skip5", "fbc", "off"], {"default": "skip46"}),
                "w4a4_fusion": (["fused_rotate", "fused_exact", "off"], {"default": "fused_rotate"}),
                "fbc_threshold": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 0.50, "step": 0.01}),
                "int8_min_tokens": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 64}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/sm75"
    DESCRIPTION = (
        "Accelerates Krea 2 models on SM75 with step-hybrid comfy-kitchen INT8 attention, "
        "residual step caching, and optional W4A4 fusion/rotate. Falls back cleanly to exact FP16 on Edit masks."
    )

    def patch(
        self,
        model,
        attn_mode="ck_i8_s2",
        cache_mode="skip46",
        w4a4_fusion="fused_rotate",
        fbc_threshold=0.15,
        int8_min_tokens=2048,
    ):
        _ensure_hooks()
        m = model.clone()
        int8_from = _ATTN_MAP[attn_mode]
        skip_steps = _SKIP_MAP[cache_mode]

        st = {
            "attn_mode": attn_mode,
            "int8_from": int8_from,
            "int8_min_tokens": int(int8_min_tokens),
            "cache_mode": cache_mode,
            "skip_steps": skip_steps,
            "w4a4_fusion": w4a4_fusion,
            "fbc_threshold": float(fbc_threshold),
            "step": -1,
            "total_steps": 0,
            "last_t": -1.0,
            "skip_this_step": False,
            "prev_full_res": None,
            "prev_b0_res": None,
            "prev_tail_res": None,
            "x_in": None,
            "b0_out": None,
            "skipped_steps": [],
            "drifts": [],
            "int8_attn_calls": 0,
            "fp16_attn_calls": 0,
            "quant_calls": 0,
            "quant_hits": 0,
            "silu_mul_calls": 0,
            "rotate_quant_calls": 0,
        }

        def _reset(total_steps: int, t_val: float):
            st["step"] = 0
            st["total_steps"] = total_steps
            st["last_t"] = t_val
            st["skip_this_step"] = False
            st["prev_full_res"] = None
            st["prev_b0_res"] = None
            st["prev_tail_res"] = None
            st["x_in"] = None
            st["b0_out"] = None
            st["skipped_steps"] = []
            st["drifts"] = []
            st["int8_attn_calls"] = 0
            st["fp16_attn_calls"] = 0
            st["quant_calls"] = 0
            st["quant_hits"] = 0
            st["silu_mul_calls"] = 0
            st["rotate_quant_calls"] = 0

        def unet_wrapper(apply_model, params):
            t_tensor = params.get("timestep")
            c = params.get("c", {})
            opts = c.get("transformer_options", {})
            x_in = params.get("input")
            st["cache_mode"] = "off" if (x_in is not None and x_in.shape[0] != 1) else cache_mode

            sigmas = opts.get("sample_sigmas")
            total_steps = int(len(sigmas) - 1) if sigmas is not None and len(sigmas) > 1 else 0
            t_val = float(t_tensor[0].item()) if t_tensor is not None and t_tensor.numel() > 0 else -1.0

            if st["step"] < 0 or t_val >= st["last_t"] - 1e-6 or (total_steps and total_steps != st["total_steps"]):
                _reset(total_steps, t_val)
            else:
                st["step"] += 1
                st["last_t"] = t_val

            opts[_ACTIVE_STATE_KEY] = st
            ctx_tok = _ACTIVE_STATE_VAR.set(st)
            try:
                return apply_model(params["input"], params["timestep"], **c)
            finally:
                _ACTIVE_STATE_VAR.reset(ctx_tok)
                opts.pop(_ACTIVE_STATE_KEY, None)
                if total_steps and st["step"] == total_steps - 1:
                    log.info(
                        "[Krea2-Fast-SM75] done: attn=%s cache=%s fusion=%s steps=%d skipped=%s "
                        "i8=%d fp16=%d qhits=%d/%d silu=%d rot=%d",
                        st["attn_mode"], st["cache_mode"], st["w4a4_fusion"], st["total_steps"],
                        st["skipped_steps"], st["int8_attn_calls"], st["fp16_attn_calls"],
                        st["quant_hits"], st["quant_calls"], st["silu_mul_calls"], st["rotate_quant_calls"],
                    )

        m.set_model_unet_function_wrapper(unet_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "Krea2FastSM75": Krea2FastSM75,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2FastSM75": "Krea2 Fast (SM75)",
}
