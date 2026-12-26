"""Optional per-model fast node for Krea 2 on SM75.

Combines:
- Step-hybrid comfy-kitchen INT8 Hadamard attention (exact FP16 on early steps)
- Residual step caching (skip46 / skip5 for 8-step schedules, adaptive fbc otherwise)
- Optional W4A4 and INT8 ConvRot fusion:
  - W4A4: shared INT4 quant cache + zero-SMEM fused SwiGLU+H256+INT4 (K=16384, 0-ULP)
  - INT8: shared INT8 quant cache + Turing fused INT8 GEMM + zero-SMEM fused
    H256+INT8 (K=6144) and SwiGLU+H256+INT8 (K=16384)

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
_PENDING_SWIGLU_VAR: ContextVar[tuple[torch.Tensor, torch.Tensor] | None] = ContextVar(
    "krea2_fast_sm75_pending_swiglu", default=None
)

_OLD_ATTN_FWD = None
_OLD_BLOCK_FWD = None
_OLD_SWIGLU_FWD = None
_OLD_TXTFUSION_FWD = None
_OLD_PREFETCH_POP = None
_OLD_CK_QUANT = None
_OLD_CK_LINEAR = None
_OLD_CK_INT8_LINEAR = None
_EDGE_OPS = None
_FUSED_OPS = None
_CK = None
_SENTINEL = object()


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
        # Hold a tensor reference so the CUDA caching allocator cannot reuse x's pointer.
        self.tensor = x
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


@contextmanager
def _pause_malloc_graph():
    try:
        import comfy.model_prefetch as mp
        pause_fn = getattr(mp, "pause_malloc_graph", None)
    except Exception:
        pause_fn = None
    if pause_fn is None:
        yield
        return
    with pause_fn():
        yield


def _common_linear_ok(module) -> bool:
    return (
        not module.training
        and not getattr(module, "_full_precision_mm", False)
        and not getattr(module, "_full_precision_mm_config", False)
        and not getattr(module, "comfy_force_cast_weights", False)
        and not getattr(module, "weight_function", ())
        and not getattr(module, "bias_function", ())
        and getattr(module, "pre_quant_scale", None) is None
        and not module._forward_hooks
        and not module._forward_pre_hooks
    )


def _w4a4_linear_eligible(module) -> bool:
    return (
        getattr(module, "quant_format", None) == "convrot_w4a4"
        and _common_linear_ok(module)
        and getattr(getattr(module.weight, "_params", None), "linear_dtype", None) == "int4"
    )


def _int8_linear_eligible(module) -> bool:
    params = getattr(getattr(module, "weight", None), "_params", None)
    return (
        params is not None
        and getattr(params, "convrot", False)
        and getattr(params, "convrot_groupsize", 0) == 256
        and getattr(params, "is_weight", False)
        and not getattr(params, "transposed", False)
        and not getattr(params, "tiled", False)
        and getattr(module.weight, "_layout_cls", None) == "TensorWiseINT8Layout"
        and _common_linear_ok(module)
    )


def _fusion_kind(st: dict | None, x: torch.Tensor, modules) -> str | None:
    if (
        st is None
        or st["w4a4_fusion"] == "off"
        or _FUSED_OPS is None
        or not torch.is_inference_mode_enabled()
        or not _FUSED_OPS.eligible(x)
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return None
    if _OLD_CK_QUANT is not None and all(_w4a4_linear_eligible(m) for m in modules):
        return "w4a4"
    if _OLD_CK_INT8_LINEAR is not None and all(_int8_linear_eligible(m) for m in modules):
        return "int8"
    return None


def _ensure_hooks():
    global _INSTALLED, _OLD_ATTN_FWD, _OLD_BLOCK_FWD, _OLD_SWIGLU_FWD
    global _OLD_TXTFUSION_FWD, _OLD_PREFETCH_POP
    global _OLD_CK_QUANT, _OLD_CK_LINEAR, _OLD_CK_INT8_LINEAR
    if _INSTALLED:
        return
    _try_load_helpers()
    import comfy.ldm.krea2.model as kmodel
    import comfy.model_management as mm
    try:
        import comfy.model_prefetch as mp
    except Exception:
        mp = None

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
    has_ck_int8 = (
        ck_cuda is not None
        and hasattr(ck_cuda, "int8_linear")
        and hasattr(ck_cuda, "quantize_int8_rowwise_convrot64")
        and hasattr(ck_cuda, "_int8_linear_turing_quantized")
        and hasattr(ck_cuda, "_int8_weight_scale_arg")
        and hasattr(ck_cuda, "_cuda_device_should_use_turing_kernels")
    )

    _OLD_ATTN_FWD = kmodel.Attention.forward
    _OLD_BLOCK_FWD = kmodel.SingleStreamBlock.forward
    _OLD_SWIGLU_FWD = kmodel.SwiGLU.forward
    _OLD_TXTFUSION_FWD = kmodel.TextFusionTransformer.forward
    if mp is not None and hasattr(mp, "prefetch_queue_pop"):
        _OLD_PREFETCH_POP = mp.prefetch_queue_pop
    if has_ck_w4a4:
        _OLD_CK_QUANT = ck_cuda.quantize_int4_rowwise_convrot64
        _OLD_CK_LINEAR = ck_cuda.convrot_w4a4_linear
    if has_ck_int8:
        _OLD_CK_INT8_LINEAR = ck_cuda.int8_linear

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
            key = ("w4", group_size, tuple(x.shape))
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
                pending = _PENDING_SWIGLU_VAR.get()
                if pending is not None:
                    gate, up = pending
                    _PENDING_SWIGLU_VAR.set(None)
                    q, scale = _FUSED_OPS.rotate_quant(gate.reshape(-1, 16384), up.reshape(-1, 16384))
                    st["silu_mul_calls"] += 1
                else:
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

    if has_ck_int8:
        @functools.wraps(_OLD_CK_INT8_LINEAR)
        def fused_int8_linear(
            x,
            weight,
            weight_scale,
            bias=None,
            out_dtype=None,
            convrot=False,
            convrot_groupsize=256,
            input_act=None,
            input_act_weight=None,
            input_act_eps=0.0,
            residual=None,
            residual_scale=None,
        ):
            st = _ACTIVE_STATE_VAR.get()
            if (
                st is not None
                and st["w4a4_fusion"] != "off"
                and convrot
                and convrot_groupsize == 256
                and input_act in (None, "none")
                and residual is None
                and _FUSED_OPS is not None
                and _FUSED_OPS.eligible(x)
                and weight.is_cuda
                and weight.dtype == torch.int8
                and ck_cuda._cuda_device_should_use_turing_kernels(x.get_device())
            ):
                orig_shape = x.shape
                out_dt = out_dtype or x.dtype
                k = orig_shape[-1]
                m = x.numel() // k
                if out_dt == torch.float16 and m > 2 and k == weight.shape[1]:
                    w_contig = weight if weight.is_contiguous() else weight.contiguous()
                    ws = ck_cuda._int8_weight_scale_arg(weight_scale, x.device)

                    # Fused SwiGLU + H256 + INT8 for K=16384 (replaces SM75 fit=False fallback)
                    if (
                        st["w4a4_fusion"] == "fused_rotate"
                        and _DOWN_VAR.get()
                        and k == 16384
                        and _FUSED_OPS.has_int8_kernels()
                    ):
                        pending = _PENDING_SWIGLU_VAR.get()
                        if pending is not None:
                            gate, up = pending
                            _PENDING_SWIGLU_VAR.set(None)
                            q, scale = _FUSED_OPS.rotate_quant_int8(
                                gate.reshape(m, 16384), up.reshape(m, 16384)
                            )
                            st["silu_mul_calls"] += 1
                        else:
                            q, scale = _FUSED_OPS.rotate_quant_int8(x.reshape(m, 16384))
                        st["rotate_quant_calls"] += 1
                        out = ck_cuda._int8_linear_turing_quantized(q, w_contig, scale, ws, bias, out_dt)
                        if out is not None:
                            return out.reshape(*orig_shape[:-1], w_contig.shape[0])

                    # Shared K=6144 ConvRot256 INT8 quant cache + Turing fused GEMM
                    if k == 6144:
                        scope = _SCOPE_VAR.get()
                        use_fast_k6 = st["w4a4_fusion"] == "fused_rotate" and _FUSED_OPS.has_int8_kernels()
                        key = ("i8", use_fast_k6, m)
                        pair = None
                        if scope is not None and scope.matches(x):
                            st["quant_calls"] += 1
                            pair = scope.values.get(key)
                            if pair is not None:
                                st["quant_hits"] += 1
                        if pair is None:
                            if use_fast_k6:
                                pair = _FUSED_OPS.rotate_quant_int8(x.reshape(m, 6144))
                                st["rotate_quant_calls"] += 1
                            else:
                                pair = ck_cuda.quantize_int8_rowwise_convrot64(x.reshape(m, 6144), 256)
                            if scope is not None and scope.matches(x):
                                scope.values[key] = pair
                        q, scale = pair
                        out = ck_cuda._int8_linear_turing_quantized(q, w_contig, scale, ws, bias, out_dt)
                        if out is not None:
                            return out.reshape(*orig_shape[:-1], w_contig.shape[0])

            return _OLD_CK_INT8_LINEAR(
                x, weight, weight_scale, bias=bias, out_dtype=out_dtype,
                convrot=convrot, convrot_groupsize=convrot_groupsize,
                input_act=input_act, input_act_weight=input_act_weight,
                input_act_eps=input_act_eps, residual=residual,
                residual_scale=residual_scale,
            )

        ck_cuda.int8_linear = fused_int8_linear

    @functools.wraps(_OLD_SWIGLU_FWD)
    def fast_swiglu_forward(self, x):
        st = _ACTIVE_STATE_VAR.get()
        kind = _fusion_kind(st, x, (self.gate, self.up, self.down))
        if kind is None:
            return _OLD_SWIGLU_FWD(self, x)
        with _projection_scope(x):
            gate = self.gate(x)
            up = self.up(x)
        can_fuse_down = (
            st["w4a4_fusion"] == "fused_rotate"
            and gate.shape[-1] == 16384
            and _FUSED_OPS.eligible(gate)
            and _FUSED_OPS.eligible(up)
            and gate.shape == up.shape
            and (kind == "w4a4" or _FUSED_OPS.has_int8_kernels())
        )
        if can_fuse_down:
            down_tok = _DOWN_VAR.set(True)
            pend_tok = _PENDING_SWIGLU_VAR.set((gate, up))
            try:
                # Pass gate directly (no 134 MB middle buffer); native lowvram streams self.down.weight
                return self.down(gate)
            finally:
                _PENDING_SWIGLU_VAR.reset(pend_tok)
                _DOWN_VAR.reset(down_tok)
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
            and (st["step"] + st.get("attn_step_offset", 0)) >= st["int8_from"]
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
            if _fusion_kind(st, x, (self.wq, self.wk, self.wv, self.gate)) is not None:
                with _projection_scope(x):
                    return _OLD_ATTN_FWD(self, x, freqs, mask, opts)
            return _OLD_ATTN_FWD(self, x, freqs, mask, opts)

        n = x.shape[1]
        if _fusion_kind(st, x, (self.wq, self.wk, self.wv, self.gate)) is not None:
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
        if (
            st is None
            or st["cache_mode"] == "off"
            or mask is not None
            or timestep_zero_index is not None
            or torch.cuda.is_current_stream_capturing()
        ):
            return _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)

        bi = opts.get("block_index", -1)
        last_bi = opts.get("total_blocks", 28) - 1
        cm = st["cache_mode"]

        if cm in ("skip5", "skip46", "skip_auto"):
            if bi == 0:
                can_skip = (
                    bool(st["skip_steps"])
                    and (cm == "skip_auto" or st["total_steps"] == 8)
                    and st["step"] in st["skip_steps"]
                    and st["prev_full_res"] is not None
                    and st["prev_full_res"].shape == x.shape
                    and st["prev_full_res"].device == x.device
                )
                st["skip_this_step"] = can_skip
                with _pause_malloc_graph():
                    st["x_in"] = x.detach().clone()
                if can_skip:
                    if st["current_branch"] == (0,):
                        st["skipped_steps"].append(st["step"])
                    return x
            if st["skip_this_step"]:
                if bi == last_bi:
                    out = st["x_in"] + st["prev_full_res"]
                    with _pause_malloc_graph():
                        st["x_in"] = None
                    return out
                return x
            out = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
            if bi == last_bi:
                with _pause_malloc_graph():
                    st["prev_full_res"] = (out - st["x_in"]).detach().clone()
                    st["x_in"] = None
            return out

        # Adaptive FirstBlockCache for arbitrary step counts
        if bi == 0:
            out0 = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
            can_check = (
                st["step"] >= 2
                and st["prev_b0_res"] is not None
                and st["prev_tail_res"] is not None
                and st["prev_b0_res"].shape == x.shape
                and st["prev_b0_res"].device == x.device
                and st["step"] < st["total_steps"] - 1
            )
            do_skip = False
            with _pause_malloc_graph():
                b0_res = (out0 - x).detach().clone()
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
                    st["prev_b0_res"] = b0_res
                    st["b0_out"] = out0.detach().clone()
            return out0

        if st["skip_this_step"]:
            if bi == last_bi:
                return x + st["prev_tail_res"]
            return x

        out = _OLD_BLOCK_FWD(self, x, vec, freqs, mask, timestep_zero_index, opts)
        if bi == last_bi:
            with _pause_malloc_graph():
                st["prev_tail_res"] = (out - st["b0_out"]).detach().clone()
                st["b0_out"] = None
        return out

    @functools.wraps(_OLD_TXTFUSION_FWD)
    def fast_txtfusion_forward(self, x, mask=None, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        st = _ACTIVE_STATE_VAR.get()
        if (
            st is None
            or mask is not None
            or self.training
            or not torch.is_inference_mode_enabled()
            or opts.get("patches")
            or opts.get("patches_replace")
            or not x.is_cuda
        ):
            return _OLD_TXTFUSION_FWD(self, x, mask, opts)
        key = (id(self), tuple(x.shape), x.dtype, x.device)
        entries = st["txt_cache"].get(key)
        if entries:
            for cached_in, cached_out in entries:
                if torch.equal(cached_in, x):
                    st["txt_hits"] += 1
                    return cached_out
        out = _OLD_TXTFUSION_FWD(self, x, mask, opts)
        with _pause_malloc_graph():
            bucket = st["txt_cache"].setdefault(key, [])
            if len(bucket) >= 2:
                bucket.pop(0)
            bucket.append((x.detach().clone(), out.detach().clone()))
        return out

    if _OLD_PREFETCH_POP is not None:
        @functools.wraps(_OLD_PREFETCH_POP)
        def fast_prefetch_queue_pop(
            queue,
            device,
            module,
            dtype=None,
            core=None,
            enable_graph=False,
            generator=None,
            malloc_scope=None,
            malloc_close_scope=False,
        ):
            st = _ACTIVE_STATE_VAR.get()
            if (
                st is not None
                and st["skip_this_step"]
                and queue is not None
                and module is not None
                and len(queue) >= 2
            ):
                consumed = queue.pop(0)
                if consumed is not None:
                    offload_stream, prefetch_state = consumed
                    if offload_stream is not None:
                        offload_stream.wait_stream(mm.current_stream(device))
                    prefetched_module, comfy_modules = prefetch_state
                    if comfy_modules is not None:
                        mp.cleanup_prefetched_modules(prefetched_module, comfy_modules)
                queue[0] = None
                if core is not None:
                    core()
                return
            return _OLD_PREFETCH_POP(
                queue,
                device,
                module,
                dtype=dtype,
                core=core,
                enable_graph=enable_graph,
                generator=generator,
                malloc_scope=malloc_scope,
                malloc_close_scope=malloc_close_scope,
            )

        mp.prefetch_queue_pop = fast_prefetch_queue_pop

    kmodel.SwiGLU.forward = fast_swiglu_forward
    kmodel.Attention.forward = fast_attn_forward
    kmodel.SingleStreamBlock.forward = fast_block_forward
    kmodel.TextFusionTransformer.forward = fast_txtfusion_forward
    _INSTALLED = True
    log.info(
        "[Krea2-Fast-SM75] hooks installed (ck_int8=%s, sm75_edge_ops=%s, w4a4_fused=%s, int8_fused=%s)",
        _CK is not None,
        _EDGE_OPS is not None,
        _FUSED_OPS is not None and has_ck_w4a4,
        _FUSED_OPS is not None and _FUSED_OPS.has_int8_kernels() and has_ck_int8,
    )


_ATTN_MAP = {
    "auto": None,
    "off": None,
    "ck_i8_s3": 3,
    "ck_i8_s2": 2,
    "ck_i8_s1": 1,
    "ck_i8_all": 0,
}
_SKIP_MAP = {
    "auto": (),
    "skip_auto": (),
    "off": (),
    "skip5": (5,),
    "skip46": (4, 6),
    "fbc": (),
}


def _resolve_auto_modes(attn_mode: str, cache_mode: str, total_steps: int, batch_size: int):
    if attn_mode == "auto":
        eff_attn = "ck_i8_all" if (0 < total_steps <= 4) else "ck_i8_s2"
    else:
        eff_attn = attn_mode

    if batch_size != 1:
        eff_cache = "off"
        skip_steps = ()
    elif cache_mode in ("auto", "skip_auto"):
        if total_steps >= 8:
            eff_cache = "skip_auto"
            skip_steps = tuple(range(4, total_steps - 1, 2))
        else:
            eff_cache = "off"
            skip_steps = ()
    else:
        eff_cache = cache_mode
        skip_steps = _SKIP_MAP[eff_cache]

    return eff_attn, _ATTN_MAP[eff_attn], eff_cache, skip_steps


class Krea2FastSM75:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "attn_mode": (["auto", "ck_i8_s2", "ck_i8_s3", "ck_i8_all", "ck_i8_s1", "off"], {"default": "auto"}),
                "cache_mode": (["auto", "skip46", "skip5", "fbc", "off"], {"default": "auto"}),
                "w4a4_fusion": (["fused_rotate", "fused_exact", "off"], {"default": "fused_rotate"}),
                "fbc_threshold": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 0.50, "step": 0.01}),
                "int8_min_tokens": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 64}),
            },
            "optional": {
                "cfg_fast": (["auto", "cutoff_50", "full", "off"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/sm75"
    DESCRIPTION = (
        "Accelerates Krea 2 models (W4A4, 4-step Turbo, INT8 ConvRot, and FP16/BF16) on SM75 with "
        "step-hybrid comfy-kitchen INT8 attention, residual step caching for 8/10/12/14+ steps, "
        "CFG-interval acceleration (CFG > 1.0), 0-ULP TextFusion caching, and register-resident SM75 "
        "SwiGLU+ConvRot CUDA kernels."
    )

    def patch(
        self,
        model,
        attn_mode="auto",
        cache_mode="auto",
        w4a4_fusion="fused_rotate",
        fbc_threshold=0.15,
        int8_min_tokens=2048,
        cfg_fast="auto",
    ):
        _ensure_hooks()
        m = model.clone()
        eff_attn, int8_from, eff_cache, skip_steps = _resolve_auto_modes(attn_mode, cache_mode, 8, 1)

        st = {
            "attn_mode": eff_attn,
            "attn_mode_req": attn_mode,
            "int8_from": int8_from,
            "int8_min_tokens": int(int8_min_tokens),
            "cache_mode": eff_cache,
            "cache_mode_req": cache_mode,
            "skip_steps": skip_steps,
            "w4a4_fusion": w4a4_fusion,
            "fbc_threshold": float(fbc_threshold),
            "cfg_fast": cfg_fast,
            "step": -1,
            "total_steps": 0,
            "sigmas_key": None,
            "attn_step_offset": 0,
            "last_t": -1.0,
            "current_branch": (0,),
            "skip_this_step": False,
            "prev_full_res": None,
            "prev_b0_res": None,
            "prev_tail_res": None,
            "x_in": None,
            "b0_out": None,
            "branch_state": {},
            "last_cond_out": None,
            "last_cond_step": -1,
            "saw_uncond": False,
            "uncond_computed": 0,
            "uncond_cutoff": 0,
            "txt_cache": {},
            "txt_hits": 0,
            "skipped_steps": [],
            "drifts": [],
            "int8_attn_calls": 0,
            "fp16_attn_calls": 0,
            "quant_calls": 0,
            "quant_hits": 0,
            "silu_mul_calls": 0,
            "rotate_quant_calls": 0,
        }

        def _clear_tensors():
            with _pause_malloc_graph():
                st["prev_full_res"] = None
                st["prev_b0_res"] = None
                st["prev_tail_res"] = None
                st["x_in"] = None
                st["b0_out"] = None
                st["branch_state"].clear()
                st["last_cond_out"] = None
                st["txt_cache"].clear()

        def _reset(total_steps: int, t_val: float, sigmas_key, attn_step_offset: int):
            _clear_tensors()
            st["step"] = 0
            st["total_steps"] = total_steps
            st["sigmas_key"] = sigmas_key
            st["attn_step_offset"] = attn_step_offset
            st["last_t"] = t_val
            st["current_branch"] = (0,)
            st["skip_this_step"] = False
            st["last_cond_step"] = -1
            st["saw_uncond"] = False
            st["uncond_computed"] = 0
            st["uncond_cutoff"] = 0
            st["txt_hits"] = 0
            st["skipped_steps"] = []
            st["drifts"] = []
            st["int8_attn_calls"] = 0
            st["fp16_attn_calls"] = 0
            st["quant_calls"] = 0
            st["quant_hits"] = 0
            st["silu_mul_calls"] = 0
            st["rotate_quant_calls"] = 0

        def _log_done():
            attn_lbl = (
                f"auto->{st['attn_mode']}" if st["attn_mode_req"] == "auto" else st["attn_mode"]
            )
            cache_lbl = (
                f"auto->{st['cache_mode']}" if st["cache_mode_req"] == "auto" else st["cache_mode"]
            )
            cfg_part = (
                f" cfg=({st['cfg_fast']},uc={st['uncond_computed']},cut={st['uncond_cutoff']})"
                if st["saw_uncond"]
                else ""
            )
            log.info(
                "[Krea2-Fast-SM75] done: attn=%s cache=%s fusion=%s steps=%d skipped=%s "
                "i8=%d fp16=%d qhits=%d/%d silu=%d rot=%d txthits=%d%s",
                attn_lbl, cache_lbl, st["w4a4_fusion"], st["total_steps"],
                st["skipped_steps"], st["int8_attn_calls"], st["fp16_attn_calls"],
                st["quant_hits"], st["quant_calls"], st["silu_mul_calls"], st["rotate_quant_calls"],
                st["txt_hits"], cfg_part,
            )

        def unet_wrapper(apply_model, params):
            t_tensor = params.get("timestep")
            c = params.get("c", {})
            opts = c.get("transformer_options", {})
            x_in = params.get("input")
            batch_size = int(x_in.shape[0]) if x_in is not None else 1
            branch = tuple(opts.get("cond_or_uncond", (0,)))
            is_uncond = (branch == (1,))

            sigmas = opts.get("sample_sigmas")
            if sigmas is not None and len(sigmas) > 1:
                total_steps = int(len(sigmas) - 1)
                s0 = float(sigmas[0].item())
                s_end = float(sigmas[-1].item())
                sigmas_key = (total_steps, round(s0, 5), round(s_end, 5))
                attn_step_offset = 2 if s0 < 0.92 else 0
            else:
                total_steps = 0
                sigmas_key = None
                attn_step_offset = 0
            t_val = float(t_tensor[0].item()) if t_tensor is not None and t_tensor.numel() > 0 else -1.0

            if st["step"] < 0 or t_val > st["last_t"] + 1e-6 or sigmas_key != st["sigmas_key"]:
                _reset(total_steps, t_val, sigmas_key, attn_step_offset)
            elif t_val < st["last_t"] - 1e-6:
                st["step"] += 1
                st["last_t"] = t_val
            # else: same timestep -> second CFG branch (e.g. uncond) of the same step

            if is_uncond:
                st["saw_uncond"] = True

            eff_attn, eff_int8_from, eff_cache, eff_skip = _resolve_auto_modes(
                attn_mode, cache_mode, total_steps, batch_size
            )
            st["attn_mode"] = eff_attn
            st["current_branch"] = branch

            # Late-step CFG-Zero Cutoff (Limited-Interval Guidance):
            # In the second half of denoising (low noise), CFG uncond contributes negligible
            # guidance while doubling compute; returning cond_out skips all 28 blocks + PCIe.
            if (
                is_uncond
                and cfg_fast in ("auto", "cutoff_50")
                and total_steps >= 4
                and st["step"] >= max(2, (total_steps + 1) // 2)
                and st["last_cond_step"] == st["step"]
                and st["last_cond_out"] is not None
                and x_in is not None
                and st["last_cond_out"].shape == x_in.shape
            ):
                st["uncond_cutoff"] += 1
                out = st["last_cond_out"]
                if total_steps and st["step"] == total_steps - 1:
                    _log_done()
                    _clear_tensors()
                return out

            if is_uncond and cfg_fast == "off":
                st["int8_from"] = None
                st["cache_mode"] = "off"
                st["skip_steps"] = ()
            else:
                if is_uncond and cfg_fast in ("auto", "cutoff_50") and eff_int8_from is not None:
                    st["int8_from"] = min(eff_int8_from, 1)
                else:
                    st["int8_from"] = eff_int8_from
                st["cache_mode"] = eff_cache
                st["skip_steps"] = eff_skip

            # Restore per-branch residual cache state
            bstate = st["branch_state"].get(branch)
            if bstate is not None:
                st["prev_full_res"], st["prev_b0_res"], st["prev_tail_res"] = bstate
            else:
                st["prev_full_res"] = None
                st["prev_b0_res"] = None
                st["prev_tail_res"] = None
            st["skip_this_step"] = False

            will_skip_full = (
                st["cache_mode"] in ("skip5", "skip46", "skip_auto")
                and bool(st["skip_steps"])
                and (st["cache_mode"] == "skip_auto" or st["total_steps"] == 8)
                and st["step"] in st["skip_steps"]
                and st["prev_full_res"] is not None
                and not opts.get("patches")
                and not opts.get("patches_replace")
                and batch_size == 1
            )
            old_prefetch = opts.get("prefetch_dynamic_vbars", _SENTINEL)
            if will_skip_full:
                opts["prefetch_dynamic_vbars"] = False

            opts[_ACTIVE_STATE_KEY] = st
            ctx_tok = _ACTIVE_STATE_VAR.set(st)
            dm = getattr(getattr(m, "model", None), "diffusion_model", None)
            old_dg = getattr(dm, "diffusion_graphs", None) if dm is not None else None
            if dm is not None and old_dg:
                dm.diffusion_graphs = False
            try:
                out = apply_model(params["input"], params["timestep"], **c)
            finally:
                if will_skip_full:
                    if old_prefetch is _SENTINEL:
                        opts.pop("prefetch_dynamic_vbars", None)
                    else:
                        opts["prefetch_dynamic_vbars"] = old_prefetch
                if dm is not None and old_dg is not None:
                    dm.diffusion_graphs = old_dg
                _ACTIVE_STATE_VAR.reset(ctx_tok)
                opts.pop(_ACTIVE_STATE_KEY, None)

            # Save per-branch residual cache state
            st["branch_state"][branch] = (st["prev_full_res"], st["prev_b0_res"], st["prev_tail_res"])
            if branch == (0,):
                with _pause_malloc_graph():
                    st["last_cond_out"] = out.detach().clone()
                st["last_cond_step"] = st["step"]
            elif is_uncond:
                st["uncond_computed"] += 1

            if total_steps and st["step"] == total_steps - 1:
                if is_uncond or not st["saw_uncond"]:
                    _log_done()
                    _clear_tensors()
            return out

        m.set_model_unet_function_wrapper(unet_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "Krea2FastSM75": Krea2FastSM75,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2FastSM75": "Krea2 Fast (SM75)",
}
