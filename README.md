# ComfyUI-Krea2-Fast-SM75

**English** · [Русский](README.ru.md)

**Opt-in per-model accelerator node (`Krea2 Fast (SM75)`) for Krea 2 workflows on NVIDIA Turing (SM75).**

Combines three composable speedups while keeping stock ComfyUI and [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) untouched:
- **Step-hybrid INT8 attention**: keeps exact FP16 attention on early steps to lock composition, then switches to `comfy-kitchen` INT8 Hadamard attention.
- **Residual step caching**: reuses full 28-block residuals (`skip46` / `skip5` on 8-step schedules) or adaptive FirstBlockCache (`fbc`) for arbitrary step counts.
- **Optional W4A4 CUDA fusion**: shared INT4 activation quantization cache + fused `silu_mul` + warp-level 16384-wide FHT+INT4 `rotate_quant` (`cuda/fused.cu`).

> **Companion to ComfyUI-Krea2-SM75:** [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) provides automatic, RGB-identical FP16 acceleration with no graph node. This repository is a separate opt-in node for users who want higher throughput via controlled approximation (INT8 attention, step caching, and fused W4A4 rotation). If `ComfyUI-Krea2-SM75` is installed alongside it, this node automatically reuses its `edge_ops.py` norm/RoPE/gate kernels.

[Install](#install) · [Usage](#usage) · [Controls](#controls) · [Safety fallbacks](#safety-fallbacks) · [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) · [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab) · [SM75 Quant Studio](https://github.com/Lotargo/sm75-quant-studio)

## Install

Clone into `ComfyUI/custom_nodes/` (or install via **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75.git
```

### Optional: build the W4A4 fused CUDA kernel

INT8 attention and residual step caching work out of the box with pure Python + `comfy-kitchen`. To enable `w4a4_fusion` (`fused_rotate` / `fused_exact`), compile `cuda/fused.cu` (requires CUDA Toolkit `nvcc`; on Windows, run from an x64 Visual Studio Developer PowerShell with `cl.exe` on `PATH`; no CUTLASS or PyTorch C++ headers needed):

```powershell
cd ComfyUI-Krea2-Fast-SM75
python build.py
```

This writes `fused.dll` on Windows or `libfused_sm75.so` on Linux. You can verify prerequisites without building via `python install.py --check`.

## Usage

Drop **Krea2 Fast (SM75)** (category `model_patches/sm75`) between `Load Diffusion Model` (`UNETLoader`) and downstream LoRA loaders / `KSampler`:

```text
UNETLoader -> Krea2 Fast (SM75) -> [optional LoRA loaders] -> KSampler / KSamplerAdvanced
```

The node works with any Krea 2 checkpoint matching the standard `SingleStreamDiT` layout (including FP16, FP8, INT8 ConvRot, and W4A4 ConvRot weights). W4A4 fusion activates automatically only on eligible `convrot_w4a4` linear layers.

## Controls

- `attn_mode`:
  - `ck_i8_s2` (default): exact FP16 attention on steps 0-1, `comfy-kitchen` INT8 attention on remaining steps.
  - `ck_i8_s3`: exact FP16 on steps 0-2, INT8 on remaining steps.
  - `ck_i8_s1`: exact FP16 on step 0, INT8 on remaining steps.
  - `ck_i8_all`: INT8 attention on all steps (fastest; good for 4-step distilled schedules).
  - `off`: exact FP16 attention on all steps.
- `cache_mode`:
  - `skip46` (default): reuses full 28-block residual on steps 4 and 6 (8-step schedules only).
  - `skip5`: reuses full residual on step 5 (8-step schedules only).
  - `fbc`: adaptive FirstBlockCache for arbitrary step counts (controlled by `fbc_threshold`).
  - `off`: disable step caching (recommended for 4-step schedules and Edit mode).
- `w4a4_fusion`:
  - `fused_rotate` (default): shared INT4 quant cache + fused `silu_mul` + warp-level FHT+INT4 `rotate_quant` (`9.83 s` sampling at 1 MP, `20.31 s` at 2 MP on RTX 2070 Super Mobile).
  - `fused_exact`: shared INT4 quant cache + fused `silu_mul` without the fused FHT rotation path.
  - `off`: disable W4A4 fusion hooks.
- `fbc_threshold` (default `0.15`): relative drift threshold for `cache_mode = fbc`.
- `int8_min_tokens` (default `2048`): minimum sequence length required to dispatch INT8 attention.

## Safety fallbacks

- Automatically falls back to exact FP16 attention whenever an attention `mask` is present (Edit mode), sequence length is below `int8_min_tokens`, `batch_size != 1`, or external attention patches are attached.
- Automatically disables step caching when `batch_size != 1` (including `CFG > 1.0`).
- Fixed `skip46` / `skip5` schedules apply only when `total_steps == 8`; use `fbc` for longer schedules or `off` for 4-step schedules.
- If `fused.dll` / `libfused_sm75.so` is not built or `comfy-kitchen` lacks W4A4 primitives, W4A4 fusion stays cleanly disabled without breaking the graph.

## License

Apache License 2.0. See [LICENSE](LICENSE).
