# ComfyUI-Krea2-Fast-SM75

**English** · [Русский](README.ru.md)

**Opt-in per-model accelerator node (`Krea2 Fast (SM75)`) and reference workflow for Krea 2 on NVIDIA Turing (SM75).**

Combines five composable speedups while keeping stock ComfyUI and [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) untouched:
- **Step-hybrid INT8 attention (`auto`)**: keeps exact FP16 attention on early steps to lock composition (`ck_i8_s2` for 5+ steps, `ck_i8_all` for 4-step turbo), then switches to `comfy-kitchen` INT8 Hadamard attention.
- **Generalized residual step caching with zero-prefetch skips**: reuses full 28-block residuals (`range(4, steps - 1, 2)` in `auto` mode for 8, 10, 12, 14, and 16+ steps) without triggering `DynamicVRAM` (`comfy-aimdo`) PCIe weight prefetch on skipped steps.
- **0-ULP `TextFusion` step cache**: caches the prompt-only `TextFusionTransformer` pass across steps (`torch.equal` verified), avoiding redundant recomputation on steps 1..N-1.
- **CFG > 1.0 acceleration (`cfg_fast = auto`)**: per-branch `cond`/`uncond` step state + late-step CFG-interval cutoff (full CFG during the first half of denoising where composition and negative prompts matter, `0.05 ms` cutoff in the second half; 2.4x-2.7x faster than stock).
- **W4A4 and INT8 ConvRot SM75 CUDA fusion**:
  - **W4A4**: shared INT4 activation quantization cache + zero-SMEM register-resident fused `SwiGLU + H256 + INT4` (`K=16384`, 0-ULP vs unfused `silu_mul + rotate_quant`, eliminating the 134 MB intermediate tensor and reducing peak VRAM by ~306 MB).
  - **INT8 ConvRot**: shared INT8 activation quantization cache + Turing fused INT8 Tensor Core GEMM + zero-SMEM register-resident `H256 + INT8` (`K=6144`) and fused `SwiGLU + H256 + INT8` (`K=16384`, replacing the SM75 `fit=False` fallback).

> **Companion ecosystem:**
> - [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75): automatic, 0-ULP RGB-identical FP16 attention, block ops, and INT8 ConvRot specialization (no graph node). When installed alongside `ComfyUI-Krea2-Fast-SM75`, this node automatically reuses its `edge_ops.py` norm/RoPE/gate kernels and 0-ULP FP16 attention on early steps.
> - [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75): opt-in `INT8 CLIP Fast (SM75)` node accelerating ConvRot256 INT8 text/VL encoders (e.g. Qwen3-VL-4B INT8) by 2.5x-3.4x via SM75 W8A16 WMMA.
> - [Strata Forge (SM75 LLM Lab Releases)](https://github.com/Lotargo/sm75-llm-lab/releases): portable Windows GUI & CLI converter (`Strata-Forge-*-win64.zip`, no need to clone the whole repository) for preparing your own `W4A4` / `INT8` ConvRot diffusion checkpoints (with optional FP32 LoRA baking) and `INT8` ConvRot Qwen3-VL / CLIP text encoders. *(Download the **Strata Forge** release; **Strata Studio** is for Strata LLM serving and is not needed for ComfyUI.)*

[Install](#install) · [Reference workflow](#reference-workflow) · [Converting your own models](#converting-your-own-models) · [Benchmarks](#benchmarks) · [Controls](#controls) · [Safety fallbacks](#safety-fallbacks)

## Install

Clone into `ComfyUI/custom_nodes/` (or install via **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75.git
```

Recommended full SM75 stack (install all three in `ComfyUI/custom_nodes/`):
1. [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) (0-ULP FP16 attention + block kernels + 0-ULP INT8)
2. `ComfyUI-Krea2-Fast-SM75` (this repository)
3. [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75) (fast SM75 W8A16 text encoder)

### Build the fused SM75 CUDA kernel (`cuda/fused.cu`)

INT8 attention, step caching, `TextFusion` caching, and `cfg_fast` work out of the box with pure Python + `comfy-kitchen`. To enable `w4a4_fusion` (`fused_rotate` / `fused_exact` for both W4A4 and INT8 ConvRot), compile `cuda/fused.cu` (requires CUDA Toolkit `nvcc`; on Windows, run from an x64 Visual Studio Developer PowerShell with `cl.exe` on `PATH`; no CUTLASS or PyTorch C++ headers needed):

```powershell
cd ComfyUI-Krea2-Fast-SM75
python build.py
```

This writes `fused.dll` on Windows or `libfused_sm75.so` on Linux. Verify prerequisites without building via `python install.py --check`.

## Reference workflow

A ready-to-import, model-agnostic workflow is included at **[workflows/Krea2_SM75_Master.json](workflows/Krea2_SM75_Master.json)** (standard ComfyUI nodes + `Krea2 Fast (SM75)` + `INT8 CLIP Fast (SM75)`, no third-party UI/LoRA pack dependencies).

1. Drag and drop `workflows/Krea2_SM75_Master.json` into ComfyUI.
2. Select your own Krea 2 diffusion checkpoint in `Load Diffusion Model` (`UNETLoader`), your converted Qwen3-VL-4B INT8 encoder in `Load CLIP` (`type = krea2`), and your Krea 2 VAE in `Load VAE`.
3. Keep `euler` + `simple` (the canonical Krea 2 sampler/scheduler; works cleanly with edit LoRAs too) and leave `Krea2 Fast (SM75)` in `auto` mode:
   - **4 steps** (4-step distilled / LoRA-baked W4A4): `auto` selects `ck_i8_all + off`.
   - **8 steps**: `auto` selects `ck_i8_s2 + skip (4, 6)`.
   - **12 steps** (optimal quality): `auto` selects `ck_i8_s2 + skip (4, 6, 8, 10)`.
   - **14 steps**: `auto` selects `ck_i8_s2 + skip (4, 6, 8, 10, 12)`.
   - **CFG > 1.0**: `cfg_fast = auto` automatically accelerates both `cond` and `uncond` with late-step cutoff.
   - **Pure 0-ULP reference**: press `Ctrl+B` on `Krea2 Fast (SM75)` to bypass approximations and fall back to exact `ComfyUI-Krea2-SM75`.

## Converting your own models

> **Important: no model weights are distributed in this repository.** To respect original checkpoint and model authors, we ship only code, CUDA kernels, and the reference workflow JSON. Download base diffusion checkpoints, LoRAs, VAEs, and text/VL encoders directly from their original authors or official releases, then convert them locally into native `W4A4` or `INT8` ConvRot safetensors using **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)**.
>
> *Note: you do not need to clone `sm75-llm-lab` - just download the portable **`Strata-Forge-*-win64.zip`** archive from [Releases](https://github.com/Lotargo/sm75-llm-lab/releases) (for example [`strata-forge-v0.1.0`](https://github.com/Lotargo/sm75-llm-lab/releases/tag/strata-forge-v0.1.0)). The separate **Strata Studio** release is for running LLMs on the Strata engine and is not needed for ComfyUI.*

### Option A: Portable Desktop GUI (`Strata Forge.exe`, recommended)

1. Download and extract **`Strata-Forge-*-win64.zip`** from [SM75 LLM Lab Releases](https://github.com/Lotargo/sm75-llm-lab/releases), then launch **`Strata Forge.exe`**.
2. Drag and drop your Krea 2 checkpoint (`BF16`, `FP16`, `FP32`, `FP8`, or scaled `FP8`) or `Qwen3-VL-4B` text/VL encoder `.safetensors` onto the window. Architecture and scaled FP8 metadata are auto-detected.
3. Choose the target format:
   - **`W4A4 ConvRot`** for Krea 2 diffusion checkpoints (fastest, ~6.6 GB). Optionally select a 4-step turbo/distillation LoRA to bake in FP32 before quantization.
   - **`INT8 ConvRot`** for Krea 2 diffusion checkpoints (highest fidelity, ~12.5 GB) or for the `Qwen3-VL-4B` text/VL encoder.
4. Set **Device** to `Auto (CUDA -> CPU)` or `CUDA`, check **Live plan**, click **Convert**, and optionally validate the output in the **Verify** tab.

### Option B: Portable CLI (`strata-forge.exe`)

From the extracted `Strata Forge` folder (`strata-forge.exe` automatically uses your local ComfyUI/Python environment with `torch` and `safetensors`):

```powershell
# 1. Convert any Krea 2 checkpoint (BF16 / FP16 / FP32 / scaled FP8) to W4A4 ConvRot (~6.6 GB)
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-W4A4-ConvRot.safetensors" --safetensors-format w4a4_convrot --device auto

# 2. Or convert to INT8 ConvRot (highest fidelity, ~12.5 GB)
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto

# 3. Optional: bake a 4-step turbo/distillation LoRA in FP32 before quantizing to W4A4
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-4step-W4A4-ConvRot.safetensors" --safetensors-format w4a4_convrot --bake-lora "path\to\your_4step_lora.safetensors" --lora-strength 1.0 --device auto

# 4. Convert the Qwen3-VL-4B text/VL encoder (BF16 or qwen3vl_4b_fp8_scaled) to INT8 ConvRot
.\strata-forge.exe "path\to\qwen3vl_4b_bf16_or_fp8_scaled.safetensors" "qwen3vl_4b-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto

# 5. Optional: verify the converted file headers, tensor alignment, and checksum
.\strata-forge.exe --verify "your_krea2-W4A4-ConvRot.safetensors"
```

*(On Linux or when running from source instead of the portable bundle, use `python -m gguf_forge.cli` from [sm75-llm-lab/dense_converter](https://github.com/Lotargo/sm75-llm-lab/tree/main/dense_converter).)*

Place the resulting files into your ComfyUI model directories:
- `ComfyUI/models/diffusion_models/` <- your converted `*-W4A4-ConvRot.safetensors` / `*-INT8-ConvRot.safetensors` (standard FP16/BF16 Krea 2 checkpoints also work directly)
- `ComfyUI/models/text_encoders/` <- `qwen3vl_4b-INT8-ConvRot.safetensors`
- `ComfyUI/models/vae/` <- your Krea 2 / Qwen Image 16-channel VAE (e.g. `qwen_image_vae.safetensors`)

## Benchmarks

Measured on **RTX 2070 Super Mobile (8 GiB VRAM, SM75)**, **ComfyUI 0.50.0** (`DynamicVRAM` / `comfy-aimdo 0.6.2`), **PyTorch 2.13.0+cu130**, **comfy-kitchen 0.2.45**, `896x1152`, `euler` / `simple`, warm runs with all three SM75 nodes active (`Krea2 Fast` in `auto` mode, `INT8 CLIP Fast` `~0.49 s`):

| Mode (`896x1152`, `euler` / `simple`) | `auto` schedule | Sampling | VAE | Sampling + VAE |
|---|---|---:|---:|---:|
| **4-step W4A4** (`CFG 1.0`) | `ck_i8_all`, `off` | **`4.66 s`** | `0.65 s` | **`5.31 s`** |
| **8-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6]` | **`7.78 s`** | `0.47 s` | **`8.25 s`** |
| **8-step W4A4** (`CFG 1.5`) | `skip [4, 6]`, `cfg cutoff` | **`12.83 s`** | `0.47 s` | **`13.30 s`** *(vs `30.7 s` stock)* |
| **12-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10]` | **`10.60 s`** | `0.48 s` | **`11.07 s`** |
| **12-step W4A4** (`CFG 1.5`) | `skip [4, 6, 8, 10]`, `cfg cutoff` | **`17.07 s`** | `0.49 s` | **`17.55 s`** *(vs `~46 s` stock)* |
| **14-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10, 12]` | **`12.11 s`** | `0.49 s` | **`12.60 s`** |
| **8-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6]` | **`12.59 s`** | `0.51 s` | **`13.09 s`** |
| **12-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10]` | **`17.00 s`** | `0.49 s` | **`17.49 s`** |
| **12-step INT8** (`CFG 1.5`) | `skip [4, 6, 8, 10]`, `cfg cutoff` | **`27.18 s`** | `0.49 s` | **`27.66 s`** *(vs `~75 s` stock)* |
| **14-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10, 12]` | **`18.21 s`** | `0.44 s` | **`18.65 s`** |

*Note: On ComfyUI Desktop with long prompts (~500+ tokens) and `SaveImage` PNG encoding, end-to-end `Prompt executed` time adds ~1.5-2.0 s for longer attention sequence length, PNG compression, and Electron GUI VRAM headroom.*

## Controls

- `attn_mode`:
  - `auto` (default): `ck_i8_all` for `<= 4` steps, `ck_i8_s2` for `>= 5` steps.
  - `ck_i8_s2` / `ck_i8_s3` / `ck_i8_s1`: exact FP16 attention on steps `0..N-1`, `comfy-kitchen` INT8 attention on remaining steps.
  - `ck_i8_all`: INT8 attention on all steps.
  - `off`: exact FP16 attention on all steps.
- `cache_mode`:
  - `auto` (default): `off` for `<= 7` steps; alternating `skip_auto` (`range(4, steps - 1, 2)`) with zero-prefetch for `>= 8` steps.
  - `skip46` / `skip5`: fixed 8-step residual skip schedules.
  - `fbc`: adaptive FirstBlockCache (controlled by `fbc_threshold`), also with `DynamicVRAM` prefetch abort on skipped blocks.
  - `off`: disable step caching (recommended for Edit mode).
- `w4a4_fusion`:
  - `fused_rotate` (default): applies to both `convrot_w4a4` and `convrot_int8` layers. Shared quant cache + zero-SMEM register-resident fused `SwiGLU+H256` (`K=16384`, plus `K=6144` for INT8).
  - `fused_exact`: shared quant cache + fused `silu_mul` + Turing fused INT8 GEMM without fused FHT rotation.
  - `off`: disable W4A4/INT8 fusion hooks.
- `fbc_threshold` (default `0.15`): relative drift threshold for `cache_mode = fbc`.
- `int8_min_tokens` (default `2048`): minimum sequence length required to dispatch INT8 attention.
- `cfg_fast` (optional, default `auto`):
  - `auto` / `cutoff_50`: per-branch `cond`/`uncond` acceleration with late-step CFG-interval cutoff (second half of steps skips `uncond` in `0.05 ms`).
  - `full`: per-branch `cond`/`uncond` acceleration across the entire schedule without late-step cutoff.
  - `off`: disable CFG-specific uncond acceleration.

## Safety fallbacks

- Automatically falls back to exact FP16 attention whenever an attention `mask` is present (Edit mode), sequence length is below `int8_min_tokens`, `batch_size != 1`, or external attention patches are attached.
- Compatible with ComfyUI `DynamicVRAM` (`comfy-aimdo` `malloc_graph_scope` + `prefetch_queue_pop`) and downstream LoRA loaders (LoRA-patched linear layers automatically fall back to native ComfyUI).
- If `fused.dll` / `libfused_sm75.so` is not built or `comfy-kitchen` lacks W4A4/INT8 primitives, fusion hooks stay cleanly disabled without breaking the graph.

## License

Apache License 2.0. See [LICENSE](LICENSE).
