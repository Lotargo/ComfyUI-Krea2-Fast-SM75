# ComfyUI-Krea2-Fast-SM75

[English](README.md) · **Русский**

**Опциональная нода ускорения (`Krea2 Fast (SM75)`) и эталонный граф для Krea 2 на NVIDIA Turing (SM75).**

Объединяет пять независимых ускорений и не трогает ни штатный ComfyUI, ни [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75):
- **Пошаговый гибрид INT8 attention (`auto`)**: на ранних шагах сохраняет точный FP16 attention (фиксирует композицию: `ck_i8_s2` для 5+ шагов, `ck_i8_all` для 4-step turbo), а на остальных переключается на INT8 Hadamard attention из `comfy-kitchen`.
- **Обобщённое кэширование шагов с zero-prefetch**: переиспользует полный 28-блочный residual (`range(4, steps - 1, 2)` в режиме `auto` для 8, 10, 12, 14 и 16+ шагов) без холостой PCIe-подкачки весов через `DynamicVRAM` (`comfy-aimdo`) на пропущенных шагах.
- **0-ULP кэш `TextFusion` между шагами**: кэширует текстовый проход `TextFusionTransformer` (`torch.equal`), убирая лишний пересчёт одного и того же промпта на шагах 1..N-1.
- **Ускорение `CFG > 1.0` (`cfg_fast = auto`)**: раздельное состояние для веток `cond` и `uncond` + отсечка лишнего `uncond` во второй половине шагов (CFG-interval cutoff, в 2.4x-2.7x быстрее стока без потери качества).
- **SM75 CUDA fusion для W4A4 и INT8 ConvRot**:
  - **W4A4**: общий кэш INT4-квантизации активаций + регистровое zero-SMEM ядро `SwiGLU + H256 + INT4` (`K=16384`, 0-ULP относительно раздельных `silu_mul + rotate_quant`, без промежуточного буфера 134 MB, минус ~306 MB пиковой VRAM).
  - **INT8 ConvRot**: общий кэш INT8-квантизации + Turing fused INT8 Tensor Core GEMM + регистровые zero-SMEM ядра `H256 + INT8` (`K=6144`) и `SwiGLU + H256 + INT8` (`K=16384`, замена отката `fit=False` на SM75).

> **Связанные репозитории:**
> - [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75): автоматическое 0-ULP ускорение FP16 attention, операций блоков и INT8 ConvRot с полной RGB-идентичностью (без добавления нод). При совместной установке `ComfyUI-Krea2-Fast-SM75` автоматически использует его ядра `edge_ops.py` и 0-ULP FP16 attention на ранних шагах.
> - [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75): нода `INT8 CLIP Fast (SM75)`, ускоряющая ConvRot256 INT8 текстовые/VL энкодеры (например, Qwen3-VL-4B INT8) в 2.5x-3.4x через SM75 W8A16 WMMA.
> - [Strata Forge (релизы SM75 LLM Lab)](https://github.com/Lotargo/sm75-llm-lab/releases): портативный Windows GUI и CLI конвертер (`Strata-Forge-*-win64.zip`, клонировать весь репозиторий не нужно) для самостоятельной конвертации любых чекпойнтов Krea 2 (`W4A4` / `INT8` ConvRot, с опциональным впеканием LoRA в FP32) и текстовых/VL энкодеров `Qwen3-VL` / CLIP в `INT8 ConvRot`. *(Нужен именно релиз **Strata Forge**; **Strata Studio** относится к LLM-движку Strata и для ComfyUI не требуется.)*

[Установка](#установка) · [Эталонный граф](#эталонный-граф) · [Конвертация своих моделей](#конвертация-своих-моделей) · [Бенчмарки](#бенчмарки) · [Параметры](#параметры) · [Защитные откаты](#защитные-откаты)

## Установка

Склонируйте в `ComfyUI/custom_nodes/` (или поставьте через **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75.git
```

Рекомендуемый полный стек SM75 (установите все три в `ComfyUI/custom_nodes/`):
1. [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) (0-ULP FP16 attention + ядра блоков + 0-ULP INT8)
2. `ComfyUI-Krea2-Fast-SM75` (этот репозиторий)
3. [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75) (быстрый SM75 W8A16 текстовый энкодер)

### Сборка CUDA-ядра SM75 fusion (`cuda/fused.cu`)

INT8 attention, кэширование шагов, кэш `TextFusion` и `cfg_fast` работают сразу из коробки через Python + `comfy-kitchen`. Чтобы включить `w4a4_fusion` (`fused_rotate` / `fused_exact` для W4A4 и INT8 ConvRot), соберите `cuda/fused.cu` (нужен CUDA Toolkit `nvcc`; на Windows запускайте из x64 Visual Studio Developer PowerShell с `cl.exe` в `PATH`; CUTLASS и заголовки PyTorch не требуются):

```powershell
cd ComfyUI-Krea2-Fast-SM75
python build.py
```

Сборка создаёт `fused.dll` (Windows) или `libfused_sm75.so` (Linux). Проверить готовность окружения без сборки можно командой `python install.py --check`.

## Эталонный граф

Готовый универсальный граф без привязки к конкретной модели лежит в **[workflows/Krea2_SM75_Master.json](workflows/Krea2_SM75_Master.json)** (только стандартные ноды ComfyUI + `Krea2 Fast (SM75)` + `INT8 CLIP Fast (SM75)`, без сторонних зависимостей).

1. Перетащите `workflows/Krea2_SM75_Master.json` в окно ComfyUI.
2. Выберите свой чекпойнт Krea 2 в `Load Diffusion Model` (`UNETLoader`), свой сконвертированный энкодер Qwen3-VL-4B INT8 в `Load CLIP` (`type = krea2`) и Krea 2 VAE в `Load VAE`.
3. Оставьте сэмплер `euler` + шедулер `simple` (основной каноничный режим Krea 2, совместимый в том числе с edit-LoRA) и `Krea2 Fast (SM75)` в режиме `auto`:
   - **4 шага** (4-step turbo / с запечённой 4-step LoRA): `auto` сам включит `ck_i8_all + off`.
   - **8 шагов**: `auto` сам включит `ck_i8_s2 + skip (4, 6)`.
   - **12 шагов** (оптимальное качество): `auto` сам включит `ck_i8_s2 + skip (4, 6, 8, 10)`.
   - **14 шагов**: `auto` сам включит `ck_i8_s2 + skip (4, 6, 8, 10, 12)`.
   - **CFG > 1.0**: `cfg_fast = auto` автоматически ускоряет `cond` и `uncond` с отсечкой `uncond` во второй половине шагов.
   - **Чистый 0-ULP эталон**: нажмите `Ctrl+B` по ноде `Krea2 Fast (SM75)`, чтобы отключить аппроксимации и оставить побитово точный `ComfyUI-Krea2-SM75`.

## Конвертация своих моделей

> **Важно: сами веса моделей в репозитории не распространяются.** Из уважения к авторам оригинальных чекпойнтов и моделей мы публикуем только код, CUDA-ядра и эталонный граф. Скачайте нужные базовые чекпойнты Krea 2, LoRA, VAE и текстовые/VL энкодеры у их оригинальных авторов, а затем самостоятельно прогоните их через портативный конвертер **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)**.
>
> *Примечание: клонировать весь `sm75-llm-lab` не обязательно - достаточно скачать готовый портативный архив **`Strata-Forge-*-win64.zip`** со страницы [Releases](https://github.com/Lotargo/sm75-llm-lab/releases) (например, [`strata-forge-v0.1.0`](https://github.com/Lotargo/sm75-llm-lab/releases/tag/strata-forge-v0.1.0)). Отдельный релиз **Strata Studio** предназначен для запуска LLM на движке Strata и для ComfyUI не требуется.*

### Вариант A: портативный GUI (`Strata Forge.exe`, проще всего)

1. Скачайте и распакуйте **`Strata-Forge-*-win64.zip`** из [релизов SM75 LLM Lab](https://github.com/Lotargo/sm75-llm-lab/releases), затем запустите **`Strata Forge.exe`**.
2. Перетащите в окно ваш чекпойнт Krea 2 (`BF16`, `FP16`, `FP32`, `FP8` или scaled `FP8`) либо файл энкодера `Qwen3-VL-4B` `.safetensors`. Архитектура и scaled FP8 определяются автоматически.
3. Выберите целевой формат:
   - **`W4A4 ConvRot`** для чекпойнтов Krea 2 (максимальная скорость, ~6.6 GB). При желании выберите 4-step turbo LoRA для впекания в FP32 перед квантованием.
   - **`INT8 ConvRot`** для чекпойнтов Krea 2 (максимальная точность, ~12.5 GB) или для текстового/VL энкодера `Qwen3-VL-4B`.
4. Оставьте **Устройство** в `Авто (CUDA -> CPU)` или `CUDA`, проверьте **План в реальном времени**, нажмите **Конвертировать**, а при желании проверьте готовый файл на вкладке **Проверка**.

### Вариант B: портативная командная строка (`strata-forge.exe`)

Из распакованной папки `Strata Forge` (`strata-forge.exe` сам найдёт локальный Python / окружение ComfyUI с `torch` и `safetensors`):

```powershell
# 1. Конвертация любого чекпойнта Krea 2 (BF16 / FP16 / FP32 / scaled FP8) в W4A4 ConvRot (~6.6 GB)
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-W4A4-ConvRot.safetensors" --safetensors-format w4a4_convrot --device auto

# 2. Или конвертация в INT8 ConvRot (максимальная точность, ~12.5 GB)
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto

# 3. Опционально: впечь 4-step turbo LoRA в FP32 перед квантованием в W4A4
.\strata-forge.exe "path\to\your_krea2.safetensors" "your_krea2-4step-W4A4-ConvRot.safetensors" --safetensors-format w4a4_convrot --bake-lora "path\to\your_4step_lora.safetensors" --lora-strength 1.0 --device auto

# 4. Конвертация текстового/VL энкодера Qwen3-VL-4B (из BF16 или qwen3vl_4b_fp8_scaled) в INT8 ConvRot
.\strata-forge.exe "path\to\qwen3vl_4b_bf16_or_fp8_scaled.safetensors" "qwen3vl_4b-INT8-ConvRot.safetensors" --safetensors-format int8_convrot --device auto

# 5. Опционально: проверить заголовки, выравнивание тензоров и контрольную сумму
.\strata-forge.exe --verify "your_krea2-W4A4-ConvRot.safetensors"
```

*(На Linux или при запуске из исходников вместо портативной сборки используйте `python -m gguf_forge.cli` из [sm75-llm-lab/dense_converter](https://github.com/Lotargo/sm75-llm-lab/blob/main/dense_converter/README.ru.md).)*

Положите полученные файлы в папки моделей ComfyUI:
- `ComfyUI/models/diffusion_models/` <- сконвертированные `*-W4A4-ConvRot.safetensors` / `*-INT8-ConvRot.safetensors` (обычные FP16/BF16 модели Krea 2 тоже работают)
- `ComfyUI/models/text_encoders/` <- `qwen3vl_4b-INT8-ConvRot.safetensors`
- `ComfyUI/models/vae/` <- ваш 16-канальный Krea 2 / Qwen Image VAE (например, `qwen_image_vae.safetensors`)

## Бенчмарки

Замеры на **RTX 2070 Super Mobile (8 GiB VRAM, SM75)**, **ComfyUI 0.50.0** (`DynamicVRAM` / `comfy-aimdo 0.6.2`), **PyTorch 2.13.0+cu130**, **comfy-kitchen 0.2.45**, `896x1152`, `euler` / `simple`, тёплые прогоны со всеми тремя SM75-нодами (`Krea2 Fast` в режиме `auto`, `INT8 CLIP Fast` `~0.49 с`):

| Режим (`896x1152`, `euler` / `simple`) | Что выбрал `auto` | Сэмплинг | VAE | Сэмплинг + VAE |
|---|---|---:|---:|---:|
| **4-step W4A4** (`CFG 1.0`) | `ck_i8_all`, `off` | **`4.66 с`** | `0.65 с` | **`5.31 с`** |
| **8-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6]` | **`7.78 с`** | `0.47 с` | **`8.25 с`** |
| **8-step W4A4** (`CFG 1.5`) | `skip [4, 6]`, `cfg cutoff` | **`12.83 с`** | `0.47 с` | **`13.30 с`** *(против `30.7 с` в стоке)* |
| **12-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10]` | **`10.60 с`** | `0.48 с` | **`11.07 с`** |
| **12-step W4A4** (`CFG 1.5`) | `skip [4, 6, 8, 10]`, `cfg cutoff` | **`17.07 с`** | `0.49 с` | **`17.55 с`** *(против `~46 с` в стоке)* |
| **14-step W4A4** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10, 12]` | **`12.11 с`** | `0.49 с` | **`12.60 с`** |
| **8-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6]` | **`12.59 с`** | `0.51 с` | **`13.09 с`** |
| **12-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10]` | **`17.00 с`** | `0.49 с` | **`17.49 с`** |
| **12-step INT8** (`CFG 1.5`) | `skip [4, 6, 8, 10]`, `cfg cutoff` | **`27.18 с`** | `0.49 с` | **`27.66 с`** *(против `~75 с` в стоке)* |
| **14-step INT8** (`CFG 1.0`) | `ck_i8_s2`, `skip [4, 6, 8, 10, 12]` | **`18.21 с`** | `0.44 с` | **`18.65 с`** |

*Примечание: в ComfyUI Desktop при очень длинных промптах (~500+ токенов) и сохранении PNG в `SaveImage` полное время `Prompt executed` выше примерно на 1.5-2.0 с за счёт большей длины последовательности, сжатия PNG и резерва VRAM под Electron UI.*

## Параметры

- `attn_mode`:
  - `auto` (по умолчанию): `ck_i8_all` при `<= 4` шагах, `ck_i8_s2` при `>= 5` шагах.
  - `ck_i8_s2` / `ck_i8_s3` / `ck_i8_s1`: точный FP16 attention на первых `N` шагах, INT8 attention на остальных.
  - `ck_i8_all`: INT8 attention на всех шагах.
  - `off`: точный FP16 attention на всех шагах.
- `cache_mode`:
  - `auto` (по умолчанию): `off` при `<= 7` шагах; чередующийся `skip_auto` (`range(4, steps - 1, 2)`) с zero-prefetch при `>= 8` шагах.
  - `skip46` / `skip5`: фиксированные 8-шаговые расписания пропусков.
  - `fbc`: адаптивный FirstBlockCache (порог `fbc_threshold`), также с прерыванием префетча `DynamicVRAM` на пропущенных блоках.
  - `off`: отключить кэширование шагов (рекомендуется для режима Edit).
- `w4a4_fusion`:
  - `fused_rotate` (по умолчанию): работает и на `convrot_w4a4`, и на `convrot_int8`. Общий кэш квантизации + регистровое zero-SMEM ядро `SwiGLU+H256` (`K=16384`, плюс `K=6144` для INT8).
  - `fused_exact`: общий кэш квантизации + fused `silu_mul` + Turing fused INT8 GEMM без fused FHT rotation.
  - `off`: отключить хуки W4A4/INT8 fusion.
- `fbc_threshold` (по умолчанию `0.15`): порог относительного дрейфа для `cache_mode = fbc`.
- `int8_min_tokens` (по умолчанию `2048`): минимальная длина последовательности для включения INT8 attention.
- `cfg_fast` (опционально, по умолчанию `auto`):
  - `auto` / `cutoff_50`: ускорение обеих веток `cond`/`uncond` с отсечкой `uncond` во второй половине шагов (`0.05 ms`).
  - `full`: ускорение обеих веток `cond`/`uncond` на всём расписании без отсечки во второй половине.
  - `off`: отключить специфическое ускорение `uncond` при `CFG > 1.0`.

## Защитные откаты

- Автоматически откатывается на точный FP16 attention при наличии маски (режим Edit), длине последовательности ниже `int8_min_tokens`, `batch_size != 1` или внешних патчах attention.
- Совместимо с ComfyUI `DynamicVRAM` (`comfy-aimdo` `malloc_graph_scope` + `prefetch_queue_pop`) и последующими загрузчиками LoRA (слои с LoRA-патчами безопасно идут по штатному пути ComfyUI).
- Если библиотека `fused.dll` / `libfused_sm75.so` не собрана или в `comfy-kitchen` нет примитивов W4A4/INT8, хуки fusion безопасно отключаются без падения графа.

## Лицензия

Apache License 2.0. См. [LICENSE](LICENSE).
