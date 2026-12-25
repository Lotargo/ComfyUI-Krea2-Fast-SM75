# ComfyUI-Krea2-Fast-SM75

[English](README.md) · **Русский**

**Опциональная нода ускорения (`Krea2 Fast (SM75)`) для графов Krea 2 на NVIDIA Turing (SM75).**

Объединяет три независимых ускорения и не трогает ни штатный ComfyUI, ни [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75):
- **Пошаговый гибрид INT8 attention**: на ранних шагах сохраняет точный FP16 attention (фиксирует композицию), а на остальных переключается на INT8 Hadamard attention из `comfy-kitchen`.
- **Кэширование остатков по шагам**: переиспользует полный 28-блочный residual (`skip46` / `skip5` для 8-шаговых расписаний) или адаптивный FirstBlockCache (`fbc`) для произвольного числа шагов.
- **Опциональный W4A4 CUDA fusion**: общий кэш INT4-квантизации активаций + fused `silu_mul` + warp-уровневый FHT+INT4 `rotate_quant` (`cuda/fused.cu`).

> **Компаньон для ComfyUI-Krea2-SM75:** [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) даёт автоматическое ускорение с полной RGB-идентичностью без добавления нод в граф. Этот репозиторий - отдельная подключаемая нода для максимальной скорости за счёт контролируемой аппроксимации (INT8 attention, кэширование шагов и fused W4A4). Если рядом установлен `ComfyUI-Krea2-SM75`, нода автоматически подхватывает его ядра `edge_ops.py` (norm/RoPE/gate).

[Установка](#установка) · [Использование](#использование) · [Параметры](#параметры) · [Защитные откаты](#защитные-откаты) · [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) · [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab) · [SM75 Quant Studio](https://github.com/Lotargo/sm75-quant-studio)

## Установка

Склонируйте в `ComfyUI/custom_nodes/` (или поставьте через **ComfyUI Manager -> Install via Git URL**):

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75.git
```

### Опционально: сборка CUDA-ядра W4A4 fusion

INT8 attention и кэширование шагов работают сразу из коробки через Python + `comfy-kitchen`. Чтобы включить `w4a4_fusion` (`fused_rotate` / `fused_exact`), соберите `cuda/fused.cu` (нужен CUDA Toolkit `nvcc`; на Windows запускайте из x64 Visual Studio Developer PowerShell с `cl.exe` в `PATH`; CUTLASS и заголовки PyTorch не требуются):

```powershell
cd ComfyUI-Krea2-Fast-SM75
python build.py
```

Сборка создаёт `fused.dll` (Windows) или `libfused_sm75.so` (Linux). Проверить готовность окружения без сборки можно командой `python install.py --check`.

## Использование

Поставьте ноду **Krea2 Fast (SM75)** (категория `model_patches/sm75`) между `Load Diffusion Model` (`UNETLoader`) и загрузчиками LoRA / `KSampler`:

```text
UNETLoader -> Krea2 Fast (SM75) -> [опционально LoRA] -> KSampler / KSamplerAdvanced
```

Нода универсальна и работает с любыми чекпойнтами Krea 2 стандартной архитектуры `SingleStreamDiT` (FP16, FP8, INT8 ConvRot, W4A4 ConvRot). W4A4 fusion включается автоматически только на подходящих слоях `convrot_w4a4`.

## Параметры

- `attn_mode`:
  - `ck_i8_s2` (по умолчанию): точный FP16 attention на шагах 0-1, INT8 attention на остальных шагах.
  - `ck_i8_s3`: точный FP16 на шагах 0-2, INT8 на остальных.
  - `ck_i8_s1`: точный FP16 на шаге 0, INT8 на остальных.
  - `ck_i8_all`: INT8 attention на всех шагах (самый быстрый режим; хорошо подходит для 4-шаговых моделей).
  - `off`: точный FP16 attention на всех шагах.
- `cache_mode`:
  - `skip46` (по умолчанию): переиспользует полный 28-блочный residual на шагах 4 и 6 (только при 8 шагах).
  - `skip5`: переиспользует residual на шаге 5 (только при 8 шагах).
  - `fbc`: адаптивный FirstBlockCache для любого числа шагов (порог задаётся в `fbc_threshold`).
  - `off`: без кэширования шагов (рекомендуется для 4-шаговых расписаний и режима Edit).
- `w4a4_fusion`:
  - `fused_rotate` (по умолчанию): общий кэш INT4-квантизации + fused `silu_mul` + warp FHT+INT4 `rotate_quant` (`9.83 с` сэмплинга на 1 MP, `20.31 с` на 2 MP на RTX 2070 Super Mobile).
  - `fused_exact`: общий кэш INT4-квантизации + fused `silu_mul` без fused FHT rotation.
  - `off`: отключить хуки W4A4 fusion.
- `fbc_threshold` (по умолчанию `0.15`): порог относительного дрейфа для `cache_mode = fbc`.
- `int8_min_tokens` (по умолчанию `2048`): минимальная длина последовательности для включения INT8 attention.

## Защитные откаты

- Автоматически откатывается на точный FP16 attention при наличии маски (режим Edit), длине последовательности ниже `int8_min_tokens`, `batch_size != 1` или подключённых внешних патчах attention.
- Автоматически отключает кэширование шагов при `batch_size != 1` (включая `CFG > 1.0`).
- Фиксированные `skip46` / `skip5` срабатывают только при `total_steps == 8`; для большего числа шагов используйте `fbc`, для 4 шагов - `off`.
- Если библиотека `fused.dll` / `libfused_sm75.so` не собрана или в `comfy-kitchen` нет примитивов W4A4, ветка W4A4 fusion безопасно отключается без падения графа.

## Лицензия

Apache License 2.0. См. [LICENSE](LICENSE).
