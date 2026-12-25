"""ComfyUI Manager install hook for ComfyUI-Krea2-Fast-SM75.

Attempts to build the optional SM75 W4A4 fused CUDA library when the required
toolchain is present. If prerequisites are missing, logs instructions and
exits 0 so the node still loads with INT8 attention and step caching enabled.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def expected_lib() -> Path:
    return ROOT / ("fused.dll" if os.name == "nt" else "libfused_sm75.so")


def check_environment() -> tuple[bool, list[str]]:
    issues: list[str] = []
    if os.name != "nt" and sys.platform != "linux":
        issues.append(f"Unsupported OS: {sys.platform} (requires Windows x64 or Linux x86_64)")
    try:
        import torch
        if not torch.cuda.is_available():
            issues.append("CUDA GPU is not available")
        elif torch.cuda.get_device_capability() != (7, 5):
            cap = torch.cuda.get_device_capability()
            issues.append(f"GPU compute capability {cap[0]}.{cap[1]} detected; fused kernels target SM75 (7.5)")
    except ImportError:
        issues.append("PyTorch is not installed in the active Python environment")

    if not shutil.which("nvcc"):
        issues.append("CUDA Toolkit (nvcc) not found on PATH")
    if os.name == "nt" and not shutil.which("cl"):
        issues.append("MSVC compiler (cl.exe) not found; run from an x64 Visual Studio Developer PowerShell")
    return len(issues) == 0, issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect build status and prerequisites without modifying files",
    )
    args = parser.parse_args()

    lib = expected_lib()
    if lib.is_file():
        print(f"[Krea2-Fast-SM75] {lib.name} is already present.")
        return 0

    ok, issues = check_environment()
    if args.check:
        print(f"[Krea2-Fast-SM75] Missing library: {lib.name}")
        if ok:
            print("[Krea2-Fast-SM75] Build prerequisites satisfied.")
        else:
            print("[Krea2-Fast-SM75] Build prerequisites missing:")
            for issue in issues:
                print(f"  - {issue}")
        return 0

    if not ok:
        print("[Krea2-Fast-SM75] Skipping optional fused CUDA build; INT8 attention and step caching remain available.")
        for issue in issues:
            print(f"  - {issue}")
        print("[Krea2-Fast-SM75] Build manually later with: python build.py")
        return 0

    try:
        subprocess.run([sys.executable, str(ROOT / "build.py")], check=True)
    except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
        print(f"[Krea2-Fast-SM75] Automatic build did not complete: {err}")
        print("[Krea2-Fast-SM75] Build manually later with: python build.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
