from __future__ import annotations

import importlib.util
import platform
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    for package in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "sentence_transformers"):
        print(f"{package}: {'available' if importlib.util.find_spec(package) else 'missing'}")
    if importlib.util.find_spec("torch"):
        import torch

        print(f"torch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA runtime reported by torch: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
