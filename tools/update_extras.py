"""The parts of an update that `pip install -r requirements.txt` doesn't cover. Run by update.bat
with the app's own Python. Only updates what is already installed - it never adds anything new.

  * comfy-kitchen and gguf, the optional packages behind the app's "Install ..." buttons
  * llama.cpp: source, its Python packages, and llama-quantize / llama-imatrix

PyTorch and Triton are left to install.bat (large, GPU-specific downloads).
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
OPTIONAL_PACKAGES = ("comfy-kitchen", "gguf")


def installed(name: str) -> bool:
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def update_packages() -> bool:
    present = [n for n in OPTIONAL_PACKAGES if installed(n)]
    if not present:
        print("No optional packages installed - nothing to upgrade.", flush=True)
        return True
    print(f"Upgrading: {', '.join(present)}", flush=True)
    return subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", *present]).returncode == 0


def update_llamacpp(app_dir: Path = APP_DIR) -> bool:
    sys.path.insert(0, str(app_dir))
    from quant_gui import llamacpp_backend as lcpp

    ok = True
    for event in lcpp.stream_update_llamacpp(lcpp.default_llamacpp_dir(app_dir)):
        if event.startswith("__FAIL__"):
            ok = False
        elif event != "__OK__":
            print(event, end="" if event.endswith("\n") else "\n", flush=True)
    return ok


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        # build logs can hold characters a Windows console code page can't print
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    packages_ok = update_packages()
    llama_ok = update_llamacpp()
    if not packages_ok:
        print("\nUpgrading the optional packages failed - see above.")
    if not llama_ok:
        print("\nUpdating llama.cpp failed - see above. The rest of the app is updated.")
    return 0 if packages_ok and llama_ok else 1


if __name__ == "__main__":
    sys.exit(main())
