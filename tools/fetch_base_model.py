"""
tools/fetch_base_model.py

Download the fine-tuning backbone into models/ so it can be packaged: the
team's pretrained Doppler SSL encoder (core/ssl_encoder.py), saved as
models/doppler_ssl_encoder/ byte for byte as the web version publishes it.

Without this, the Train tab downloads it (45 MB) the first time a student
trains. That is exactly the thing that fails on a locked-down classroom
network, and it is invisible until the moment someone tries to train. Running
this before a build puts the encoder inside the executable, and the app then
trains with no network at all.

    python tools/fetch_base_model.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    from core import ssl_encoder as SE
    dest = ROOT / "models" / SE.FOLDER
    print(f"downloading the Doppler SSL encoder -> {dest}")
    SE.download_encoder(lambda d, t: print(f"\r  {d / 1e6:.0f} / {t / 1e6:.0f} MB", end="", flush=True), dest=str(dest))
    print(f"\ndone: {dest}")


if __name__ == "__main__":
    main()
