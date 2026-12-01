"""
core/ssl_encoder.py

The team's pretrained Doppler SSL encoder: a ResNet-18 trained without labels
(SimCLR) on SensDS recordings, the backbone the Train tab fine-tunes with the
team's package (radar_gesture/, unchanged).

The package's encoder/ folder (config.json, preprocessor_config.json,
model.safetensors, 45 MB) is published, unchanged, with the web version of
SensDS. The first time the Train tab needs it, it is downloaded from there,
each file checked against the manifest (size and SHA-256), and saved as

    ~/SensDSv2_data/models/doppler_ssl_encoder/

A packaged app can carry the same folder as models/doppler_ssl_encoder
(main.spec bundles models/), and then nothing is downloaded.
"""

import hashlib
import json
import os
import shutil
import ssl
import sys
import tempfile
import urllib.request

ENCODER_URL = "https://michaeladeleke2.github.io/sensds-web/assets/models/doppler_ssl_encoder/"
FOLDER = "doppler_ssl_encoder"
MODELS_ROOT = os.path.join(os.path.expanduser("~"), "SensDSv2_data", "models")
ENCODER_DIR = os.path.join(MODELS_ROOT, FOLDER)
_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def _bundled_dir() -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "models", FOLDER)


def _complete(folder: str) -> bool:
    return all(os.path.isfile(os.path.join(folder, f)) for f in _FILES)


def find_encoder() -> str | None:
    """The encoder folder if it is already here (bundled or downloaded)."""
    for folder in (_bundled_dir(), ENCODER_DIR):
        if _complete(folder):
            return folder
    return None


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get(url: str, progress=None, total: int = 0, timeout=60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout, context=_context()) as r:
        chunks, done = [], 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            chunks.append(b)
            done += len(b)
            if progress and total:
                progress(done, total)
        return b"".join(chunks)


def download_encoder(progress=None, base_url: str = ENCODER_URL, dest: str = ENCODER_DIR) -> str:
    """
    Download, check and save the encoder; returns its folder. The files are
    saved byte for byte as published. progress(done_bytes, total_bytes).
    """
    manifest = json.loads(_get(base_url + "manifest.json"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".encoder-", dir=os.path.dirname(dest))
    try:
        for f in manifest["files"]:
            data = _get(base_url + f["file"], progress, int(f["bytes"]))
            if len(data) != f["bytes"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
                raise RuntimeError(f"The encoder download was damaged ({f['file']}). Try again.")
            with open(os.path.join(tmp, f["file"]), "wb") as out:
                out.write(data)
        with open(os.path.join(tmp, "manifest.json"), "w") as out:
            json.dump(manifest, out, indent=2)
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        os.replace(tmp, dest)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest
