"""
The Train tab's backbone: the team's Doppler SSL package (radar_gesture/,
unchanged) and its pretrained encoder (core/ssl_encoder.py), and the model
folders it makes, loaded by the Test and VEX AIM tabs (core/gesture_models.py).

Run:  python -m pytest tests/test_doppler_ssl.py -v
"""

import functools
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PyQt6 import QtWidgets

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

# radar_gesture 1.0.0 as the team gave it (doppler_ssl_package/radar_gesture/)
PACKAGE_SHA256 = {
    "__init__.py": "cbd511d8b690c3e5969acb5a383960dc3f387d0221b833ef8db11217332a1248",
    "data.py": "6c9f72262cb4e71713fba0d1b3d70e189d5364d0433ac45fbd7343d8c354ede2",
    "infer.py": "ad0b5303d0b2c8348e1987161e8ad76f53adeca56dbd09fc894dfbf337793459",
    "model.py": "402ee4125fbacbe37cd3fab73498a1e3483ee047a4e1c3f55a99ca9950cc61e8",
    "preprocess.py": "f40b7be030ae75090756b49e51ca2fefdf38e5132ff878ec741912f9f89cfbab",
    "train.py": "f1986408edefaf864c5b58f26217e7c2dc91ee0dc165b0fe3d8086ff6170b7ad",
}


def test_the_package_is_unchanged():
    folder = ROOT / "radar_gesture"
    got = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.py")}
    assert got == PACKAGE_SHA256


def _serve(directory):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def test_the_encoder_downloads_byte_for_byte_and_damage_is_refused():
    from core import ssl_encoder as SE
    tmp = Path(tempfile.mkdtemp())
    site = tmp / "site"
    site.mkdir()
    files = {"config.json": b'{"backbone": "resnet18"}', "preprocessor_config.json": b'{"max_speed": 4.112}',
             "model.safetensors": bytes(range(256)) * 40}
    for name, data in files.items():
        (site / name).write_bytes(data)
    (site / "manifest.json").write_text(json.dumps({"id": "t", "files": [
        {"file": n, "bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()} for n, d in files.items()]}))
    server, url = _serve(site)
    try:
        dest = tmp / "models" / "doppler_ssl_encoder"
        seen = []
        assert SE.download_encoder(lambda d, t: seen.append((d, t)), base_url=url, dest=str(dest)) == str(dest)
        for name, data in files.items():
            assert (dest / name).read_bytes() == data
        assert seen
        (site / "model.safetensors").write_bytes(b"x" * 10)
        try:
            SE.download_encoder(base_url=url, dest=str(dest))
            raise AssertionError("a damaged download was accepted")
        except RuntimeError as e:
            assert "damaged" in str(e)
        assert (dest / "model.safetensors").read_bytes() == files["model.safetensors"], "nothing replaced"
    finally:
        server.shutdown()


def _tiny_encoder(folder: Path):
    """An encoder folder in the package's layout: a ResNet-18 backbone, net.* only."""
    import torch
    from safetensors.torch import save_file
    from radar_gesture import GestureModel
    torch.manual_seed(0)
    m = GestureModel()
    folder.mkdir(parents=True)
    save_file({f"net.{k}": v.contiguous() for k, v in m.net.state_dict().items()},
              str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps({"backbone": "resnet18"}))
    (folder / "preprocessor_config.json").write_text(json.dumps({"input": "raw or rdm", "max_speed": 4.112}))


def _recordings(root: Path):
    """Two students, three gestures, raw cubes (frames, antennas, chirps, samples)."""
    rng = np.random.default_rng(1)
    for student in ("Ana", "Ben"):
        for g, gesture in enumerate(("idle", "push", "swipe_left")):
            d = root / student / gesture
            d.mkdir(parents=True)
            for i in range(4):
                cube = rng.normal(size=(12, 3, 32, 64)).astype(np.float32) * 0.01
                cube[:, :, :, 5 + 3 * g] += 0.2 * np.sin(np.arange(32) * (g + 1) * 0.4)[None, None, :]
                np.save(d / f"sample_{i:03d}_raw.npy", cube)
                np.save(d / f"sample_{i:03d}.npy", np.zeros((12, 4)))
                (d / f"sample_{i:03d}.png").write_bytes(b"png")
            (d / "capture_info.json").write_text(json.dumps({"chirp_repetition_time_s": 0.0003}))


def test_the_train_tab_runs_the_package_and_the_test_tab_loads_its_model(monkeypatch):
    import radar_gesture
    import ui.train_tab as TT
    from core import gesture_models as GM
    from core import ssl_encoder as SE

    tmp = Path(tempfile.mkdtemp())
    enc = tmp / "encoder"
    _tiny_encoder(enc)
    data = tmp / "data"
    _recordings(data)
    monkeypatch.setattr(TT, "DATA_ROOT", str(data))
    monkeypatch.setattr(SE, "find_encoder", lambda: str(enc))
    counts, students = TT.scan_raw_dataset()
    assert counts == {"idle": 8, "push": 8, "swipe_left": 8} and students == ["Ana", "Ben"]

    # The real finetune(), its defaults untouched except a short run
    calls = []
    real = radar_gesture.finetune

    def short(ds, **kw):
        calls.append((ds, kw))
        return real(ds, steps=2, **kw)
    monkeypatch.setattr(radar_gesture, "finetune", short)

    out = tmp / "models" / "Ana_Ben_v1"
    w = TT.TrainWorker(student_filter=None, val_subjects=1, output_dir=str(out))
    logs, steps, done, errors = [], [], [], []
    w.log.connect(logs.append)
    w.step_done.connect(lambda *a: steps.append(a))
    w.finished.connect(done.append)
    w.error.connect(errors.append)
    w.run()
    assert not errors, errors
    assert done == [str(out)]
    ds, kw = calls[0]
    assert ds.class_names == ["idle", "push", "swipe_left"] and len(ds) == 24
    assert ds.prep == {"input": "raw", "max_speed": 4.112380411522634, "antenna": 0, "rdm_scale": "db"}
    assert kw["encoder"] == str(enc) and kw["out"] == str(out)
    held = np.asarray(kw["holdout"])
    assert held.sum() == 12, "one of the two students is held out"
    assert any(l.strip().startswith("Held-out accuracy") for l in logs)
    assert {s[0] for s in steps} == {"check", "final"}

    # The saved folder is the package's; the Test tab loads it with the package
    assert GM.is_ssl_model(str(out))
    model, id2label, classes = GM.load_ssl(str(out))
    assert classes == ["idle", "push", "swipe_left"] and GM.is_ssl(model)
    frames = list(np.load(data / "Ana" / "push" / "sample_000_raw.npy"))
    probs = GM.ssl_predict(model, frames, 12, 0.0003)
    assert set(probs) == set(classes) and abs(sum(probs.values()) - 1) < 1e-5
    label, conf, ref = radar_gesture.predict_clip(model, np.stack(frames), input="raw", max_speed=4.112380411522634,
                                                  return_probs=True)
    assert probs == ref
    assert GM.ssl_preview(frames, 12, 0.0003).size == (128, 128)

    # ...and the inference worker takes the package's path for it
    import ui.test_tab as T
    iw = T.InferenceWorker(frames, model, None, id2label, n_frames=12, chirp_s=0.0003)
    got = []
    iw.result.connect(got.append)
    iw.run()
    assert got == [ref]


def test_a_vit_folder_is_not_taken_for_a_doppler_ssl_model():
    from core import gesture_models as GM
    tmp = Path(tempfile.mkdtemp())
    (tmp / "config.json").write_text(json.dumps({"architectures": ["ViTForImageClassification"]}))
    assert not GM.is_ssl_model(str(tmp))
    assert not GM.is_ssl_model(str(tmp / "missing"))
