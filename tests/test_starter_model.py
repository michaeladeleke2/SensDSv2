"""
Tests for the Test tab's team feedback: the three-gesture starter model as the
default (downloaded once, checked, saved as a float32 model folder) and a
maze move for every class of the loaded model.

Run:  python -m pytest tests/test_starter_model.py -v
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

from core import starter_model as SM
import ui.test_tab as T


def test_every_class_has_a_default_move():
    assert [k for k, _ in T.MAZE_ACTIONS] == ["forward", "left", "right", "around", "none"]
    got = [T.default_maze_action(c) for c in
           ("idle", "push", "swipe_down", "swipe_left", "swipe_right", "swipe_up", "wave")]
    assert got == ["none", "forward", "around", "left", "right", "forward", "none"]


def test_the_maze_turns_around_and_obeys_any_move():
    maze = T.MazeWidget(3, 3)
    maze._walls = [[0] * 3 for _ in range(3)]
    assert maze.apply_action("around", "swipe_down").startswith("Turned around! Now facing West")
    assert maze.apply_action("around").startswith("Turned around! Now facing East")
    assert maze.apply_action("forward", "swipe_up").startswith("Moved East")
    assert maze.apply_action("none", "wave").startswith("Wave does nothing in the maze")
    assert maze.apply_gesture("idle").startswith("Idle")
    assert maze.apply_gesture("swipe_left").startswith("Turned left")


def test_chosen_moves_are_remembered_per_set_of_classes(monkeypatch):
    monkeypatch.setattr(T, "_MOVES_FILE", os.path.join(tempfile.mkdtemp(), "maze_moves.json"))
    classes = ["idle", "push", "swipe_up"]
    moves = T.load_maze_moves(classes)
    assert moves == {"idle": "none", "push": "forward", "swipe_up": "forward"}
    moves["swipe_up"] = "around"
    T.save_maze_moves(classes, moves)
    assert T.load_maze_moves(classes)["swipe_up"] == "around"
    assert T.load_maze_moves(["swipe_up"])["swipe_up"] == "forward", "another model starts from the defaults"


def _fake_site(tmp):
    """A tiny float16 model published the way the web version publishes the starter model."""
    from safetensors.numpy import save_file
    site = Path(tmp, "site")
    site.mkdir()
    w = {"a.weight": np.arange(12, dtype=np.float16).reshape(3, 4) / 4, "b.bias": np.array([-1.5, 2.0], np.float16),
         "c.num_batches_tracked": np.array(7802, dtype=np.int64)}
    save_file(w, str(site / "whole.safetensors"), metadata={"format": "pt"})
    blob = (site / "whole.safetensors").read_bytes()
    parts = []
    for i in range(0, len(blob), 100):
        chunk = blob[i:i + 100]
        name = f"model.safetensors.part{len(parts):02d}"
        (site / name).write_bytes(chunk)
        parts.append({"file": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    (site / "manifest.json").write_text(json.dumps({"id": "test", "weights": {
        "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "parts": parts}}))
    (site / "config.json").write_text(json.dumps({"id2label": {"0": "idle", "1": "push"}}))
    (site / "preprocessor_config.json").write_text("{}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, site, w


def test_the_starter_model_downloads_once_and_is_saved_as_float32(monkeypatch):
    from safetensors.numpy import load_file
    tmp = tempfile.mkdtemp()
    server, site, weights = _fake_site(tmp)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        dest = os.path.join(tmp, "models", "starter_ssl")
        monkeypatch.setattr(SM, "STARTER_DIR", dest)
        monkeypatch.setattr(SM, "_bundled_dir", lambda: os.path.join(tmp, "none"))
        assert SM.find_starter() is None
        seen = []
        folder = SM.download_starter(lambda d, t: seen.append((d, t)), base_url=url, dest=dest)
        assert folder == dest and SM.find_starter() == dest
        assert seen and seen[-1][0] == seen[-1][1]
        got = load_file(os.path.join(dest, "model.safetensors"))
        for k, v in weights.items():
            if v.dtype == np.int64:               # batch-norm counters stay integers (Doppler SSL starter)
                assert got[k].dtype == np.int64 and got[k] == v
            else:
                assert got[k].dtype == np.float32 and np.array_equal(got[k], v.astype(np.float32))
        # a damaged part is refused and nothing is replaced
        (site / "model.safetensors.part00").write_bytes(b"x" * 100)
        try:
            SM.download_starter(base_url=url, dest=dest)
            raise AssertionError("a damaged download was accepted")
        except RuntimeError as e:
            assert "damaged" in str(e)
        assert np.array_equal(load_file(os.path.join(dest, "model.safetensors"))["b.bias"], [-1.5, 2.0])
        # float32 weights (the Doppler SSL starter) are saved byte for byte as published
        from safetensors.numpy import save_file as sf
        sf({"w": np.arange(6, dtype=np.float32), "n": np.array(3, dtype=np.int64)}, str(site / "whole.safetensors"), metadata={"format": "pt"})
        blob = (site / "whole.safetensors").read_bytes()
        (site / "model.safetensors.part00").write_bytes(blob)
        (site / "manifest.json").write_text(json.dumps({"id": "t32", "weights": {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            "parts": [{"file": "model.safetensors.part00", "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}]}}))
        SM.download_starter(base_url=url, dest=dest)
        assert Path(dest, "model.safetensors").read_bytes() == blob
    finally:
        server.shutdown()


def test_a_bundled_starter_model_is_used_first(monkeypatch):
    tmp = tempfile.mkdtemp()
    bundled = os.path.join(tmp, "bundle", "models", "starter_ssl")
    os.makedirs(bundled)
    for f in ("config.json", "preprocessor_config.json", "model.safetensors"):
        Path(bundled, f).write_text("x")
    monkeypatch.setattr(SM, "_bundled_dir", lambda: bundled)
    assert SM.find_starter() == bundled


def test_the_model_sees_as_many_frames_as_a_collect_sample():
    # The Collect tab records round(duration / 0.15 * 0.1 / 0.0384) frames:
    # a "3 s" sample is 52, 2 s at 38.4 ms a frame (20 at the earlier 0.1 s)
    assert T._frames_for(3.0) == 52 and T._MODEL_FRAMES == 52
    # the same counts as the web version's numFramesFor (tests/collect.test.js)
    expected = {1.0: 17, 1.5: 26, 2.0: 35, 2.5: 43, 3.0: 52, 3.5: 61, 4.0: 69,
                4.5: 78, 5.0: 87, 5.5: 95, 6.0: 104, 6.5: 113, 7.0: 122,
                7.5: 130, 8.0: 139, 8.5: 148, 9.0: 156, 9.5: 165, 10.0: 174,
                2.3: 40, 2.25: 39, 0.2: 3}
    assert {d: T._frames_for(d) for d in expected} == expected
    cube = np.random.default_rng(0).normal(size=(60, 3, 128, 256))
    a = np.asarray(T._frames_to_pil(list(cube), n_frames=52))
    b = np.asarray(T._frames_to_pil(list(cube[-52:]), n_frames=52))
    assert np.array_equal(a, b)
