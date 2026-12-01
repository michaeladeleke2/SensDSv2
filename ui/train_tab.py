import os
import glob
import sys
import time
import datetime
import numpy as np
from pathlib import Path
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
from ui import app_colors, HintCard, _scrollable_left


def _fmt_dur(seconds: float) -> str:
    """Human-readable duration: '42s', '3m 07s', '1h 12m 30s'."""
    s = int(round(max(0.0, seconds)))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _train_style(c: dict) -> str:
    return f"""
    QWidget#train_root {{ background: {c['bg']}; }}
    QWidget#left_panel {{
        background: {c['panel']};
        border-right: 1px solid {c['border']};
    }}
    QLabel#heading {{
        font-size: 16px;
        font-weight: bold;
        color: {c['accent']};
    }}
    QLabel#field_label {{
        font-size: 12px;
        font-weight: bold;
        color: {c['subtext']};
    }}
    QLabel#status_ok {{
        font-size: 12px;
        color: #27ae60;
        font-weight: bold;
    }}
    QLabel#status_warn {{
        font-size: 12px;
        color: #e67e22;
        font-weight: bold;
    }}
    QLabel#status_err {{
        font-size: 12px;
        color: #c0392b;
        font-weight: bold;
    }}
    QSpinBox, QDoubleSpinBox {{
        border: 1px solid {c['input_border']};
        border-radius: 5px;
        padding: 5px 8px;
        font-size: 13px;
        background: {c['input_bg']};
        color: {c['text']};
        max-height: 30px;
    }}
    QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {c['accent']};
    }}
    QPushButton#train_btn {{
        background-color: {c['accent']};
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px;
        font-size: 13px;
        font-weight: bold;
    }}
    QPushButton#train_btn:hover {{ background-color: #245080; }}
    QPushButton#train_btn:disabled {{ background-color: #555; color: #999; }}
    QPushButton#stop_btn {{
        background-color: #c0392b;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px;
        font-size: 13px;
        font-weight: bold;
    }}
    QPushButton#stop_btn:hover {{ background-color: #e74c3c; }}
    QRadioButton {{
        font-size: 13px;
        color: {c['text']};
    }}
    QCheckBox {{
        font-size: 13px;
        color: {c['text']};
    }}
    QPlainTextEdit {{
        background: {c['panel']};
        color: {c['text']};
        font-family: Menlo, Consolas, 'DejaVu Sans Mono', 'Liberation Mono', monospace;
        font-size: 12px;
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 4px;
    }}
    QLabel#section_heading {{
        font-size: 13px;
        font-weight: bold;
        color: {c['accent']};
    }}
"""


MIN_SAMPLES = 20
MIN_CLASSES = 3
DATA_ROOT = os.path.join(os.path.expanduser("~"), "SensDSv2_data")
MODELS_DIR = os.path.join(DATA_ROOT, "models")

# The backbone the Train tab fine-tunes: the team's pretrained Doppler SSL
# encoder (core/ssl_encoder.py), with the team's package (radar_gesture/,
# unchanged) doing the fine-tuning exactly as given.
_HERE = Path(__file__).resolve().parent


def _app_dir() -> Path:
    """
    Directory the app's bundled resources sit in.

    Running from source that is the repository root. Inside a PyInstaller
    build the source lives in an archive and __file__ is synthetic, so the
    only reliable anchor is _MEIPASS (dist/SensDSv2/_internal on Windows).
    """
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", None)
        if base:
            return Path(base)
        return Path(sys.executable).resolve().parent
    return _HERE.parent


def encoder_status() -> tuple[bool, str]:
    """(ready, text) for the encoder: bundled, downloaded, or still to download."""
    from core import ssl_encoder as SE
    folder = SE.find_encoder()
    if folder is None:
        return False, "Not downloaded (45 MB). Training downloads it the first time."
    where = "bundled with the app" if folder == SE._bundled_dir() else "downloaded"
    return True, f"Encoder ready ({where})"


# Directories under DATA_ROOT that are never student data.
EXCLUDE_DIRS = {'models', 'model', 'predict_temp', 'temp', 'test', 'checkpoints'}


def is_subject_dir(path: Path) -> bool:
    """
    True if `path` looks like a student's sample folder.

    Structural rather than name-based: a subject must contain at least one
    gesture sub-folder holding PNGs.  A name blocklist alone is whack-a-mole —
    a saved HF checkpoint dropped in DATA_ROOT (config.json + model.safetensors,
    no sub-folders) was silently treated as a student, and if the split picked
    it as the validation subject the val set came out empty and training died
    with "Train or val dataset is empty".
    """
    if not path.is_dir() or path.name.startswith('.'):
        return False
    if path.name in EXCLUDE_DIRS:
        return False
    try:
        for child in path.iterdir():
            if child.is_dir() and next(child.glob('*.png'), None) is not None:
                return True
    except OSError:
        return False
    return False


def discover_subjects(root_dir=None) -> list[str]:
    """
    Sorted names of every real subject folder under root_dir.

    Single source of truth shared by scan_dataset() and TrainWorker so the
    dataset-status panel and the trainer can never disagree about who counts
    as a student.
    """
    root = Path(root_dir or DATA_ROOT)
    if not root.exists():
        return []
    return sorted(d.name for d in root.iterdir() if is_subject_dir(d))


def scan_dataset(student_filter=None):
    if not os.path.exists(DATA_ROOT):
        return {}, []

    students = discover_subjects(DATA_ROOT)

    class_counts = {}
    for student in students:
        if student_filter and student not in student_filter:
            continue
        student_dir = os.path.join(DATA_ROOT, student)
        for gesture in os.listdir(student_dir):
            gesture_dir = os.path.join(student_dir, gesture)
            if not os.path.isdir(gesture_dir):
                continue
            pngs = glob.glob(os.path.join(gesture_dir, "*.png"))
            if pngs:
                class_counts[gesture] = class_counts.get(gesture, 0) + len(pngs)

    return class_counts, students


def _split_subjects(root_dir, val_subjects=1, seed=42):
    """Subject-wise train/val split — mirrors phygo split_subjects()."""
    subjects = discover_subjects(root_dir)
    if not subjects:
        raise ValueError(f"No subjects found in {root_dir}")
    if len(subjects) < 2:
        return subjects, subjects  # single-subject → random split inside dataset
    rng = np.random.default_rng(seed)
    arr = np.array(subjects)
    rng.shuffle(arr)
    n_val = max(1, min(val_subjects, len(arr) - 1))
    return list(arr[n_val:]), list(arr[:n_val])


def raw_files(gesture_dir: str) -> list[str]:
    """The raw recordings the Collect tab saved in a gesture folder, sorted."""
    return sorted(glob.glob(os.path.join(gesture_dir, "sample_*_raw.npy")))


def scan_raw_dataset(student_filter=None):
    """
    ({gesture: number of raw recordings}, students) over the chosen students:
    what the package fine-tunes on, one sample_NNN_raw.npy per clip.
    """
    if not os.path.exists(DATA_ROOT):
        return {}, []
    students = discover_subjects(DATA_ROOT)
    class_counts = {}
    for student in students:
        if student_filter and student not in student_filter:
            continue
        student_dir = os.path.join(DATA_ROOT, student)
        for gesture in os.listdir(student_dir):
            gesture_dir = os.path.join(student_dir, gesture)
            if os.path.isdir(gesture_dir):
                n = len(raw_files(gesture_dir))
                if n:
                    class_counts[gesture] = class_counts.get(gesture, 0) + n
    return class_counts, students


class DownloadWorker(QtCore.QObject):
    """Downloads the encoder once (core/ssl_encoder.py)."""
    progress = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal()
    error = QtCore.pyqtSignal(str)

    @QtCore.pyqtSlot()
    def run(self):
        try:
            from core import ssl_encoder as SE
            SE.download_encoder(lambda d, t: self.progress.emit(
                f"Downloading the encoder: {d / 1e6:.0f} of {t / 1e6:.0f} MB"))
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))


class _Stopped(Exception):
    pass


class _LogStream:
    """
    stdout while finetune() runs: its progress lines go to the log, and its
    "step k/n loss x" lines to the charts. Stopping raises from here, the next
    time the package reports progress, since the package itself has no stop.
    """
    def __init__(self, worker):
        self._w, self._buf = worker, ""
        self._run = "check"

    def write(self, text):
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._line(line.strip())
        if not self._w._running:
            raise _Stopped()
        return len(text)

    def flush(self):
        pass

    def _line(self, line):
        if not line:
            return
        if line.startswith("final run") or line.startswith("training on"):
            self._run = "final"
        parts = line.split()
        if len(parts) == 4 and parts[0] == "step" and parts[2] == "loss":
            k, n = parts[1].split("/")
            self._w.step_done.emit(self._run, int(k), int(n), float(parts[3]))
        self._w.log.emit(line)


class TrainWorker(QtCore.QObject):
    """
    Fine-tunes the team's pretrained Doppler SSL encoder with the team's
    package (radar_gesture 1.0.0, unchanged), exactly as given:
    - every raw recording the Collect tab saved (sample_NNN_raw.npy) is one
      clip, turned into the package's model input with clip_to_image (raw,
      antenna 0), at its folder's chirp speed range (max_speed);
    - finetune() with its own defaults: prototype head, 150 steps of AdamW
      (backbone lr 3e-4, head lr 1e-3, weight decay 0.05, cosine schedule),
      batches of 32, augmentation, label smoothing 0.1, seed 0, device auto;
    - held-out students: the package's holdout (a check run without them,
      scored on them), then the final model on everyone (refit). One student:
      holdout 0.2. None: no check;
    - the model folder is the package's save_model output.
    The web version runs a line-for-line port of the same code.
    """
    log = QtCore.pyqtSignal(str)
    step_done = QtCore.pyqtSignal(str, int, int, float)    # run, step, steps, loss
    finished = QtCore.pyqtSignal(str)
    error = QtCore.pyqtSignal(str)

    def __init__(self, student_filter, val_subjects, output_dir, seed=42):
        super().__init__()
        self._student_filter = student_filter
        self._val_subjects = val_subjects
        self._output_dir = output_dir
        self._seed = seed
        self._running = False

    @QtCore.pyqtSlot()
    def run(self):
        self._running = True
        t_begin = time.monotonic()
        try:
            try:
                import torch
            except ImportError as ie:
                self.error.emit(
                    "PyTorch could not load. A required DLL is missing.\n\n"
                    "Fix: run  setup_windows.bat  to install the CPU-only build of "
                    "PyTorch, which works on all Windows devices without a GPU.\n\n"
                    f"(Technical detail: {ie})"
                )
                return
            import contextlib
            from radar_gesture import Dataset, clip_to_image, finetune
            from core import ssl_encoder as SE
            from core.physical_features import chirp_for_folder
            from core.radar import max_speed_for

            encoder = SE.find_encoder()
            if encoder is None:
                self.log.emit("Downloading the encoder (45 MB, once)...")
                encoder = SE.download_encoder()
            self.log.emit(f"Encoder: {encoder}")

            root = Path(DATA_ROOT)
            students = discover_subjects(root)
            if self._student_filter:
                students = [s for s in students if s in self._student_filter]
            if not students:
                raise ValueError("None of the selected students have any samples.")

            # Clips: <student>/<gesture>/sample_NNN_raw.npy
            folders = []
            for student in students:
                for g in sorted(p.name for p in (root / student).iterdir() if p.is_dir()):
                    files = raw_files(str(root / student / g))
                    if files:
                        folders.append((student, g, files))
            class_names = sorted({g for _, g, _ in folders})
            if not class_names:
                raise ValueError("No raw recordings (sample_NNN_raw.npy) found for the selected students.")
            self.log.emit(f"Classes ({len(class_names)}): {class_names}")

            # prepare_arrays(input="raw") clip by clip (the package's README,
            # case C), each folder at its own chirp's max_speed
            X, y, names, who, prep = [], [], [], [], None
            total = sum(len(f) for _, _, f in folders)
            for student, g, files in folders:
                ms = max_speed_for(chirp_for_folder(str(root / student / g)))
                if prep is None:
                    prep = {"input": "raw", "max_speed": ms, "antenna": 0, "rdm_scale": "db"}
                for path in files:
                    if not self._running:
                        raise _Stopped()
                    X.append(clip_to_image(np.load(path), "raw", ms, 0, "db"))
                    y.append(class_names.index(g))
                    names.append(os.path.relpath(path, DATA_ROOT))
                    who.append(student)
                    if len(X) % 10 == 0 or len(X) == total:
                        self.log.emit(f"  prepared {len(X)}/{total} recordings")
            ds = Dataset(torch.from_numpy(np.stack(X)), np.asarray(y, dtype=np.int64), class_names,
                         names, {"student": who}, prep)
            self.log.emit(f"Recordings per gesture: {ds.counts()}")

            # Held-out students
            holdout = None
            if self._val_subjects > 0 and len(students) >= 2:
                rng = np.random.default_rng(self._seed)
                arr = np.array(students)
                rng.shuffle(arr)
                n_val = max(1, min(self._val_subjects, len(arr) - 1))
                val, train = list(arr[:n_val]), list(arr[n_val:])
                self.log.emit(f"Held-out students: {val}  ·  training students: {train}")
                holdout = np.array([s in val for s in who])
            elif self._val_subjects > 0:
                self.log.emit("One student: 20% of each gesture's recordings are held out for the check.")
                holdout = 0.2
            else:
                self.log.emit("No check run (held-out students: 0).")

            setup_s = time.monotonic() - t_begin
            self.log.emit(f"Setup took {_fmt_dur(setup_s)}. Fine-tuning (the team's recipe)...")
            with contextlib.redirect_stdout(_LogStream(self)):
                model, report = finetune(ds, encoder=encoder, holdout=holdout, out=self._output_dir)

            h = report.get("heldout")
            if h:
                self.log.emit(f"\nHeld-out accuracy: {h['acc']:.1%} on {h['n']} recordings "
                              f"(trained on {h['n_train']})")
                for g, a in h["per_class"].items():
                    self.log.emit(f"  {g:<14} {a:.0%}")
                self.log.emit("Confusion (rows: true gesture, columns: predicted):")
                w = max(5, *(len(c) for c in h["class_names"]))
                self.log.emit("  " + " " * w + " " + " ".join(c[:6].rjust(6) for c in h["class_names"]))
                for c, row in zip(h["class_names"], h["confusion"]):
                    self.log.emit(f"  {c:<{w}} " + " ".join(str(v).rjust(6) for v in row))

            total_s = time.monotonic() - t_begin
            self.log.emit(f"Model saved to: {self._output_dir}")
            self.log.emit(f"Total time: {_fmt_dur(total_s)}")
            print(f"[SensDS] Total time: {_fmt_dur(total_s)}  ->  {self._output_dir}", flush=True)
            self.finished.emit(str(self._output_dir))

        except _Stopped:
            self.error.emit("Stopped. Nothing was saved.")
        except Exception as e:
            import traceback
            self.error.emit(f"{e}\n{traceback.format_exc()}")

    def stop(self):
        self._running = False


class TrainTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._c = app_colors()
        self.setObjectName("train_root")
        self.setStyleSheet(_train_style(self._c))
        self._worker = None
        self._thread = None
        self._check_data = []
        self._final_data = []
        # Wall-clock tracking for the on-screen elapsed readout
        self._train_start: float | None = None
        self._step_note = ""
        self._elapsed_timer = QtCore.QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._setup_ui()
        self.refresh()

    def _setup_ui(self):
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_left_panel())
        outer.addWidget(self._build_right_panel())

    def _build_left_panel(self):
        panel = QtWidgets.QWidget()
        panel.setObjectName("left_panel")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        heading = QtWidgets.QLabel("Train Model")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        layout.addWidget(self._divider())

        layout.addWidget(self._lbl("Dataset"))

        self._radio_all = QtWidgets.QRadioButton("All students")
        self._radio_all.setChecked(True)
        self._radio_all.toggled.connect(self._on_student_mode_changed)
        layout.addWidget(self._radio_all)

        self._radio_select = QtWidgets.QRadioButton("Select students")
        self._radio_select.toggled.connect(self._on_student_mode_changed)
        layout.addWidget(self._radio_select)

        self._student_list = QtWidgets.QWidget()
        self._student_list_layout = QtWidgets.QVBoxLayout(self._student_list)
        self._student_list_layout.setContentsMargins(16, 4, 0, 4)
        self._student_list_layout.setSpacing(4)
        self._student_list.setVisible(False)
        layout.addWidget(self._student_list)

        layout.addWidget(self._divider())

        layout.addWidget(self._lbl("Dataset Status"))
        self._status_classes = QtWidgets.QLabel("")
        self._status_classes.setWordWrap(True)
        layout.addWidget(self._status_classes)
        self._status_samples = QtWidgets.QLabel("")
        layout.addWidget(self._status_samples)
        self._status_ready = QtWidgets.QLabel("")
        layout.addWidget(self._status_ready)

        layout.addWidget(self._divider())

        layout.addWidget(self._lbl("Fine-tuning"))
        recipe = QtWidgets.QLabel(
            "The team's recipe: 150 steps, AdamW (encoder 0.0003, head 0.001), "
            "batch 32, weight decay 0.05, label smoothing 0.1, augmentation")
        recipe.setWordWrap(True)
        recipe.setStyleSheet(f"font-size: 11px; color: {self._c['subtext']};")
        recipe.setToolTip(
            "The team's Doppler SSL package (radar_gesture 1.0.0), exactly as given:\n"
            "the head starts at the class means of the encoder's features, then the\n"
            "whole network trains for 150 steps with AdamW (encoder lr 0.0003, head\n"
            "lr 0.001, weight decay 0.05, cosine schedule), batches of 32 random clips,\n"
            "augmentation (time roll, one time band and one speed band masked, gain\n"
            "0.8 to 1.2) and label smoothing 0.1.")
        layout.addWidget(recipe)

        row_val = QtWidgets.QHBoxLayout()
        row_val.addWidget(self._lbl("Held-out students"))
        self._val_subjects = QtWidgets.QSpinBox()
        self._val_subjects.setRange(0, 10)
        self._val_subjects.setValue(1)
        self._val_subjects.setToolTip(
            "How many students are kept out of a first check run and used only to\n"
            "test it, the honest test of a gesture model (the package's holdout).\n"
            "The model you keep is then trained on everyone (refit).\n"
            "With one student, 20% of each gesture's recordings are held out instead.\n"
            "0: no check, train once on everything."
        )
        row_val.addWidget(self._val_subjects)
        layout.addLayout(row_val)

        layout.addWidget(self._divider())

        layout.addWidget(self._lbl("Pretrained Encoder"))
        enc_note = QtWidgets.QLabel(
            "ResNet-18 trained by the team on SensDS recordings without labels "
            "(SimCLR); fine-tuning gives it your gestures.")
        enc_note.setWordWrap(True)
        enc_note.setStyleSheet(f"font-size: 11px; color: {self._c['subtext']};")
        layout.addWidget(enc_note)
        self._model_status = QtWidgets.QLabel("")
        self._model_status.setWordWrap(True)
        layout.addWidget(self._model_status)

        self._download_btn = QtWidgets.QPushButton("⬇  Download Encoder (once)")
        self._download_btn.setStyleSheet(f"""
            QPushButton {{
                background: {self._c['panel']};
                border: 1px solid {self._c['border']};
                border-radius: 5px;
                padding: 6px 10px;
                font-size: 12px;
                color: {self._c['text']};
            }}
            QPushButton:hover {{ background: {self._c['tab_hover']}; }}
            QPushButton:disabled {{ color: {self._c['faint']}; }}
        """)
        self._download_btn.clicked.connect(self._start_download)
        layout.addWidget(self._download_btn)

        layout.addStretch()

        layout.addWidget(HintCard([
            "The encoder already knows what hand motion looks like in radar: the team "
            "trained it on thousands of SensDS recordings without labels. Training "
            "teaches it your gestures.",
            "Each recording becomes a 128 x 128 picture of speed over about 2 seconds. "
            "Keep each gesture in the middle of its recording.",
            "Held-out students: the model is first trained without them and tested on "
            "them. That is the honest score: how well it works for someone it has never seen.",
            "The model you keep is then trained on everyone, held-out students included.",
            "Record every gesture at every distance you will use, and include idle, so "
            "the model has a 'no gesture' answer.",
            "15 to 30 recordings per gesture are enough to start. More positions help "
            "more than more recordings at one position.",
        ], c=self._c))

        self._train_btn = QtWidgets.QPushButton("▶  Start Training")
        self._train_btn.setObjectName("train_btn")
        self._train_btn.clicked.connect(self._start_training)
        self._train_btn.setEnabled(False)
        layout.addWidget(self._train_btn)

        self._stop_btn = QtWidgets.QPushButton("■  Stop")
        self._stop_btn.setObjectName("stop_btn")
        self._stop_btn.clicked.connect(self._stop_training)
        self._stop_btn.setVisible(False)
        layout.addWidget(self._stop_btn)

        return _scrollable_left(panel, width=300)

    def _build_right_panel(self):
        panel = QtWidgets.QWidget()
        panel.setStyleSheet(f"background: {self._c['bg']};")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # Header row: section title on the left, live elapsed/ETA on the right.
        hdr = QtWidgets.QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.addWidget(self._lbl_section("Training Progress  (loss per step)"))
        hdr.addStretch()
        self._timer_lbl = QtWidgets.QLabel("")
        self._timer_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: bold; color: {self._c['subtext']};"
            " font-family: Menlo, Consolas, 'DejaVu Sans Mono', 'Liberation Mono', monospace;"
        )
        hdr.addWidget(self._timer_lbl)
        layout.addLayout(hdr)

        self._chart_bg   = '#1a1a2e' if self._c['panel'] != '#ffffff' else '#f7f8fc'
        self._axis_pen   = pg.mkPen('w') if self._c['panel'] != '#ffffff' else pg.mkPen('#333')
        self._axis_color = '#ccc' if self._c['panel'] != '#ffffff' else '#333'

        # Two charts: the loss of the check run (without the held-out
        # students) and of the final run (everyone), as the package reports it
        # (every 30 steps).
        charts_row = QtWidgets.QWidget()
        charts_layout = QtWidgets.QHBoxLayout(charts_row)
        charts_layout.setContentsMargins(0, 0, 0, 0)
        charts_layout.setSpacing(10)

        self._score_chart = self._make_chart("Check run loss")
        self._acc_curve = self._score_chart.plot(
            [], [], pen=pg.mkPen('#f39c12', width=2),
            symbol='o', symbolSize=6, symbolBrush='#f39c12', symbolPen=None,
        )
        self._loss_chart = self._make_chart("Final run loss")
        self._loss_curve = self._loss_chart.plot(
            [], [], pen=pg.mkPen('#2ecc71', width=2),
            symbol='o', symbolSize=6, symbolBrush='#2ecc71', symbolPen=None,
        )

        charts_layout.addWidget(self._score_chart, 1)
        charts_layout.addWidget(self._loss_chart, 1)

        layout.addWidget(charts_row, 3)   # takes 3/4 of flexible space

        layout.addWidget(self._lbl_section("Training Log"))

        self._log = QtWidgets.QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMinimumHeight(60)
        layout.addWidget(self._log, 1)     # takes 1/4 of flexible space

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.addStretch()
        self._open_model_btn = QtWidgets.QPushButton("📂  Open Models Folder")
        self._open_model_btn.setStyleSheet(f"""
            QPushButton {{
                background: {self._c['panel']};
                border: 1px solid {self._c['border']};
                border-radius: 5px;
                padding: 5px 12px;
                font-size: 12px;
                color: {self._c['text']};
            }}
            QPushButton:hover {{ background: {self._c['tab_hover']}; }}
        """)
        self._open_model_btn.clicked.connect(self._open_models_folder)
        bottom_row.addWidget(self._open_model_btn)
        layout.addLayout(bottom_row)

        return panel

    def _make_chart(self, title: str, y_range=None):
        """
        Build an empty metric chart.  Callers add their own curves.

        y_range=None leaves auto-scaling on, which is what unbounded metrics
        like validation loss need.

        Curves are drawn with symbols on purpose: a line-only plot renders
        nothing at all after the first epoch, since a single point has no
        segment to draw.
        """
        chart = pg.PlotWidget()
        chart.setBackground(self._chart_bg)
        chart.setTitle(title, color=self._axis_color, size='10pt', bold=True)
        chart.setLabel('bottom', 'Step', color=self._axis_color)
        for ax in ('left', 'bottom'):
            chart.getAxis(ax).setPen(self._axis_pen)
            chart.getAxis(ax).setTextPen(self._axis_pen)
        chart.showGrid(x=True, y=True, alpha=0.3)
        if y_range is not None:
            chart.setYRange(*y_range, padding=0)
        chart.setMinimumHeight(120)
        chart.setMinimumWidth(180)
        return chart

    def _set_chart_title(self, chart, text: str):
        chart.setTitle(text, color=self._axis_color, size='10pt', bold=True)

    def _lbl(self, text):
        l = QtWidgets.QLabel(text)
        l.setObjectName("field_label")
        return l

    def _lbl_section(self, text):
        l = QtWidgets.QLabel(text)
        l.setObjectName("section_heading")
        return l

    def _divider(self):
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {self._c['divider']}; margin: 2px 0;")
        return line

    def _refresh_model_status(self):
        ready, text = encoder_status()
        self._model_status.setObjectName("status_ok" if ready else "status_warn")
        self._model_status.setText(("✓  " if ready else "⚠  ") + text)
        self._download_btn.setEnabled(not ready)
        self._download_btn.setText("✓  Encoder ready" if ready else "⬇  Download Encoder (once)")
        self._model_status.style().unpolish(self._model_status)
        self._model_status.style().polish(self._model_status)

    def _start_download(self):
        self._download_btn.setEnabled(False)
        self._download_btn.setText("Downloading…")
        self._model_status.setObjectName("status_warn")
        self._model_status.setText("Downloading the encoder, please wait…")

        dl_worker = DownloadWorker()
        dl_thread = QtCore.QThread(self)
        dl_worker.moveToThread(dl_thread)
        dl_thread.started.connect(dl_worker.run)
        dl_worker.progress.connect(lambda msg: self._model_status.setText(msg))
        dl_worker.finished.connect(lambda: (dl_thread.quit(), self._refresh_model_status()))
        dl_worker.error.connect(lambda err: (
            dl_thread.quit(),
            self._model_status.setText(f"✗  Download failed: {err}"),
            self._download_btn.setEnabled(True),
            self._download_btn.setText("⬇  Download Encoder (once)"),
        ))
        dl_thread.finished.connect(dl_thread.deleteLater)
        self._dl = (dl_worker, dl_thread)
        dl_thread.start()

    def refresh(self):
        self._refresh_model_status()
        class_counts, students = scan_raw_dataset()

        while self._student_list_layout.count():
            item = self._student_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._student_checkboxes = {}
        for student in sorted(students):
            cb = QtWidgets.QCheckBox(student)
            cb.setChecked(True)
            cb.stateChanged.connect(self._update_status)
            self._student_list_layout.addWidget(cb)
            self._student_checkboxes[student] = cb

        self._all_students = students
        self._update_status()

    def _on_student_mode_changed(self):
        self._student_list.setVisible(self._radio_select.isChecked())
        self._update_status()

    def _get_selected_students(self):
        if self._radio_all.isChecked():
            return None
        return [s for s, cb in self._student_checkboxes.items() if cb.isChecked()]

    def _update_status(self):
        student_filter = self._get_selected_students()
        class_counts, _ = scan_raw_dataset(student_filter)

        n_classes = len(class_counts)
        n_samples = sum(class_counts.values())
        ready = n_classes >= MIN_CLASSES and n_samples >= MIN_SAMPLES

        if n_classes >= MIN_CLASSES:
            self._status_classes.setObjectName("status_ok")
            self._status_classes.setText(
                f"✓  {n_classes} gesture classes: {', '.join(sorted(class_counts.keys()))}"
            )
        else:
            self._status_classes.setObjectName("status_err")
            self._status_classes.setText(
                f"✗  {n_classes} gesture classes (need {MIN_CLASSES})"
            )

        if n_samples >= MIN_SAMPLES:
            self._status_samples.setObjectName("status_ok")
            self._status_samples.setText(f"✓  {n_samples} recordings")
        else:
            self._status_samples.setObjectName("status_err")
            self._status_samples.setText(
                f"✗  {n_samples} recordings (need {MIN_SAMPLES})"
            )

        if ready:
            self._status_ready.setObjectName("status_ok")
            self._status_ready.setText("✓  Ready to train")
        else:
            self._status_ready.setObjectName("status_warn")
            self._status_ready.setText("Collect more data to unlock training")

        for lbl in (self._status_classes, self._status_samples, self._status_ready):
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

        self._train_btn.setEnabled(ready)

    def _start_training(self):
        student_filter = self._get_selected_students()

        if student_filter is None:
            _, all_students = scan_raw_dataset()
            subjects = sorted(all_students)
        else:
            subjects = sorted(student_filter)
        base_name = "_".join(subjects) if subjects else "all_students"
        if len(base_name) > 60:
            base_name = base_name[:60]
        os.makedirs(MODELS_DIR, exist_ok=True)
        version = 1
        while os.path.isdir(os.path.join(MODELS_DIR, f"{base_name}_v{version}")):
            version += 1
        output_dir = os.path.join(MODELS_DIR, f"{base_name}_v{version}")

        self._check_data = []
        self._final_data = []
        self._loss_curve.setData([], [])
        self._acc_curve.setData([], [])
        self._set_chart_title(self._score_chart, "Check run loss")
        self._set_chart_title(self._loss_chart, "Final run loss")
        self._log.clear()
        self._log.appendPlainText("Starting training...")

        self._train_start = time.monotonic()
        self._step_note = ""
        self._timer_lbl.setText("⏱  0s elapsed   ·   starting…")
        self._elapsed_timer.start()

        self._worker = TrainWorker(
            student_filter=student_filter,
            val_subjects=self._val_subjects.value(),
            output_dir=output_dir,
        )
        self._thread = QtCore.QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.log.connect(self._on_log)
        self._worker.step_done.connect(self._on_step)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._thread.start()

        self._train_btn.setVisible(False)
        self._stop_btn.setVisible(True)

    def _stop_training(self):
        if self._worker:
            self._worker.stop()

    # ── elapsed / ETA readout ────────────────────────────────────────────────

    def _tick_elapsed(self):
        """Update the on-screen timer once a second while training runs."""
        if self._train_start is None:
            return
        elapsed = time.monotonic() - self._train_start
        self._timer_lbl.setText(f"⏱  {_fmt_dur(elapsed)} elapsed"
                                + (f"   ·   {self._step_note}" if self._step_note else ""))

    def _stop_elapsed(self, final_note: str = ""):
        self._elapsed_timer.stop()
        if self._train_start is not None:
            total = time.monotonic() - self._train_start
            self._timer_lbl.setText(f"{final_note}{_fmt_dur(total)}")
        self._train_start = None

    def _on_log(self, msg):
        self._log.appendPlainText(msg)
        self._log.verticalScrollBar().setValue(self._log.verticalScrollBar().maximum())

    def _on_step(self, run, step, steps, loss):
        data = self._check_data if run == "check" else self._final_data
        data.append((step, loss))
        curve = self._acc_curve if run == "check" else self._loss_curve
        curve.setData([d[0] for d in data], [d[1] for d in data])
        title = "Check run loss" if run == "check" else "Final run loss"
        chart = self._score_chart if run == "check" else self._loss_chart
        self._set_chart_title(chart, f"{title}   ·   step {step}/{steps}   ·   {loss:.3f}")
        self._step_note = f"{'check' if run == 'check' else 'final'} run: step {step}/{steps}"

    def _on_finished(self, model_path):
        self._cleanup_thread()
        self._stop_elapsed("✓  Trained in ")
        self._log.appendPlainText(f"\n✓ Training complete. Model saved to:\n{model_path}")
        self._train_btn.setVisible(True)
        self._stop_btn.setVisible(False)

    def _on_error(self, msg):
        self._cleanup_thread()
        self._stop_elapsed("✗  Failed after ")
        self._log.appendPlainText(f"\n✗ Error: {msg}")
        self._train_btn.setVisible(True)
        self._stop_btn.setVisible(False)

    def _cleanup_thread(self):
        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
        self._worker = None

    def _open_models_folder(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        import subprocess, sys
        if sys.platform == "darwin":
            subprocess.Popen(["open", MODELS_DIR])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", MODELS_DIR])
        else:
            subprocess.Popen(["xdg-open", MODELS_DIR])
