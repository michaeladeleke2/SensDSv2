import json
import os
import time
import numpy as np

from core.radar import frame_time_for, frames_for, running_chirp_s
from PyQt6 import QtWidgets, QtCore, QtGui
from scipy.ndimage import gaussian_filter
from core.processing import (
    METHOD_INFINEON, METHOD_STFT, epoch_spectrogram_db,
    get_image_velocity_flipped, get_method, image_rows, method_max_velocity,
    set_image_velocity_flipped, set_method,
)
from core.reference_image import (
    REF_JET_VMIN, current_jet_vmin, get_reduce_noise, reference_spectrogram,
    set_reduce_noise, training_image,
)
from ui import app_colors, HintCard, _scrollable_left
from ui.spectrogram_widget import (
    DB_MIN, DB_MAX, FREQ_BINS, MAX_VELOCITY, FRAME_TIME_S, make_jet_colormap,
)
import pyqtgraph as pg


def _is_sample_file(fname: str) -> bool:
    """
    True for the one file that represents a collected sample.

    A capture writes three files: sample_NNN.npy (processed spectrogram),
    sample_NNN.png (training image) and sample_NNN_raw.npy (raw radar cube).
    Only the first counts as "a sample" — counting every .npy would double it.
    """
    return fname.endswith(".npy") and not fname.endswith("_raw.npy")


# Records how a folder's samples were made, so a later session can tell whether
# it is about to add images that do not match the ones already there.
CAPTURE_INFO = "capture_info.json"


def read_capture_info(folder: str) -> dict | None:
    try:
        with open(os.path.join(folder, CAPTURE_INFO)) as f:
            return json.load(f)
    except Exception:
        return None


def _renderer_for(method: str) -> str:
    """How a method's training images are drawn."""
    return "reference" if method == METHOD_INFINEON else "sensds"


def write_capture_info(folder: str, method: str, flipped: bool):
    renderer = _renderer_for(method)
    info = {
        "spectrogram_method": method,
        "renderer": renderer,
        # The reference drawing has one orientation, the most negative
        # velocity on top, which is what "flipped" means for the app's own.
        "velocity_flipped": True if renderer == "reference" else bool(flipped),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        # The chirp spacing the radar ran with, so the Analysis tab reads the
        # raw samples' Doppler velocities on the right scale.
        "chirp_repetition_time_s": running_chirp_s(),
        # Seconds per frame (num_chirps x chirp since 2026-12-01; 0.1 before),
        # for the Analysis tab's times and speeds.
        "frame_repetition_time_s": frame_time_for(running_chirp_s()),
    }
    if renderer == "reference":
        info["jet_vmin"] = current_jet_vmin()
    try:
        with open(os.path.join(folder, CAPTURE_INFO), "w") as f:
            json.dump(info, f, indent=2)
    except Exception:
        # Never let bookkeeping lose a capture.
        pass


def capture_mismatch(folder: str, method: str, flipped: bool) -> str:
    """
    Describe how the current settings differ from the samples already in a
    folder, or "" when they agree (or the folder is new).

    Any difference in how the pictures are made splits one gesture into two
    kinds of image. A vertical flip is the worst of them: it swaps toward for
    away, so approaching and receding gestures stop being separable.
    """
    if not os.path.isdir(folder):
        return ""
    if not any(_is_sample_file(f) for f in os.listdir(folder)):
        return ""
    info = read_capture_info(folder)
    if info is None:
        return ("This folder has samples from before SensDS recorded these "
                "settings. If they were collected differently, the mix will "
                "confuse the model.")
    renderer = _renderer_for(method)
    # Folders written before the renderer was recorded used the app's own.
    old_renderer = info.get("renderer", "sensds")
    same_method = info.get("spectrogram_method") == method
    diffs = []
    if not same_method:
        diffs.append(f"method was {info.get('spectrogram_method')}")
    elif old_renderer != renderer:
        diffs.append("they were drawn with the app's own coloring"
                     if old_renderer == "sensds"
                     else "they were drawn the reference way")
    elif renderer == "reference":
        if float(info.get("jet_vmin", REF_JET_VMIN)) != current_jet_vmin():
            diffs.append("the Reduce noise setting was different")
    elif bool(info.get("velocity_flipped")) != bool(flipped):
        diffs.append("velocity axis was the other way up")
    # The previous chirp (Test tab option) covers 1.5 times the speeds, so the
    # same gesture is drawn at another height.
    old_chirp = info.get("chirp_repetition_time_s")
    now_chirp = running_chirp_s()
    if old_chirp is not None and abs(float(old_chirp) - now_chirp) > 1e-9:
        diffs.append(f"they were recorded with the {float(old_chirp) * 1000:g} ms "
                     f"chirp and the radar is on the {now_chirp * 1000:g} ms chirp now")
    if not diffs:
        return ""
    # Old coloring has no setting to switch back to; the only fix is a clean
    # folder.
    fix = ("Delete them first" if same_method and old_renderer != renderer
           else "Delete them or switch back")
    return ("Existing samples here do not match: " + ", ".join(diffs) +
            f". {fix}, or the model will be trained on two different kinds "
            "of picture.")


def _apply_jet_colormap(normalized):
    r = np.zeros_like(normalized)
    g = np.zeros_like(normalized)
    b = np.zeros_like(normalized)

    mask = normalized < 0.125
    b[mask] = 0.5 + normalized[mask] * 4

    mask = (normalized >= 0.125) & (normalized < 0.375)
    b[mask] = 1.0
    g[mask] = (normalized[mask] - 0.125) * 4

    mask = (normalized >= 0.375) & (normalized < 0.625)
    b[mask] = 1.0 - (normalized[mask] - 0.375) * 4
    g[mask] = 1.0
    r[mask] = (normalized[mask] - 0.375) * 4

    mask = (normalized >= 0.625) & (normalized < 0.875)
    r[mask] = 1.0
    g[mask] = 1.0 - (normalized[mask] - 0.625) * 4

    mask = normalized >= 0.875
    r[mask] = 1.0 - (normalized[mask] - 0.875) * 4 * 0.5

    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _collect_style(c: dict) -> str:
    return f"""
    QWidget#collect_root {{ background: {c['bg']}; }}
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
    QLineEdit, QSpinBox, QDoubleSpinBox {{
        border: 1px solid {c['input_border']};
        border-radius: 5px;
        padding: 5px 8px;
        font-size: 13px;
        background: {c['input_bg']};
        color: {c['text']};
        max-height: 30px;
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {c['accent']};
    }}
    QComboBox {{
        border: 1px solid {c['input_border']};
        border-radius: 5px;
        padding: 5px 8px;
        font-size: 13px;
        background: {c['input_bg']};
        color: {c['text']};
        max-height: 30px;
    }}
    QComboBox:focus {{ border: 1px solid {c['accent']}; }}
    QComboBox::drop-down {{ border: none; }}
    QComboBox QAbstractItemView {{
        background: {c['panel']};
        color: {c['text']};
        border: 1px solid {c['border']};
        selection-background-color: {c['accent']};
        selection-color: white;
    }}
    QPushButton#collect_btn {{
        background-color: {c['accent']};
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px;
        font-size: 13px;
        font-weight: bold;
    }}
    QPushButton#collect_btn:hover {{ background-color: #245080; }}
    QPushButton#collect_btn:disabled {{ background-color: #aaa; }}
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
        QProgressBar {{
        border: none;
        border-radius: 4px;
        background: #e0e0e0;
        max-height: 8px;
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 4px;
    }}
    QLabel#status_msg {{
        font-size: 12px;
        color: #27ae60;
        font-weight: bold;
    }}
    QLabel#preview_heading {{
        font-size: 14px;
        font-weight: bold;
        color: {c['accent']};
    }}
    QLabel#sample_count {{
        font-size: 12px;
        color: {c['faint']};
    }}
    QLabel#capture_note {{
        font-size: 11px;
        color: {c['faint']};
    }}
    QLabel#capture_warn {{
        font-size: 11px;
        color: #e67e22;
        font-weight: bold;
    }}
    QCheckBox {{
        font-size: 12px;
        color: {c['text']};
        spacing: 6px;
    }}
"""


class CaptureWorker(QtCore.QObject):
    countdown = QtCore.pyqtSignal(int)
    capturing = QtCore.pyqtSignal()
    sample_started = QtCore.pyqtSignal(int, int)      # sample number (from 1), samples in the batch
    capture_progress = QtCore.pyqtSignal(int, int)    # frames so far, frames wanted
    # emits (spectrogram_array, n_frames_used, raw_cube, method): the method it
    # was computed with, since that decides what the arrays are and how the
    # sample is drawn and saved.
    sample_done = QtCore.pyqtSignal(np.ndarray, int, np.ndarray, str)
    batch_done = QtCore.pyqtSignal()
    stopped = QtCore.pyqtSignal()

    def __init__(self, num_samples, duration_s, delay_s, num_frames):
        super().__init__()
        self._num_samples = num_samples
        self._duration_s = duration_s
        self._delay_s = delay_s
        self._num_frames = num_frames
        self._running = False
        self._collecting = False
        self._frames = []

    def feed_frame(self, frame):
        if self._collecting:
            self._frames.append(frame)

    @QtCore.pyqtSlot()
    def run(self):
        self._running = True
        for i in range(self._num_samples):
            if not self._running:
                self.stopped.emit()
                return
            self.sample_started.emit(i + 1, self._num_samples)

            for c in range(int(self._delay_s), 0, -1):
                if not self._running:
                    self.stopped.emit()
                    return
                self.countdown.emit(c)
                time.sleep(1)

            self._frames = []
            self._collecting = True
            self.capturing.emit()
            # Wait for a fixed frame count so every sample has identical
            # dimensionality (required by PCA), with a timeout so a stalled
            # radar can't hang the capture loop.
            deadline = time.monotonic() + self._duration_s * 3
            shown = -1
            while (len(self._frames) < self._num_frames
                   and self._running
                   and time.monotonic() < deadline):
                if len(self._frames) != shown:
                    shown = len(self._frames)
                    self.capture_progress.emit(shown, self._num_frames)
                time.sleep(0.01)
            self._collecting = False

            if not self._running:
                self.stopped.emit()
                return

            if len(self._frames) >= self._num_frames:
                frames = self._frames[:self._num_frames]
                n = len(frames)
                raw_cube = np.array(frames)
                # Compute directly rather than via SpectrogramProcessor: its
                # buffer floor is max(buffer_frames, EPOCH_FRAMES)=30, so a
                # fixed count below 30 would never fill it and would silently
                # emit nothing. Same computation as its _emit_batch().
                method = get_method()
                if method == METHOD_INFINEON:
                    # The reference script's own spectrogram, which the saved
                    # image is drawn from (see core/reference_image.py).
                    result = reference_spectrogram(raw_cube)
                else:
                    result = epoch_spectrogram_db(raw_cube)
                if result is not None:
                    self.sample_done.emit(result, n, raw_cube, method)

        self.batch_done.emit()

    def stop(self):
        self._running = False
        self._collecting = False


class CollectTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._c = app_colors()
        self.setObjectName("collect_root")
        self.setStyleSheet(_collect_style(self._c))
        self._worker = None
        self._thread = None
        self._samples_collected = 0
        self._total_samples = 0
        self._save_dir = ""
        self._setup_ui()
        self._sync_capture_controls()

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
        layout.setSpacing(8)

        heading = QtWidgets.QLabel("Collect Gesture Samples")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        layout.addWidget(self._divider())

        layout.addWidget(self._lbl("Student Name"))
        self._name_input = QtWidgets.QLineEdit()
        self._name_input.setPlaceholderText("e.g. Alex")
        layout.addWidget(self._name_input)

        layout.addWidget(self._lbl("Gesture Label"))
        self._gesture_combo = QtWidgets.QComboBox()
        self._gesture_combo.addItems([
            "push", "swipe_left", "swipe_right",
            "swipe_up", "swipe_down", "idle"
        ])
        self._gesture_combo.setEditable(True)
        self._gesture_combo.setInsertPolicy(
            QtWidgets.QComboBox.InsertPolicy.NoInsert
        )
        self._gesture_combo.lineEdit().setPlaceholderText(
            "Select or type a label..."
        )
        layout.addWidget(self._gesture_combo)

        layout.addWidget(self._divider())

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(10)

        left_col = QtWidgets.QVBoxLayout()
        left_col.setSpacing(4)
        left_col.addWidget(self._lbl("# Samples"))
        self._num_samples = QtWidgets.QSpinBox()
        self._num_samples.setRange(1, 100)
        self._num_samples.setValue(10)
        left_col.addWidget(self._num_samples)
        row1.addLayout(left_col)

        right_col = QtWidgets.QVBoxLayout()
        right_col.setSpacing(4)
        right_col.addWidget(self._lbl("Duration (s)"))
        self._duration = QtWidgets.QDoubleSpinBox()
        self._duration.setRange(1.0, 10.0)
        self._duration.setValue(3.0)
        self._duration.setSingleStep(0.5)
        right_col.addWidget(self._duration)
        row1.addLayout(right_col)
        layout.addLayout(row1)

        layout.addWidget(self._lbl("Delay Between Samples (s)"))
        self._delay = QtWidgets.QSpinBox()
        self._delay.setRange(1, 10)
        self._delay.setValue(3)
        layout.addWidget(self._delay)

        layout.addWidget(self._divider())

        # ── how the saved pictures are made ──────────────────────────────────
        layout.addWidget(self._lbl("Saved Spectrograms"))

        self._method_combo = QtWidgets.QComboBox()
        self._method_combo.addItem("STFT", METHOD_STFT)
        self._method_combo.setItemData(
            0, "1024 bins x 2 columns per frame, MTI filtered.\n"
               "What the current saved models were trained on.",
            QtCore.Qt.ItemDataRole.ToolTipRole)
        self._method_combo.addItem("Infineon SDK", METHOD_INFINEON)
        self._method_combo.setItemData(
            1, "512 bins x 1 column per frame, with the hand's range tracked.\n"
               "The method the reference script uses.",
            QtCore.Qt.ItemDataRole.ToolTipRole)
        self._method_combo.currentIndexChanged.connect(self._on_capture_setting)
        layout.addWidget(self._method_combo)

        self._flip_check = QtWidgets.QCheckBox("Flip velocity axis")
        self._flip_check.setToolTip(
            "Off: motion toward the radar is drawn above the center line.\n"
            "On: drawn below it, the way the reference script draws it.\n\n"
            "The model does equally well either way, as long as every sample\n"
            "in the dataset is the same way up. Do not flip halfway through:\n"
            "a vertical flip swaps toward for away, so a push and a pull stop\n"
            "being tellable apart."
        )
        self._flip_check.toggled.connect(self._on_capture_setting)
        layout.addWidget(self._flip_check)

        self._noise_check = QtWidgets.QCheckBox("Reduce noise")
        self._noise_check.setChecked(get_reduce_noise())
        self._noise_check.setToolTip(
            "Lower the reference drawing's color floor (jet_vmin) from -20\n"
            "to -50 dB.\n\n"
            "When nothing in a capture reaches -20 dB, as in every idle\n"
            "capture, the reference script falls back to a floor 40 dB below\n"
            "the brightest point and the picture fills with noise. At -50 dB\n"
            "idle stays dark and gestures show more faint detail.\n\n"
            "This changes the saved training images and what the model is\n"
            "shown live, so keep it the same for a whole dataset."
        )
        self._noise_check.toggled.connect(self._on_capture_setting)
        layout.addWidget(self._noise_check)

        self._capture_note = QtWidgets.QLabel("")
        self._capture_note.setObjectName("capture_note")
        self._capture_note.setWordWrap(True)
        layout.addWidget(self._capture_note)

        self._capture_warn = QtWidgets.QLabel("")
        self._capture_warn.setObjectName("capture_warn")
        self._capture_warn.setWordWrap(True)
        self._capture_warn.setVisible(False)
        layout.addWidget(self._capture_warn)

        layout.addWidget(self._divider())

        # --- Gesture counts card ---
        self._counts_frame = QtWidgets.QFrame()
        self._counts_frame.setStyleSheet(
            f"background: {self._c['hint_bg']}; border-radius: 6px;"
        )
        counts_outer = QtWidgets.QVBoxLayout(self._counts_frame)
        counts_outer.setContentsMargins(10, 8, 10, 8)
        counts_outer.setSpacing(4)

        self._counts_title = QtWidgets.QLabel("Samples on disk")
        self._counts_title.setStyleSheet(
            f"font-size: 11px; font-weight: bold; color: {self._c['subtext']};"
        )
        counts_outer.addWidget(self._counts_title)

        self._counts_grid = QtWidgets.QGridLayout()
        self._counts_grid.setSpacing(2)
        self._counts_grid.setContentsMargins(0, 0, 0, 0)
        self._counts_grid.setColumnStretch(0, 1)
        counts_outer.addLayout(self._counts_grid)

        self._counts_empty_lbl = QtWidgets.QLabel("Enter a name above to see counts.")
        self._counts_empty_lbl.setStyleSheet(
            f"font-size: 11px; color: {self._c['faint']};"
        )
        self._counts_empty_lbl.setWordWrap(True)
        counts_outer.addWidget(self._counts_empty_lbl)

        layout.addWidget(self._counts_frame)

        # Refresh counts whenever the name field changes
        self._name_input.textChanged.connect(self._refresh_counts)
        # The gesture picks the folder, so it decides which existing samples
        # the current settings are compared against.
        self._gesture_combo.currentTextChanged.connect(
            self._refresh_capture_warning)

        layout.addWidget(self._divider())

        layout.addWidget(HintCard([
            "Type your name and pick a gesture, then hit Start. "
            "The radar will count down before each recording.",
            "Do the same move every time: same speed, same hand height, "
            "same distance from the sensor. Repetition = better data.",
            "Aim for at least 25 samples per gesture. "
            "More samples = smarter model!",
            "The delay timer between samples gives you a moment "
            "to reset before the next countdown.",
            "Each recording is automatically saved. "
            "Come back later and add more; it picks up where you left off.",
            "Have a few different people record data too. "
            "The model will work better for everyone, not just you.",
        ], c=self._c))

        self._progress_bar = QtWidgets.QProgressBar()
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_msg = QtWidgets.QLabel("")
        self._status_msg.setObjectName("status_msg")
        self._status_msg.setWordWrap(True)
        self._status_msg.setMinimumHeight(36)
        layout.addWidget(self._status_msg)

        layout.addStretch()

        self._collect_btn = QtWidgets.QPushButton("▶  Start Batch Collection")
        self._collect_btn.setObjectName("collect_btn")
        self._collect_btn.clicked.connect(self._start_collection)
        layout.addWidget(self._collect_btn)

        self._stop_btn = QtWidgets.QPushButton("■  Stop")
        self._stop_btn.setObjectName("stop_btn")
        self._stop_btn.clicked.connect(self._stop_collection)
        self._stop_btn.setVisible(False)
        layout.addWidget(self._stop_btn)

        return _scrollable_left(panel, width=300)

    def _build_right_panel(self):
        panel = QtWidgets.QWidget()
        panel.setStyleSheet(f"background: {self._c['bg']};")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(8)

        preview_heading = QtWidgets.QLabel("Last Captured Gesture")
        preview_heading.setObjectName("preview_heading")
        layout.addWidget(preview_heading)

        # Use a proper plot widget (same approach as SpectrogramWidget) so the
        # preview has calibrated velocity/time axes and matches the live display.
        self._preview_widget = pg.GraphicsLayoutWidget()
        self._preview_widget.setBackground('#00008F')

        self._preview_plot = self._preview_widget.addPlot()
        self._preview_plot.setLabel('left', 'Velocity', units='m/s')
        self._preview_plot.setLabel('bottom', 'Time', units='s')
        self._preview_plot.hideButtons()
        self._preview_plot.setMouseEnabled(x=False, y=False)

        for axis_name in ('left', 'bottom'):
            ax = self._preview_plot.getAxis(axis_name)
            ax.setTextPen(pg.mkPen('w'))
            ax.setPen(pg.mkPen('w'))

        self._preview_img = pg.ImageItem()
        self._preview_plot.addItem(self._preview_img)

        self._preview_img.setColorMap(make_jet_colormap())
        self._preview_img.setLevels([DB_MIN, DB_MAX])

        zero_line = pg.InfiniteLine(
            pos=0, angle=0,
            pen=pg.mkPen(color=(255, 255, 255, 60), width=1)
        )
        self._preview_plot.addItem(zero_line)

        # Start with empty range so axes look clean before first capture.
        self._preview_plot.setYRange(-MAX_VELOCITY, MAX_VELOCITY, padding=0)
        self._preview_plot.setXRange(0, 3.0, padding=0)

        # Infineon SDK captures are drawn by the reference script instead (see
        # _sync_preview_mode). Both share one stack filling the same space; the
        # reference page is built on first use, so an STFT session never pays
        # for importing matplotlib.
        self._preview_stack = QtWidgets.QStackedWidget()
        self._preview_stack.addWidget(self._preview_widget)
        self._ref_preview = None
        layout.addWidget(self._preview_stack, 1)   # fills all remaining vertical space
        self._build_capture_overlay()

        bottom_row = QtWidgets.QHBoxLayout()

        self._sample_count = QtWidgets.QLabel("No samples collected yet.")
        self._sample_count.setObjectName("sample_count")
        bottom_row.addWidget(self._sample_count)

        bottom_row.addStretch()

        self._open_folder_btn = QtWidgets.QPushButton("📂  Open Data Folder")
        self._open_folder_btn.setStyleSheet(f"""
            QPushButton {{
                background: {self._c['panel']};
                border: 1px solid {self._c['border']};
                border-radius: 5px;
                padding: 5px 12px;
                font-size: 12px;
                color: {self._c['text']};
            }}
            QPushButton:hover {{ background: {self._c['tab_hover']}; }}
            QPushButton:disabled {{ color: #aaa; }}
        """)
        self._open_folder_btn.setEnabled(True)
        self._open_folder_btn.clicked.connect(self._open_data_folder)
        bottom_row.addWidget(self._open_folder_btn)

        layout.addLayout(bottom_row)
        return panel

    def _lbl(self, text):
        l = QtWidgets.QLabel(text)
        l.setObjectName("field_label")
        return l

    def _divider(self):
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet("color: #eee; margin: 2px 0;")
        return line

    # ── how captures are saved ───────────────────────────────────────────────

    def showEvent(self, event):
        # The Visualize tab writes the same method setting, so re-read it here
        # rather than trusting whatever this combo was last left on.
        super().showEvent(event)
        self._sync_capture_controls()

    def _sync_capture_controls(self):
        method = get_method()
        idx = self._method_combo.findData(method)
        self._method_combo.blockSignals(True)
        if idx >= 0:
            self._method_combo.setCurrentIndex(idx)
        self._method_combo.blockSignals(False)

        self._flip_check.blockSignals(True)
        self._flip_check.setChecked(get_image_velocity_flipped())
        self._flip_check.blockSignals(False)

        self._noise_check.blockSignals(True)
        self._noise_check.setChecked(get_reduce_noise())
        self._noise_check.blockSignals(False)

        self._sync_capture_visibility()
        self._update_capture_note()
        self._sync_preview_mode()
        if self._ref_preview is not None:
            self._ref_preview.redraw()      # only if the color floor changed

    def _on_capture_setting(self):
        set_method(self._method_combo.currentData())
        set_image_velocity_flipped(self._flip_check.isChecked())
        set_reduce_noise(self._noise_check.isChecked())
        self._sync_capture_visibility()
        self._update_capture_note()
        self._sync_preview_mode()
        if self._ref_preview is not None:
            self._ref_preview.redraw()
        self._refresh_counts()

    def _sync_capture_visibility(self):
        infineon = self._method_combo.currentData() == METHOD_INFINEON
        # The reference drawing has one fixed orientation, so the flip only
        # applies to STFT; the color floor only exists in the reference drawing.
        self._flip_check.setVisible(not infineon)
        self._noise_check.setVisible(infineon)

    def _update_capture_note(self):
        if self._method_combo.currentData() == METHOD_INFINEON:
            note = ("Saved exactly as the reference script draws it, the "
                    "picture shown on the right, and the Test tab reads live "
                    "gestures the same way.")
        else:
            toward = "below" if self._flip_check.isChecked() else "above"
            note = (
                f"Saved as {self._method_combo.currentText()}, with motion "
                f"toward the radar {toward} the center line. The Test tab "
                f"reads live gestures the same way."
            )
        self._capture_note.setText(note)

    def _sync_preview_mode(self):
        """
        Pick how Last Captured Gesture is drawn.

        Infineon SDK captures are drawn by the reference script, the same code
        as the Visualize tab's main view. STFT has no reference equivalent, so
        it keeps the app's own plot, and so does Infineon if the reference view
        cannot be built (matplotlib missing) rather than showing a blank.
        """
        if get_method() == METHOD_INFINEON:
            if self._ref_preview is None:
                from ui.reference_view import ReferenceRecordedView
                self._ref_preview = ReferenceRecordedView()
                self._preview_stack.addWidget(self._ref_preview)
            if self._ref_preview.is_ready:
                self._preview_stack.setCurrentWidget(self._ref_preview)
                return
        self._preview_stack.setCurrentWidget(self._preview_widget)

    def _capture_dir(self):
        """The folder the next capture would write to, or "" if incomplete."""
        name = self._name_input.text().strip()
        label = self._gesture_combo.currentText().strip()
        if not name or not label:
            return ""
        return os.path.join(os.path.expanduser("~"), "SensDSv2_data", name, label)

    def _refresh_capture_warning(self):
        folder = self._capture_dir()
        msg = capture_mismatch(
            folder, self._method_combo.currentData(),
            self._flip_check.isChecked()) if folder else ""
        self._capture_warn.setText(f"⚠  {msg}" if msg else "")
        self._capture_warn.setVisible(bool(msg))

    def _refresh_counts(self):
        # Runs first: _refresh_counts returns early in several places, and the
        # mismatch warning has to be right whichever way it leaves.
        self._refresh_capture_warning()

        name = self._name_input.text().strip()
        base_dir = os.path.join(os.path.expanduser("~"), "SensDSv2_data")

        # Clear previous rows from the grid
        while self._counts_grid.count():
            item = self._counts_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not name:
            self._counts_title.setText("Samples on disk")
            self._counts_empty_lbl.setText("Enter a name above to see counts.")
            self._counts_empty_lbl.setVisible(True)
            return

        self._counts_title.setText(f"Samples on disk:  {name}")
        student_dir = os.path.join(base_dir, name)

        gestures = {}
        if os.path.isdir(student_dir):
            try:
                for gesture in sorted(os.listdir(student_dir)):
                    gpath = os.path.join(student_dir, gesture)
                    if os.path.isdir(gpath):
                        # Each capture writes both sample_NNN.npy and
                        # sample_NNN_raw.npy; counting every .npy would report
                        # twice the number of samples actually collected.
                        count = sum(1 for f in os.listdir(gpath)
                                    if _is_sample_file(f))
                        if count > 0:
                            gestures[gesture] = count
            except OSError:
                pass

        if not gestures:
            self._counts_empty_lbl.setText("No samples collected yet.")
            self._counts_empty_lbl.setVisible(True)
            return

        self._counts_empty_lbl.setVisible(False)
        for row, (gesture, count) in enumerate(gestures.items()):
            name_lbl = QtWidgets.QLabel(gesture)
            name_lbl.setStyleSheet(
                f"font-size: 11px; color: {self._c['subtext']};"
            )
            count_lbl = QtWidgets.QLabel(str(count))
            count_lbl.setStyleSheet(
                f"font-size: 11px; font-weight: bold; color: {self._c['accent']};"
            )
            count_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
            self._counts_grid.addWidget(name_lbl, row, 0)
            self._counts_grid.addWidget(count_lbl, row, 1)

    def on_raw_frame(self, frame):
        if self._worker:
            self._worker.feed_frame(frame)

    def _start_collection(self):
        name = self._name_input.text().strip()
        label = self._gesture_combo.currentText().strip()

        if not name:
            QtWidgets.QMessageBox.warning(self, "Missing Name",
                                          "Please enter a student name.")
            return
        if not label:
            QtWidgets.QMessageBox.warning(self, "Missing Label",
                                          "Please enter a gesture label.")
            return

        self._save_dir = os.path.join(
            os.path.expanduser("~"), "SensDSv2_data", name, label
        )

        # Adding samples that do not match the ones already in the folder is
        # the one mistake here that quietly ruins a dataset, so ask first.
        mismatch = capture_mismatch(
            self._save_dir, get_method(), get_image_velocity_flipped())
        if mismatch:
            answer = QtWidgets.QMessageBox.question(
                self, "Settings Do Not Match",
                f"{mismatch}\n\nCollect anyway?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        os.makedirs(self._save_dir, exist_ok=True)

        # Continue numbering from where we left off instead of restarting at 0.
        import re as _re
        existing_nums = []
        for fname in os.listdir(self._save_dir):
            m = _re.match(r'sample_(\d+)\.npy', fname)
            if m:
                existing_nums.append(int(m.group(1)))
        self._samples_collected = max(existing_nums) if existing_nums else 0

        self._total_samples = self._num_samples.value()
        self._progress_bar.setMaximum(self._total_samples)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(True)
        self._collect_btn.setVisible(False)
        self._stop_btn.setVisible(True)
        offset_note = f"  (continuing from {self._samples_collected})" if self._samples_collected > 0 else ""
        self._status_msg.setText(f"Saving to ~/SensDSv2_data/{name}/{label}/{offset_note}")
        self._status_msg.setStyleSheet("font-size: 11px; color: #888;")

        duration_s = self._duration.value()
        self._worker = CaptureWorker(
            num_samples=self._total_samples,
            duration_s=duration_s,
            delay_s=self._delay.value(),
            num_frames=frames_for(duration_s),     # 52 for "3 s" (core/radar.py)
        )
        self._thread = QtCore.QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.sample_started.connect(self._on_sample_started)
        self._worker.countdown.connect(self._on_countdown)
        self._worker.capturing.connect(self._on_capturing)
        self._worker.capture_progress.connect(self._on_capture_progress)
        self._worker.sample_done.connect(self._on_sample_done)
        self._worker.batch_done.connect(self._on_batch_done)
        self._worker.stopped.connect(self._on_stopped)
        self._thread.start()

    def _stop_collection(self):
        if self._worker:
            self._worker.stop()

    # ── the countdown and capture, big over the preview ──────────────────────
    # Team feedback: the status line at the bottom was too hard to see while
    # collecting, so the countdown (3, 2, 1, orange) and GO! (green, with a
    # bar filling as the frames come in) are also shown big over the picture,
    # with "Sample N of M", as the Maze shows its countdown. The web version
    # does the same.

    def _build_capture_overlay(self):
        ov = QtWidgets.QFrame(self._preview_stack)
        ov.setObjectName("capture_overlay")
        bg = QtGui.QColor(self._c["bg"])
        ov.setStyleSheet(
            f"QFrame#capture_overlay {{ background: rgba({bg.red()}, {bg.green()}, {bg.blue()}, 245);"
            " border-radius: 6px; }")
        ov.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay = QtWidgets.QVBoxLayout(ov)
        lay.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(8)
        self._ov_sample = QtWidgets.QLabel("")
        self._ov_big = QtWidgets.QLabel("")
        self._ov_text = QtWidgets.QLabel("")
        for lbl in (self._ov_sample, self._ov_big, self._ov_text):
            lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(lbl)
        self._ov_bar = QtWidgets.QProgressBar()
        self._ov_bar.setTextVisible(False)
        self._ov_bar.setFixedHeight(14)
        self._ov_bar.setMaximumWidth(420)
        self._ov_bar.setMinimumWidth(240)
        self._ov_bar.setStyleSheet(
            "QProgressBar { background: rgba(0,0,0,30); border: none; border-radius: 7px; }"
            "QProgressBar::chunk { background: #27ae60; border-radius: 7px; }")
        lay.addWidget(self._ov_bar, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        ov.hide()
        self._overlay = ov
        self._ov_sample_text = ""
        self._preview_stack.installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self._preview_stack and event.type() == QtCore.QEvent.Type.Resize:
            self._overlay.setGeometry(self._preview_stack.rect())
            self._style_overlay_text()
        return super().eventFilter(obj, event)

    def _style_overlay_text(self, color=None):
        color = color or getattr(self, "_ov_color", "#e67e22")
        self._ov_color = color
        h = max(200, self._preview_stack.height())
        big = max(72, min(180, h // 3))
        self._ov_sample.setStyleSheet(f"font-size: {max(16, big // 7)}px; font-weight: bold; color: {self._c['subtext']};")
        self._ov_big.setStyleSheet(f"font-size: {big}px; font-weight: bold; color: {color};")
        self._ov_text.setStyleSheet(f"font-size: {max(20, big // 5)}px; font-weight: bold; color: {color};")

    def _show_overlay(self, state, big, text, progress=None):
        self._style_overlay_text("#e67e22" if state == "countdown" else "#27ae60")
        self._ov_sample.setText(self._ov_sample_text)
        self._ov_big.setText(big)
        self._ov_text.setText(text)
        self._ov_bar.setVisible(state == "capture")
        if progress is not None:
            self._ov_bar.setValue(int(round(progress * 100)))
        self._overlay.setGeometry(self._preview_stack.rect())
        self._overlay.show()
        self._overlay.raise_()

    def _hide_overlay(self):
        self._overlay.hide()

    def _on_sample_started(self, number, total):
        self._ov_sample_text = f"Sample {number} of {total}"

    def _on_countdown(self, count):
        self._status_msg.setText(f"Get ready... {count}")
        self._status_msg.setStyleSheet(
            "color: #e67e22; font-size: 22px; font-weight: bold;"
        )
        self._show_overlay("countdown", str(count), "Get ready…")

    def _on_capturing(self):
        self._status_msg.setText("⬤  Perform your gesture NOW!")
        self._status_msg.setStyleSheet(
            "color: #c0392b; font-size: 22px; font-weight: bold;"
        )
        self._ov_bar.setMaximum(100)
        self._show_overlay("capture", "GO!", "Do your gesture now!", 0.0)

    def _on_capture_progress(self, got, wanted):
        if self._overlay.isVisible():
            self._ov_bar.setValue(int(round(100 * got / max(1, wanted))))

    def _on_sample_done(self, spectrogram, n_frames, raw_cube, method=None):
        # The method the worker computed with, which is what these arrays are;
        # the combo could have been changed since the capture started.
        method = method or get_method()
        self._hide_overlay()
        self._samples_collected += 1
        self._progress_bar.setValue(self._samples_collected)
        stem = os.path.join(self._save_dir,
                            f"sample_{self._samples_collected:03d}")

        # --- Save the spectrogram and the raw radar cube ---
        np.save(stem + ".npy", spectrogram)
        np.save(stem + "_raw.npy", raw_cube)
        png_path = stem + ".png"

        if method == METHOD_INFINEON:
            # The training image is the reference drawing itself, made by the
            # same call the Test and VEX AIM tabs make on live frames, so what
            # students see saved is exactly what the model learns from.
            training_image(spectrogram).save(png_path)
            write_capture_info(self._save_dir, method,
                               get_image_velocity_flipped())
            self._sync_preview_mode()
            if self._preview_stack.currentWidget() is self._ref_preview:
                self._ref_preview.show_spectrogram(spectrogram)
        else:
            # --- STFT: the app's own coloring, smoothed and clipped ---
            smoothed = gaussian_filter(
                spectrogram.astype(np.float64), sigma=[2.0, 1.5]
            )
            display = np.clip(smoothed, DB_MIN, DB_MAX).astype(np.float32)

            # spectrogram shape: (freq_bins, n_cols); width = n_cols (time),
            # height = freq_bins (velocity). image_rows() puts the chosen
            # velocity sign at the top and is the same call the Test tab makes,
            # so training and inference always agree.
            freq_bins = display.shape[0]
            normalized = (display - DB_MIN) / (DB_MAX - DB_MIN)
            colored = _apply_jet_colormap(normalized)       # (freq_bins, n_cols, 3)
            colored_rows = image_rows(colored)
            n_cols = colored_rows.shape[1]
            img_raw = QtGui.QImage(
                colored_rows.tobytes(),
                n_cols,
                freq_bins,
                n_cols * 3,
                QtGui.QImage.Format.Format_RGB888,
            )
            # Scale to a consistent landscape size (400×300) for training.
            img_save = img_raw.scaled(
                400, 300,
                QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            img_save.save(png_path)
            write_capture_info(self._save_dir, method,
                               get_image_velocity_flipped())

            # --- Preview ---
            self._sync_preview_mode()
            duration = n_frames * frame_time_for(running_chirp_s())
            n_cols_display = display.shape[1]
            time_scale = duration / n_cols_display
            max_vel = method_max_velocity()
            vel_scale = (2 * max_vel) / freq_bins
            # Mirror the preview too, so what is on screen is what was written
            # to disk. Negating the scale flips the rows and leaves the axis
            # alone.
            if get_image_velocity_flipped():
                vel_scale = -vel_scale

            self._preview_img.setTransform(
                QtGui.QTransform().scale(time_scale, vel_scale).translate(0, -freq_bins / 2)
            )
            self._preview_img.setImage(display.T, autoLevels=False)
            self._preview_plot.setXRange(0, duration, padding=0)
            self._preview_plot.setYRange(-max_vel, max_vel, padding=0)

        self._refresh_counts()
        self._open_folder_btn.setEnabled(True)
        total_in_folder = sum(
            1 for f in os.listdir(self._save_dir) if _is_sample_file(f)
        )
        gesture_label = self._gesture_combo.currentText().strip()
        raw_shape = "x".join(str(d) for d in raw_cube.shape)
        self._sample_count.setText(
            f"#{self._samples_collected} saved  ·  {total_in_folder} total for "
            f"'{gesture_label}'  ·  raw {raw_shape} {raw_cube.dtype}"
        )
        self._status_msg.setText(f"✓ Sample {self._samples_collected} saved.")
        self._status_msg.setStyleSheet(
            "color: #27ae60; font-size: 18px; font-weight: bold;"
        )

    def _on_batch_done(self):
        self._hide_overlay()
        self._cleanup_thread()
        self._status_msg.setText(
            f"✓ All {self._total_samples} samples collected and saved!"
        )
        self._status_msg.setStyleSheet(
            "color: #27ae60; font-size: 13px; font-weight: bold;"
        )
        self._collect_btn.setVisible(True)
        self._stop_btn.setVisible(False)

    def _on_stopped(self):
        self._hide_overlay()
        self._cleanup_thread()
        self._status_msg.setText(
            f"Stopped. {self._samples_collected} samples saved."
        )
        self._status_msg.setStyleSheet("color: #888; font-size: 13px;")
        self._collect_btn.setVisible(True)
        self._stop_btn.setVisible(False)

    def _cleanup_thread(self):
        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
        self._worker = None
        self._progress_bar.setVisible(False)

    def _open_data_folder(self):
        base_dir = os.path.join(os.path.expanduser("~"), "SensDSv2_data")
        os.makedirs(base_dir, exist_ok=True)
        import subprocess, sys
        if sys.platform == "darwin":
            subprocess.Popen(["open", base_dir])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", base_dir])
        else:
            subprocess.Popen(["xdg-open", base_dir])
