import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets
from scipy.ndimage import gaussian_filter

# Pull ground-truth constants directly from the processing module so
# there is only one place to change them.
from core.processing import (
    STFT_NFFT, COLS_PER_FRAME, DB_MIN, DB_MAX,
    MAX_VELOCITY, FRAME_TIME_S,
    get_method, set_method, method_freq_bins, method_cols_per_frame,
    method_max_velocity, METHOD_STFT, METHOD_INFINEON,
    get_dynamic_range_db, set_dynamic_range_db,
)
from ui import app_colors, _scrollable_left, zoom_button_row
from core import range_map as RM

DISPLAY_SECONDS = 5   # seconds of rolling history to show

# ── Derived display constants ─────────────────────────────────────────────────
# Defaults describe the STFT method (the historical behavior):
# COLS_PER_FRAME (= 2) new STFT columns arrive every frame (FRAME_TIME_S,
# 38.4 ms: a frame lasts its 128 chirps of 0.3 ms; it was 0.1 s)
# STFT_NFFT = 1024, STFT_SHIFT = 56, so COLS_PER_FRAME = 128 // 56 = 2
#
# The Infineon SDK method has different dimensions (512 bins, 1 column/frame),
# so the widget rebuilds its buffer and axes via set_method() when it changes.
FREQ_BINS        = STFT_NFFT                              # 1024 Doppler bins
COLS_PER_SECOND  = int(round(COLS_PER_FRAME / FRAME_TIME_S))  # 2/0.0384 = 52 cols/s
BUFFER_WIDTH     = DISPLAY_SECONDS * COLS_PER_SECOND          # 260 cols = 5 s


def _viz_style(c: dict) -> str:
    return f"""
    QWidget#viz_root {{ background: {c['bg']}; }}
    QWidget#left_panel {{
        background: {c['panel']};
        border-right: 1px solid {c['border']};
    }}
    QLabel#heading {{
        font-size: 16px; font-weight: bold; color: {c['accent']};
    }}
    QLabel#field_label {{
        font-size: 12px; font-weight: bold; color: {c['subtext']};
    }}
    QLabel#param_name {{ font-size: 12px; color: {c['text']}; }}
    QLabel#param_value {{
        font-size: 12px; font-weight: bold; color: {c['accent']};
        font-family: Menlo, Consolas, 'DejaVu Sans Mono', 'Liberation Mono', monospace;
    }}
    QLabel#desc {{ font-size: 11px; color: {c['faint']}; }}
    QLabel#readout {{
        font-size: 11px; color: {c['subtext']};
        font-family: Menlo, Consolas, 'DejaVu Sans Mono', 'Liberation Mono', monospace;
        background: {c['bg']};
        border: 1px solid {c['border']};
        border-radius: 5px;
        padding: 8px;
    }}
    QComboBox {{
        border: 1px solid {c['input_border']};
        border-radius: 5px; padding: 5px 8px; font-size: 13px;
        background: {c['input_bg']}; color: {c['text']}; max-height: 30px;
    }}
    QComboBox::drop-down {{ border: none; }}
    QDoubleSpinBox {{
        border: 1px solid {c['input_border']};
        border-radius: 5px; padding: 4px 6px; font-size: 12px;
        background: {c['input_bg']}; color: {c['text']}; max-height: 28px;
    }}
    QDoubleSpinBox:focus {{ border: 1px solid {c['accent']}; }}
    QComboBox QAbstractItemView {{
        background: {c['panel']}; color: {c['text']};
        border: 1px solid {c['border']};
        selection-background-color: {c['accent']}; selection-color: white;
    }}
    QPushButton#preset_btn {{
        background: {c['panel']};
        border: 1px solid {c['input_border']};
        border-radius: 5px; padding: 4px 6px;
        font-size: 11px; color: {c['accent']}; font-weight: bold;
    }}
    QPushButton#preset_btn:hover {{ background: {c['tab_hover']}; }}
    QSlider::groove:horizontal {{
        height: 4px; background: {c['progress_bg']}; border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        width: 13px; margin: -5px 0; border-radius: 6px;
        background: {c['accent']};
    }}
    QSlider::sub-page:horizontal {{
        background: {c['accent']}; border-radius: 2px;
    }}
    """


def make_jet_colormap():
    positions = [0.0, 0.125, 0.375, 0.625, 0.875, 1.0]
    colors = [
        (0,   0,   143, 255),
        (0,   0,   255, 255),
        (0,   255, 255, 255),
        (255, 255, 0,   255),
        (255, 0,   0,   255),
        (128, 0,   0,   255),
    ]
    return pg.ColorMap(positions, colors)


class VisualizeTab(QtWidgets.QWidget):
    """
    The Visualize tab: a live SpectrogramWidget plus a parameters panel.

    The panel is the tuning surface for students working out what a spectrogram
    should look like. Axis controls are view-only and instant; the image
    controls affect how the data is mapped to color.

    Switching method changes the representation everywhere — live view,
    collected training PNGs, and inference input — because all three route
    through core.processing.
    """

    _METHODS = [
        (METHOD_STFT,
         "STFT (original)",
         "Concatenates every chirp into one slow-time signal, sums a fixed "
         "upper-half range window, then slides a 256-sample Hanning STFT.\n"
         "1024 Doppler bins x ~2 columns per frame. MTI clutter filter.\n"
         "This is what all existing trained models were built on."),
        (METHOD_INFINEON,
         "Infineon SDK",
         "Builds a full Range-Doppler Map per frame, tracks the most energetic "
         "range bin (median-smoothed), and emits that Doppler slice.\n"
         "512 Doppler bins x 1 column per frame. No MTI; range tracking "
         "rejects clutter instead.\n"
         "Retrain before using a model with this representation."),
    ]

    # Velocity presets: hand gestures sit well inside the radar's Nyquist limit.
    _VEL_PRESETS = [("Gestures", 1.5), ("Wide", 3.0), ("Full", None)]

    # Fixed sizes are matplotlib figure inches at 100 dpi, so they match a
    # figsize=(w, h) figure pixel for pixel.
    _PLOT_SIZES = [
        ("Fill window", None),
        ("Square  6.4 x 6.4 in", (640, 640)),
        ("Wide  6.4 x 4.8 in", (640, 480)),
        ("Large square  9 x 9 in", (900, 900)),
    ]

    method_changed = QtCore.pyqtSignal(str)
    reference_opened = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._c = app_colors()
        self.setObjectName("viz_root")
        self.setStyleSheet(_viz_style(self._c))

        self._reference = None
        self._range_view = None

        # Built first: the panel reads its slider limits off the widget.
        self.spectrogram = SpectrogramWidget()

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_panel())

        # Spectrogram plus its zoom controls.
        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 8, 6)
        rlay.setSpacing(4)
        # Stretches on both sides so a size-capped plot sits centred rather
        # than pinned to the top-left corner of the pane.
        self._plot_row = QtWidgets.QHBoxLayout()
        self._plot_row.setContentsMargins(0, 0, 0, 0)
        self._plot_row.setSpacing(8)
        self._plot_row.addStretch()
        self._plot_row.addWidget(self.spectrogram, 1)
        self._plot_row.addStretch()
        rlay.addLayout(self._plot_row, 1)
        self._zoom_row = zoom_button_row(
            self.spectrogram._plot, self._c,
            on_reset=self.spectrogram.reset_view,
            reset_tip="Back to the slider settings",
        )
        rlay.addWidget(self._zoom_row)

        # Rebuilding the reference plot means a new matplotlib figure, so a
        # dragged time slider waits for it to settle rather than rebuilding on
        # every tick.
        self._ref_rebuild = QtCore.QTimer(self)
        self._ref_rebuild.setSingleShot(True)
        self._ref_rebuild.setInterval(300)
        self._ref_rebuild.timeout.connect(self._rebuild_reference)
        outer.addWidget(right, 1)

        self._sync_method_widgets()
        self._update_readout()
        RM.on_settings_changed(self._on_range_settings)

    # ── panel ────────────────────────────────────────────────────────────────

    def _build_panel(self):
        panel = QtWidgets.QWidget()
        panel.setObjectName("left_panel")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(8)

        heading = QtWidgets.QLabel("Visualize")
        heading.setObjectName("heading")
        layout.addWidget(heading)
        layout.addWidget(self._divider())

        # ── view: Doppler spectrogram or range map ───────────────────────────
        layout.addWidget(self._lbl("View"))
        self._view_combo = QtWidgets.QComboBox()
        self._view_combo.addItem("Doppler spectrogram", "doppler")
        self._view_combo.addItem("Range map", "range")
        self._view_combo.setToolTip(
            "Doppler spectrogram: speed toward or away from the radar over time.\n"
            "Range map: how far away things are over time (range_map_live.py).")
        self._view_combo.currentIndexChanged.connect(self._on_view_changed)
        layout.addWidget(self._view_combo)
        layout.addWidget(self._build_range_opts())
        layout.addWidget(self._divider())

        # ── method ───────────────────────────────────────────────────────────
        self._method_lbl = self._lbl("Spectrogram Method")
        layout.addWidget(self._method_lbl)
        self._combo = QtWidgets.QComboBox()
        current = get_method()
        for i, (key, label, tip) in enumerate(self._METHODS):
            self._combo.addItem(label, key)
            self._combo.setItemData(i, tip, QtCore.Qt.ItemDataRole.ToolTipRole)
            if key == current:
                self._combo.setCurrentIndex(i)
        self._combo.currentIndexChanged.connect(self._on_method_changed)
        layout.addWidget(self._combo)

        self._desc = QtWidgets.QLabel()
        self._desc.setObjectName("desc")
        self._desc.setWordWrap(True)
        layout.addWidget(self._desc)

        layout.addWidget(self._divider())

        # ── axes ─────────────────────────────────────────────────────────────
        axes_lbl = self._lbl("Display Axes")
        layout.addWidget(axes_lbl)

        max_v = self.spectrogram.max_velocity()
        vmin0, vmax0 = self.spectrogram.velocity_limits()

        # Controls that only reach the SensDS view are built into containers,
        # so they can be hidden together while the reference script is the
        # main view and they would do nothing. See _sync_main_view().
        panel_layout = layout
        self._sensds_axes = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self._sensds_axes)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLabel("Velocity range (Y)")
        name.setObjectName("param_name")
        head.addWidget(name)
        head.addStretch()
        self._vel_value = QtWidgets.QLabel()
        self._vel_value.setObjectName("param_value")
        head.addWidget(self._vel_value)
        layout.addLayout(head)

        tip = ("Type the exact velocity limits to display, in m/s.\n\n"
               "The radar measures up to +/-%.2f m/s, but hand gestures only\n"
               "reach about +/-1.5 m/s, so most of the axis is empty at full\n"
               "range. The two ends are independent, so an asymmetric window\n"
               "such as -0.5 to 3.0 can be used when a gesture sits mostly on\n"
               "one side of zero.\n\n"
               "View only: no data is discarded and nothing is recomputed."
               % max_v)

        vel_row = QtWidgets.QHBoxLayout()
        vel_row.setSpacing(6)
        self._vel_min_box = self._vel_spin(-max_v, max_v, vmin0, tip)
        self._vel_max_box = self._vel_spin(-max_v, max_v, vmax0, tip)
        for label, box in (("Min", self._vel_min_box), ("Max", self._vel_max_box)):
            cap = QtWidgets.QLabel(label)
            cap.setObjectName("desc")
            vel_row.addWidget(cap)
            vel_row.addWidget(box, 1)
        layout.addLayout(vel_row)

        self._vel_min_box.valueChanged.connect(self._on_vel_limits_changed)
        self._vel_max_box.valueChanged.connect(self._on_vel_limits_changed)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(4)
        for name, value in self._VEL_PRESETS:
            btn = QtWidgets.QPushButton(name)
            btn.setObjectName("preset_btn")
            v = max_v if value is None else value
            btn.setToolTip(f"Set the velocity axis to +/-{v:.2f} m/s")
            btn.clicked.connect(lambda _, val=v: self._set_vel(val))
            preset_row.addWidget(btn)
        layout.addLayout(preset_row)
        layout = panel_layout
        layout.addWidget(self._sensds_axes)

        self._time_slider, self._time_value = self._slider_row(
            layout, "Time window (X)",
            lo=1, hi=60, init=int(round(self.spectrogram.time_window())),
            tip=("Seconds of history shown across the X axis.\n\n"
                 "This also controls how fine the image looks: the radar\n"
                 "produces a fixed number of columns per second, so a short\n"                 "window spreads few columns over the full width and looks\n"
                 "blocky. Increase it for a finer picture.\n\n"
                 "Changing this resizes the scroll buffer, so the current\n"
                 "history clears and refills at the incoming frame rate."),
            on_change=self._on_time_changed,
        )

        self._flip_check = QtWidgets.QCheckBox("Flip velocity axis")
        self._flip_check.setToolTip(
            "Mirror the image vertically, leaving the axis numbers alone.\n\n"
            "The reference script draws with origin=\"upper\", so its Doppler\n"
            "bin 0 (the most negative bin after fftshift) lands at the top of\n"
            "its plot, where its own axis reads +6.19 m/s. A hand moving\n"
            "toward the radar therefore shows as negative there.\n\n"
            "This app draws bin 0 at the bottom, which agrees with its axis.\n"
            "Turn this on to sit the same way up as the reference for a\n"
            "side-by-side comparison. This live view only: the data, every\n"
            "measurement and the saved samples are unchanged. To change how\n"
            "samples are saved, use the Collect tab's own flip."
        )
        self._flip_check.toggled.connect(self._on_flip_toggled)
        layout.addWidget(self._flip_check)

        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        nm = QtWidgets.QLabel("Plot size")
        nm.setObjectName("param_name")
        head.addWidget(nm)
        head.addStretch()
        layout.addLayout(head)

        self._size_combo = QtWidgets.QComboBox()
        for label, value in self._PLOT_SIZES:
            self._size_combo.addItem(label, value)
        self._size_combo.setToolTip(
            "How large the spectrogram is drawn.\n\n"
            "Fill window uses all available space. The fixed sizes match a\n"
            "matplotlib figure of the same inches at 100 dpi, so a 6.4 x 6.4\n"
            "square here is the same size as figsize=(6.4, 6.4) there.\n\n"
            "A smaller plot spreads the same columns over fewer pixels, which\n"
            "also makes the image look less coarse."
        )
        self._size_combo.currentIndexChanged.connect(self._on_size_changed)
        layout.addWidget(self._size_combo)

        self._alongside_check = QtWidgets.QCheckBox("Show SensDS view alongside")
        self._alongside_check.setToolTip(
            "Also show the app's own adjustable view beside the reference,\n"
            "fed the same radar frames, so any difference between them is in\n"
            "the code and not the data. The velocity range, flip, noise floor\n"
            "and smoothing controls appear with it, since they only reach\n"
            "that view."
        )
        self._alongside_check.toggled.connect(self._sync_main_view)
        layout.addWidget(self._alongside_check)

        from core.reference_image import get_reduce_noise
        self._ref_noise_check = QtWidgets.QCheckBox("Reduce noise")
        self._ref_noise_check.setChecked(get_reduce_noise())
        self._ref_noise_check.setToolTip(
            "Lower the reference plot's color floor (jet_vmin) from -20 to\n"
            "-50 dB.\n\n"
            "When nothing in view reaches -20 dB, as when nobody is moving,\n"
            "the reference script falls back to a floor 40 dB below the\n"
            "brightest point and the background fills with noise. At -50 dB\n"
            "a still scene stays dark and gestures show more faint detail.\n\n"
            "Shared with the Collect tab: it also changes the saved training\n"
            "images and what the model is shown live."
        )
        self._ref_noise_check.toggled.connect(self._on_ref_noise_toggled)
        layout.addWidget(self._ref_noise_check)

        # Only used to report a reference view that failed to start.
        self._main_note = QtWidgets.QLabel("")
        self._main_note.setObjectName("desc")
        self._main_note.setWordWrap(True)
        layout.addWidget(self._main_note)

        # The Image controls only reach the SensDS view as well. The divider
        # goes in with them so a hidden group leaves no stray rule behind.
        self._sensds_image = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self._sensds_image)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self._divider())

        # ── image ────────────────────────────────────────────────────────────
        layout.addWidget(self._lbl("Image"))

        self._noise_lbl_row = QtWidgets.QWidget()
        nrow = QtWidgets.QVBoxLayout(self._noise_lbl_row)
        nrow.setContentsMargins(0, 0, 0, 0)
        nrow.setSpacing(8)
        self._noise_slider, self._noise_value = self._slider_row(
            nrow, "Noise floor",
            lo=10, hi=60, init=int(round(get_dynamic_range_db())),
            tip=("Dynamic range shown, in dB below the strongest return.\n"
                 "This is the vmin term from the reference script: "
                 "vmin = vmax - N.\n\n"
                 "Lower  -> darker background, only the strongest motion "
                 "survives\n"
                 "Higher -> more of the noise floor becomes visible\n\n"
                 "Tune with the radar connected and no gesture happening:\n"
                 "reduce it until the background goes uniformly dark blue."),
            on_change=self._on_noise_changed, suffix=" dB",
        )
        layout.addWidget(self._noise_lbl_row)

        self._smooth_slider, self._smooth_value = self._slider_row(
            layout, "Smoothing",
            lo=0, hi=30, init=15,
            tip=("Gaussian blur applied to the displayed image.\n"
                 "0 shows the raw bins; higher values look smoother but\n"
                 "blur fine Doppler detail."),
            on_change=self._on_smooth_changed, scale=10.0,
        )
        layout = panel_layout
        layout.addWidget(self._sensds_image)

        layout.addStretch()

        # ── derived readout ──────────────────────────────────────────────────
        layout.addWidget(self._divider())
        self._readout = QtWidgets.QLabel()
        self._readout.setObjectName("readout")
        self._readout.setWordWrap(True)
        layout.addWidget(self._readout)

        return _scrollable_left(panel, width=300)

    def _build_range_opts(self):
        """MTI on or off and the distance shown, for the range map (shared with Curve Fit)."""
        box = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        desc = QtWidgets.QLabel(f"512 range bins, 0 to {RM.RANGE_MAX_M} m")
        desc.setObjectName("desc")
        lay.addWidget(desc)
        self._mti_check = QtWidgets.QCheckBox("MTI filter (show only moving things)")
        self._mti_check.setToolTip(
            "MTI (moving target indication) removes everything that stands still,\n"
            "such as walls and furniture, so only moving things show up.\n"
            "Off: the raw range profile, still objects included.\n"
            "Changing it restarts the picture.")
        self._mti_check.toggled.connect(lambda on: RM.set_settings(mti=on))
        lay.addWidget(self._mti_check)
        name = QtWidgets.QLabel("Distance shown (Y)")
        name.setObjectName("param_name")
        lay.addWidget(name)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        tip = ("The part of the range axis to draw, in metres from the radar\n"
               f"(0 to {RM.RANGE_MAX_M} m). The colours are scaled to what is inside it.")
        self._dist_from = self._vel_spin(0.0, RM.RANGE_MAX_M - 0.1, 0.0, tip)
        self._dist_to = self._vel_spin(0.1, RM.RANGE_MAX_M, RM.RANGE_MAX_M, tip)
        for label, spin in (("From", self._dist_from), ("To", self._dist_to)):
            cap = QtWidgets.QLabel(label)
            cap.setObjectName("desc")
            row.addWidget(cap)
            row.addWidget(spin, 1)
        reset = QtWidgets.QPushButton("Reset")
        reset.setObjectName("preset_btn")
        reset.setToolTip(f"Show the whole range, 0 to {RM.RANGE_MAX_M} m")
        reset.clicked.connect(lambda: RM.set_settings(min_m=0.0, max_m=RM.RANGE_MAX_M))
        row.addWidget(reset)
        lay.addLayout(row)
        apply = lambda _=None: RM.set_settings(min_m=self._dist_from.value(), max_m=self._dist_to.value())
        self._dist_from.valueChanged.connect(apply)
        self._dist_to.valueChanged.connect(apply)
        self._range_opts = box
        self._sync_range_inputs()
        return box

    def _sync_range_inputs(self):
        s = RM.get_settings()
        for w, v in ((self._mti_check, s["mti"]), (self._dist_from, s["min"]), (self._dist_to, s["max"])):
            w.blockSignals(True)
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(v)
            else:
                w.setValue(v)
            w.blockSignals(False)

    def _on_range_settings(self, settings, changed):
        try:
            self._sync_range_inputs()
        except RuntimeError:
            RM.remove_listener(self._on_range_settings)
            return
        if changed["mti"] and self._range_view is not None:
            self._close_range()          # a new mode means a new processor
            self._sync_main_view()
        else:
            self._update_readout()

    def _on_view_changed(self, _=None):
        self._sync_main_view()

    def _slider_row(self, parent_layout, title, lo, hi, init, tip,
                    on_change, scale=1.0, suffix=""):
        """Label + value readout + slider. Returns (slider, value_label)."""
        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLabel(title)
        name.setObjectName("param_name")
        head.addWidget(name)
        head.addStretch()
        value = QtWidgets.QLabel()
        value.setObjectName("param_value")
        head.addWidget(value)
        parent_layout.addLayout(head)

        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(init)
        slider.setToolTip(tip)
        slider.valueChanged.connect(on_change)
        parent_layout.addWidget(slider)

        slider.setProperty("scale", scale)
        slider.setProperty("suffix", suffix)
        return slider, value

    def _lbl(self, text):
        lbl = QtWidgets.QLabel(text)
        lbl.setObjectName("field_label")
        return lbl

    def _divider(self):
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {self._c['divider']}; margin: 2px 0;")
        return line

    # ── handlers ─────────────────────────────────────────────────────────────

    def _vel_spin(self, lo, hi, init, tip):
        box = QtWidgets.QDoubleSpinBox()
        box.setDecimals(2)
        box.setSingleStep(0.1)
        box.setRange(lo, hi)
        box.setValue(init)
        box.setToolTip(tip)
        box.setKeyboardTracking(False)   # apply on Enter / focus-out, not per digit
        box.setMaximumWidth(82)          # keeps the pair inside the 300 px panel
        return box

    def _set_vel(self, value):
        """Symmetric preset helper."""
        self._apply_vel_limits(-abs(value), abs(value))

    def _apply_vel_limits(self, vmin, vmax):
        self.spectrogram.set_velocity_limits(vmin, vmax)
        lo, hi = self.spectrogram.velocity_limits()
        for box, v in ((self._vel_min_box, lo), (self._vel_max_box, hi)):
            box.blockSignals(True)
            box.setValue(v)
            box.blockSignals(False)
        self._vel_value.setText(f"{lo:.2f} .. {hi:.2f} m/s")
        self._update_readout()

    def _on_vel_limits_changed(self, _=None):
        # The widget clamps and enforces a minimum span; echo whatever it
        # settled on back into the boxes so they never disagree with the plot.
        self._apply_vel_limits(self._vel_min_box.value(),
                               self._vel_max_box.value())

    def _on_time_changed(self, raw):
        self.spectrogram.set_time_window(float(raw))
        self._time_value.setText(f"{raw} s")
        if self._reference is not None or self._range_view is not None:
            self._ref_rebuild.start()
        self._update_readout()

    def _on_noise_changed(self, raw):
        set_dynamic_range_db(float(raw))
        self._noise_value.setText(f"-{raw} dB")

    def _on_smooth_changed(self, raw):
        self.spectrogram.set_smoothing(raw / 10.0)
        self._smooth_value.setText("off" if raw == 0 else f"{raw / 10.0:.1f}")

    def _on_flip_toggled(self, on: bool):
        self.spectrogram.set_velocity_flipped(on)
        self._sync_main_view()     # refreshes the orientation tip and readout

    # ── main view: the reference script, or SensDS ──────────────────────────

    def _sync_main_view(self, *_):
        """
        Decide which view fills the plot area.

        Infineon SDK: the reference script's live plot is the main view, drawn
        exactly as written. The SensDS view is optional, beside it for
        comparison, and the controls that only reach the SensDS view are hidden
        while it is. STFT has no reference equivalent, so SensDS only.
        """
        range_view = self._view_combo.currentData() == "range"
        infineon = self._combo.currentData() == METHOD_INFINEON
        unavailable = False
        if range_view:
            self._close_reference()
            self._open_range()
            if self._range_view is not None and not self._range_view.is_ready:
                self._close_range()
                unavailable = True
        elif infineon:
            self._close_range()
            self._open_reference()
            if self._reference is not None and not self._reference.is_ready:
                # matplotlib missing, or the figure failed to build.
                self._close_reference()
                unavailable = True
        else:
            self._close_reference()
            self._close_range()

        ref_main = self._reference is not None
        range_main = self._range_view is not None
        show_sensds = (not ref_main and not range_main) or (ref_main and self._alongside_check.isChecked())
        for w in (self.spectrogram, self._zoom_row, self._sensds_axes,
                  self._flip_check, self._sensds_image):
            w.setVisible(show_sensds)
        for w in (self._method_lbl, self._combo, self._desc):
            w.setVisible(not range_view)
        self._range_opts.setVisible(range_view)
        self._alongside_check.setVisible(ref_main)
        self._ref_noise_check.setVisible(ref_main or range_main)

        if unavailable:
            note = ("The %s could not start (it needs matplotlib), so the "
                    "SensDS view is shown instead."
                    % ("range map" if range_view else "reference view"))
        else:
            note = ""
        self._main_note.setText(note)
        self._main_note.setVisible(bool(note))
        self._apply_plot_size()
        self._update_readout()

    def _reference_history_frames(self) -> int:
        # Cover the same seconds as the time window, at the radar's frame rate
        # (num_chirps x chirp per frame: about 26 per second, 39 with the
        # previous chirp; it was 10).
        from core.radar import current_frame_s
        return max(10, int(round(self.spectrogram.time_window() / current_frame_s())))

    def _open_reference(self):
        if self._reference is not None:
            return
        from ui.reference_view import ReferenceSpectrogramView
        from core.reference_image import current_jet_vmin
        self._reference = ReferenceSpectrogramView(
            history_length=self._reference_history_frames(),
            jet_vmin=current_jet_vmin())
        self._reference.error.connect(self._on_reference_error)
        # Index 1 is just after the leading stretch: the main view sits on the
        # left, with the SensDS view beside it when that is switched on.
        self._plot_row.insertWidget(1, self._reference, 1)
        self.reference_opened.emit()

    def _open_range(self):
        if self._range_view is not None:
            return
        from ui.range_map_view import RangeMapView
        self._range_view = RangeMapView(history_length=self._reference_history_frames())
        self._range_view.error.connect(self._on_reference_error)
        self._plot_row.insertWidget(1, self._range_view, 1)

    def _close_range(self):
        if self._range_view is None:
            return
        self._range_view.shutdown()
        self._plot_row.removeWidget(self._range_view)
        self._range_view.deleteLater()
        self._range_view = None

    def _close_reference(self):
        if self._reference is None:
            return
        self._reference.shutdown()
        self._plot_row.removeWidget(self._reference)
        self._reference.deleteLater()
        self._reference = None

    def _rebuild_reference(self):
        # history_length is fixed at construction, so a new time window means
        # a new plot. Deferred by _ref_rebuild so a dragged slider rebuilds once.
        if self._reference is None and self._range_view is None:
            return
        self._close_reference()
        self._close_range()
        self._sync_main_view()

    def on_radar_chirp_changed(self, mode: str):
        # The plots' speed range and history (frames per second) are fixed
        # when they are built, so rebuild them.
        if self._reference is not None or self._range_view is not None:
            self._close_reference()
            self._close_range()
            self._sync_main_view()
        self._update_readout()

    def _on_ref_noise_toggled(self, on: bool):
        from core.reference_image import set_reduce_noise
        set_reduce_noise(on)
        # jet_vmin is fixed when the reference plot is built, so rebuild it.
        if self._reference is not None:
            self._close_reference()
        self._close_range()
        self._sync_main_view()

    def _on_reference_error(self, msg: str):
        self._main_note.setText(f"Reference view error: {msg.splitlines()[0]}")
        self._main_note.setVisible(True)

    def on_raw_frame(self, frame):
        """Radar frames arrive here so the reference view can consume them."""
        # Frames reach every tab while the radar streams, including while the
        # Collect tab is open. Processing them for a plot nobody can see costs
        # about a tenth of a core for nothing.
        if self._reference is not None and self.isVisible():
            self._reference.on_raw_frame(frame)
        if self._range_view is not None and self.isVisible():
            self._range_view.on_raw_frame(frame)

    def stop_if_running(self):
        """Tear down the reference view's worker thread and figure."""
        self._ref_rebuild.stop()
        self._close_reference()
        self._close_range()

    def showEvent(self, event):
        super().showEvent(event)
        # The Collect tab can change the method too. Without this the combo,
        # the SensDS buffer and the main view all stay on the old method, and
        # SpectrogramWidget.update_frame drops every batch as the wrong shape:
        # a live view that silently stops moving.
        method = get_method()
        if self._combo.currentData() != method:
            idx = self._combo.findData(method)
            if idx >= 0:
                self._combo.setCurrentIndex(idx)     # runs _on_method_changed
        # Reduce noise is shared with the Collect tab for the same reason.
        from core.reference_image import get_reduce_noise
        if self._ref_noise_check.isChecked() != get_reduce_noise():
            self._ref_noise_check.setChecked(get_reduce_noise())  # rebuilds
        self._sync_range_inputs()

    def _on_size_changed(self):
        self._apply_plot_size()

    def _apply_plot_size(self):
        size = self._size_combo.currentData()
        big = 16777215      # Qt's QWIDGETSIZE_MAX
        w, h = (big, big) if size is None else size
        # Maximum, not fixed, so the plot still shrinks on a small screen
        # instead of forcing the window wider than it fits.
        for view in (self.spectrogram, self._reference, self._range_view):
            if view is not None:
                view.setMaximumSize(w, h)

    def _on_method_changed(self):
        key = self._combo.currentData()
        set_method(key)
        self.spectrogram.set_method(key)
        self._sync_method_widgets()
        self._update_readout()
        self.method_changed.emit(key)

    def _sync_method_widgets(self):
        key = self._combo.currentData()
        if key == METHOD_INFINEON:
            self._desc.setText(
                "512 bins x 1 col/frame  ·  range tracked  ·  retrain models"
            )
        else:
            self._desc.setText(
                "1024 bins x 2 cols/frame  ·  MTI filtered  ·  current models"
            )
        # The noise floor only affects the Infineon color mapping.
        self._noise_lbl_row.setVisible(key == METHOD_INFINEON)

        # Nyquist differs slightly between methods; keep the boxes in range.
        max_v = self.spectrogram.max_velocity()
        lo, hi = self.spectrogram.velocity_limits()
        for box, v in ((self._vel_min_box, lo), (self._vel_max_box, hi)):
            box.blockSignals(True)
            box.setRange(-max_v, max_v)
            box.setValue(v)
            box.blockSignals(False)

        # Refresh every value label to whatever the widget actually holds.
        self._vel_value.setText(f"{lo:.2f} .. {hi:.2f} m/s")
        self._time_value.setText(f"{int(self.spectrogram.time_window())} s")
        self._noise_value.setText(f"-{self._noise_slider.value()} dB")
        sm = self._smooth_slider.value()
        self._smooth_value.setText("off" if sm == 0 else f"{sm / 10.0:.1f}")

        # The reference script is the Infineon SDK implementation, so the
        # method also decides which view fills the plot area.
        self._sync_main_view()

    def _update_readout(self):
        from core.radar import current_frame_s
        rv = self._range_view
        if rv is not None:
            s = RM.get_settings()
            frames = rv.history_length
            self._readout.setText(
                f"Drawn by       range_map_live.py\n"
                f"Antenna        {RM.ANTENNA}\n"
                f"Mode           {'MTI (moving only)' if rv.mode == 'mti' else 'raw (no MTI)'}\n"
                f"History        {frames} frames ({frames * current_frame_s():.0f} s)\n"
                f"Range          0 to {RM.RANGE_MAX_M} m, 512 bins\n"
                f"Shown          {s['min']:.2f} to {s['max']:.2f} m\n"
                f"Color floor    {rv.jet_vmin:.0f} dB (jet_vmin)\n"
                f"Redraw         {rv.redraws_per_second:.0f} per second"
            )
            return
        ref = self._reference
        if ref is not None:
            from core.reference_image import REF_ANTENNA
            from core.radar import current_max_speed, radar_chirp
            frames = ref.history_length
            chirp_note = " (previous chirp)" if radar_chirp() == "previous" else ""
            # Same column layout as the SensDS readout below; kept short
            # because long lines push the 300 px panel wider than it is.
            self._readout.setText(
                f"Drawn by       reference script\n"
                f"Antenna        {REF_ANTENNA}\n"
                f"History        {frames} frames ({frames * current_frame_s():.0f} s)\n"
                f"Velocity       +/-{current_max_speed():.2f} m/s{chirp_note}\n"
                f"Color floor    {ref.jet_vmin:.0f} dB (jet_vmin)\n"
                f"Redraw         {ref.redraws_per_second:.0f} per second\n"
                f"Toward radar   below the center"
            )
            return
        sp = self.spectrogram
        cps = sp.columns_per_second()
        bins = sp.freq_bins()
        vis = sp.visible_bins()
        vel_per_bin = (2 * sp.max_velocity()) / bins
        # Kept short: long lines here push the 300 px panel wider than it is.
        self._readout.setText(
            f"Doppler bins   {vis} of {bins} ({vis / bins:.0%})\n"
            f"Time step      {1000.0 / cps:.0f} ms/column\n"
            f"Velocity step  {vel_per_bin:.3f} m/s/bin\n"
            f"Screen width   {int(round(sp.time_window() * cps))} columns\n"
            f"Velocity up    {'negative (reference)' if sp.velocity_flipped() else 'positive'}"
        )

    # Convenience passthrough so main_window can keep calling update_frame
    def update_frame(self, batch):
        self.spectrogram.update_frame(batch)


class SpectrogramWidget(pg.GraphicsLayoutWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._method = get_method()
        self._display_seconds = float(DISPLAY_SECONDS)
        self._smoothing = 1.5
        self._apply_method_dims()
        # Independent limits, not a symmetric +/- range: a push sits mostly
        # on one side of zero, so an asymmetric window can use the whole plot.
        self._vel_min = -self._max_vel
        self._vel_max = self._max_vel
        # Draw the Doppler bins bottom-up (positive velocity at the top) or
        # top-down. See set_velocity_flipped().
        self._vel_flipped = False
        self._col = 0
        self._setup_plot()

    # ── method-dependent geometry ─────────────────────────────────────────────

    def _apply_method_dims(self):
        """Recompute buffer size / axis scaling for the active method."""
        self._freq_bins = method_freq_bins(self._method)
        cols_per_frame  = method_cols_per_frame(self._method)
        self._max_vel   = method_max_velocity(self._method)
        from core.radar import current_frame_s     # the radar's, per chirp
        self._cols_per_second = max(1, int(round(cols_per_frame / current_frame_s())))
        self._width     = max(2, int(round(self._display_seconds
                                           * self._cols_per_second)))
        self._buffer    = np.full((self._freq_bins, self._width),
                                  DB_MIN, dtype=np.float32)

    def set_method(self, method: str):
        """
        Switch representation live.  Rebuilds the rolling buffer and rescales
        the axes, since the two methods differ in both bin count and columns
        per frame (1024 x 2/frame for STFT vs 512 x 1/frame for Infineon SDK).
        """
        if method == self._method:
            return
        prev_max = self._max_vel
        self._method = method
        self._apply_method_dims()
        # Keep the user's zoom across the switch; the two methods have slightly
        # different Nyquist limits, so clamp rather than reset. A window that
        # was at full range stays at full range.
        was_full = (self._vel_min <= -prev_max + 1e-6
                    and self._vel_max >= prev_max - 1e-6)
        if was_full:
            self._vel_min, self._vel_max = -self._max_vel, self._max_vel
        else:
            self._vel_min = max(-self._max_vel, self._vel_min)
            self._vel_max = min(self._max_vel, self._vel_max)
        self._col = 0
        self._rescale_axes()
        self._img.setImage(self._buffer.T, autoLevels=False)

    # ── adjustable display parameters ────────────────────────────────────────

    def set_velocity_flipped(self, flipped: bool):
        """
        Mirror the image vertically without touching the axis labels.

        The reference script draws its spectrogram with origin="upper", which
        puts Doppler bin 0 — the most negative bin after fftshift — at the top
        of the plot, where its own axis reads +6.19 m/s. So a hand approaching
        the radar appears there as negative. This app draws bin 0 at the
        bottom, which agrees with its axis.

        Turning this on mirrors this view to sit the same way up as the
        reference, for side-by-side comparison. It changes only how the rows
        are drawn: the data, the axis numbers and every measurement are
        untouched.
        """
        flipped = bool(flipped)
        if flipped == self._vel_flipped:
            return
        self._vel_flipped = flipped
        self._rescale_axes()

    def velocity_flipped(self) -> bool:
        return self._vel_flipped

    _MIN_VEL_SPAN = 0.2      # m/s; keeps the axis from collapsing

    def set_velocity_limits(self, vmin: float, vmax: float):
        """
        Set the velocity (Y) axis to an explicit vmin..vmax in m/s.

        View-only: the buffer still holds every Doppler bin, so this is instant
        and never discards data. Values are clamped to the radar's Nyquist
        limit, and a minimum span is enforced so the axis cannot collapse.
        """
        lim = self._max_vel
        vmin = max(-lim, min(float(vmin), lim))
        vmax = max(-lim, min(float(vmax), lim))
        if vmax - vmin < self._MIN_VEL_SPAN:
            vmax = min(lim, vmin + self._MIN_VEL_SPAN)
            if vmax - vmin < self._MIN_VEL_SPAN:
                vmin = max(-lim, vmax - self._MIN_VEL_SPAN)
        self._vel_min, self._vel_max = vmin, vmax
        self._plot.setYRange(vmin, vmax, padding=0)

    def set_velocity_range(self, vmax: float):
        """Convenience for a symmetric window: -vmax .. +vmax."""
        v = abs(float(vmax))
        self.set_velocity_limits(-v, v)

    def velocity_limits(self):
        return self._vel_min, self._vel_max

    def velocity_range(self) -> float:
        """Half-span, for callers that only care how wide the window is."""
        return (self._vel_max - self._vel_min) / 2.0

    def max_velocity(self) -> float:
        return self._max_vel

    def set_time_window(self, seconds: float):
        """
        Set how many seconds of history the X axis shows.

        Unlike the velocity zoom this resizes the rolling buffer, so the
        existing history is dropped and refills at the incoming frame rate.
        """
        seconds = max(1.0, float(seconds))
        if abs(seconds - self._display_seconds) < 1e-6:
            return
        self._display_seconds = seconds
        self._apply_method_dims()
        self._col = 0
        self._rescale_axes()
        self._img.setImage(self._buffer.T, autoLevels=False)

    def time_window(self) -> float:
        return self._display_seconds

    def set_smoothing(self, sigma: float):
        """Gaussian blur applied to the displayed image; 0 disables it."""
        self._smoothing = max(0.0, float(sigma))

    def columns_per_second(self) -> int:
        return self._cols_per_second

    def freq_bins(self) -> int:
        return self._freq_bins

    def visible_bins(self) -> int:
        """How many Doppler bins fall inside the current velocity zoom."""
        span = self._vel_max - self._vel_min
        frac = span / (2 * self._max_vel) if self._max_vel else 1.0
        return max(1, int(round(self._freq_bins * frac)))

    def reset_view(self):
        """Restore the axes to the current slider settings."""
        self._rescale_axes()

    def _rescale_axes(self):
        time_scale = self._display_seconds / self._width
        vel_scale  = (2 * self._max_vel) / self._freq_bins
        if self._vel_flipped:
            vel_scale = -vel_scale     # mirror the rows, leave the axis alone
        self._img.setTransform(
            QtGui.QTransform().scale(time_scale, vel_scale)
                              .translate(0, -self._freq_bins / 2)
        )
        self._plot.setXRange(0, self._display_seconds, padding=0)
        self._plot.setYRange(self._vel_min, self._vel_max, padding=0)

    def _setup_plot(self):
        self.setBackground('#00008F')
        # pyqtgraph's ImageItem sets no smoothing hint, so it draws each cell as
        # a hard block. matplotlib's imshow interpolates by default, which is
        # why the same data looks smoother there. Turn interpolation on so a
        # coarse column count reads as a continuous field rather than a grid.
        self.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        plot = self.addPlot()
        self._plot = plot
        plot.setLabel('left', 'Velocity', units='m/s')
        plot.setLabel('bottom', 'Time', units='s')
        plot.hideButtons()
        # Scroll to zoom, drag to pan. Reset restores the slider view.
        plot.setMouseEnabled(x=True, y=True)

        ax_left = plot.getAxis('left')
        ax_left.setTextPen(pg.mkPen('w'))
        ax_left.setPen(pg.mkPen('w'))
        ax_bottom = plot.getAxis('bottom')
        ax_bottom.setTextPen(pg.mkPen('w'))
        ax_bottom.setPen(pg.mkPen('w'))

        self._img = pg.ImageItem()
        plot.addItem(self._img)

        colormap = make_jet_colormap()
        self._img.setColorMap(colormap)
        self._img.setLevels([DB_MIN, DB_MAX])

        self._rescale_axes()

        zero_line = pg.InfiniteLine(
            pos=0,
            angle=0,
            pen=pg.mkPen(color=(255, 255, 255, 60), width=1)
        )
        plot.addItem(zero_line)

    def update_frame(self, spectrogram_batch):
        # A stale batch from the previous method can still be in flight when
        # the user switches — drop it rather than crashing on the shape change.
        if spectrogram_batch.shape[0] != self._freq_bins:
            return
        n_cols = spectrogram_batch.shape[1]
        for i in range(n_cols):
            col = np.clip(spectrogram_batch[:, i], DB_MIN, DB_MAX).astype(np.float32)
            self._buffer[:, self._col] = col
            self._col = (self._col + 1) % self._width
        if not self.isVisible():
            # Keep the buffer current so the view is full the moment it is
            # shown, but skip the blur and repaint nobody can see. With the
            # reference as the Infineon main view this one is usually hidden.
            return
        display = np.roll(self._buffer, -self._col, axis=1)
        # Keep float32 throughout — scipy gaussian_filter handles it natively
        # and avoids the 2× memory + compute cost of a float64 round-trip.
        if self._smoothing > 0:
            display = gaussian_filter(
                display, sigma=[self._smoothing, self._smoothing * 0.55]
            )
        self._img.setImage(display.T, autoLevels=False)