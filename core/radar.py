import threading
import numpy as np

# NOTE: ifxradarsdk is imported lazily inside RadarStream.start() so that the
# app can be imported and built (PyInstaller / CI) on machines that don't have
# the Infineon SDK installed.  The Connect Radar button is the only code path
# that ever calls start(), so the ImportError surfaces naturally with a clear
# error message instead of crashing at startup.


# ── Which chirp the radar runs ──────────────────────────────────────────────
# "current": the chirp of the change note of 2026-10-19 (0.3 ms, 1 MHz, high-
# pass 20 kHz). "previous": the one before it (0.2 ms, 2 MHz, high-pass 80 kHz),
# which the starter model's recordings were made with; the Test tab's
# "Previous radar chirp" turns it on. It is not saved: the app always starts
# on the current chirp. The web version does the same (registers_tr13c_previous.js).
CHIRP_CURRENT_S = 0.0003
CHIRP_PREVIOUS_S = 0.0002
_PREVIOUS = {"chirp_repetition_time_s": CHIRP_PREVIOUS_S,
             "sample_rate_Hz": 2e6, "hp_cutoff_Hz": 80000}
_MAX_SPEED_CURRENT = 4.112380411522634     # the reference script's, for 0.3 ms
NUM_CHIRPS = 128


# ── Frame time ───────────────────────────────────────────────────────────────
# A frame lasts its chirps: frame_repetition_time_s = num_chirps x
# chirp_repetition_time_s (team rule, 2026-12-01; it was 0.1 s, 10 frames per
# second). 128 x 0.3 ms = 38.4 ms, about 26 frames per second; the previous
# chirp gives 128 x 0.2 ms = 25.6 ms, about 39. The SDK accepts both exactly
# (checked on the radar). The web version does the same (src/config.js).
def frame_time_for(chirp_s: float, num_chirps: int = NUM_CHIRPS) -> float:
    return round(num_chirps * chirp_s, 9)


FRAME_S_CURRENT = frame_time_for(CHIRP_CURRENT_S)     # 0.0384
# Recordings made before the rule (no frame_repetition_time_s in their
# capture_info.json) ran at 0.1 s per frame.
FRAME_S_BEFORE = 0.1


def current_frame_s() -> float:
    """Seconds per frame for the chosen chirp: 0.0384, or 0.0256 for the previous one."""
    return frame_time_for(radar_chirp_s())


def frames_for(duration_s: float) -> int:
    """
    Frames in a Collect sample of duration_s, and what the model is shown:
    round(duration / 0.15 * 0.1 / 0.0384), 52 for "3 s". With 0.1 s frames it
    was round(duration / 0.15), 20 for "3 s"; the same 2 s of radar is 52
    frames of 38.4 ms (team: "52 frames instead of 20"). It does not change
    with the chirp. The web version's numFramesFor gives the same counts.
    """
    return max(1, round(duration_s / 0.15 * 0.1 / FRAME_S_CURRENT))

_chirp = "current"
_running_chirp_s = None                    # the chirp of the radar running now
_listeners = []


def radar_chirp() -> str:
    """The chosen chirp: "current" or "previous"."""
    return _chirp


def radar_chirp_s(mode: str | None = None) -> float:
    return CHIRP_PREVIOUS_S if (mode or _chirp) == "previous" else CHIRP_CURRENT_S


def running_chirp_s() -> float:
    """The chirp spacing of the frames arriving now (the chosen one when stopped)."""
    return _running_chirp_s or radar_chirp_s()


def set_radar_chirp(mode: str):
    """Choose the chirp; listeners (the bridge restarts a running radar) are told."""
    global _chirp
    mode = "previous" if mode == "previous" else "current"
    if mode == _chirp:
        return
    _chirp = mode
    for fn in list(_listeners):
        try:
            fn(mode)
        except Exception:
            pass


def on_radar_chirp_change(fn):
    _listeners.append(fn)


def max_speed_for(chirp_s: float | None) -> float:
    """The Doppler axis edge, m/s: a shorter chirp sees faster speeds."""
    chirp_s = float(chirp_s or CHIRP_CURRENT_S)
    return _MAX_SPEED_CURRENT * CHIRP_CURRENT_S / chirp_s


def current_max_speed() -> float:
    """The Doppler axis edge for the frames arriving now."""
    return max_speed_for(running_chirp_s())


def build_config(chirp: str = "current"):
    """
    Build radar config matching cfg_simo_chirp.json + cfg_simo_seq.json
    so that the live stream matches the data used for model training.
    chirp="previous" gives the settings before the change note.
    """
    from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig
    cfg = FmcwSimpleSequenceConfig()
    # ── Sequence (cfg_simo_seq.json) ─────────────────────────────────────────
    cfg.chirp_repetition_time_s = 0.0003     # PRF = 3333 Hz
    cfg.num_chirps              = NUM_CHIRPS
    cfg.frame_repetition_time_s = frame_time_for(0.0003)   # 128 x 0.3 ms = 38.4 ms
    cfg.tdm_mimo                = False
    # ── Chirp (cfg_simo_chirp.json) ──────────────────────────────────────────
    cfg.chirp.start_frequency_Hz = 58.0e9
    cfg.chirp.end_frequency_Hz   = 63.5e9   # 5.5 GHz bandwidth
    cfg.chirp.sample_rate_Hz     = 1e6
    cfg.chirp.num_samples        = 256
    cfg.chirp.rx_mask            = 7        # 3 receive antennas
    cfg.chirp.tx_mask            = 1
    cfg.chirp.tx_power_level     = 31
    cfg.chirp.lp_cutoff_Hz       = 500000
    cfg.chirp.hp_cutoff_Hz       = 20000
    cfg.chirp.if_gain_dB         = 33
    if chirp == "previous":
        cfg.chirp_repetition_time_s = _PREVIOUS["chirp_repetition_time_s"]
        cfg.chirp.sample_rate_Hz    = _PREVIOUS["sample_rate_Hz"]
        cfg.chirp.hp_cutoff_Hz      = _PREVIOUS["hp_cutoff_Hz"]
        cfg.frame_repetition_time_s = frame_time_for(_PREVIOUS["chirp_repetition_time_s"])
    return cfg


class RadarStream:
    def __init__(self, on_frame, on_error=None):
        self._on_frame = on_frame
        self._on_error = on_error
        self._device = None
        self._thread = None
        self._running = False

    def start(self):
        # Lazy import — only runs when the user clicks "Connect Radar".
        # This allows the app to start and PyInstaller to build on machines
        # without the Infineon SDK installed.
        try:
            from ifxradarsdk.fmcw import DeviceFmcw
        except ImportError:
            raise RuntimeError(
                "Infineon Radar SDK (ifxradarsdk) is not installed.\n"
                "Install it from the SDK wheel provided with your radar hardware."
            )

        global _running_chirp_s
        self._device = DeviceFmcw()
        cfg = build_config(_chirp)
        sequence = self._device.create_simple_sequence(cfg)
        self._device.set_acquisition_sequence(sequence)
        # The exact value: the SDK hands it back as a float32 (0.000300000014)
        _running_chirp_s = radar_chirp_s(_chirp)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        global _running_chirp_s
        _running_chirp_s = None
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._device:
            self._device.__exit__(None, None, None)
            self._device = None

    # Errors that are transient (dropped/skipped frame) — keep the loop alive.
    _TRANSIENT_ERRORS = ("IFX_ERROR_FRAME_ACQUISITION_FAILED",)

    def _loop(self):
        try:
            while self._running:
                try:
                    frame = self._device.get_next_frame()
                    self._on_frame(frame[0])
                except Exception as e:
                    msg = str(e)
                    if any(tag in msg for tag in self._TRANSIENT_ERRORS):
                        # Dropped frame — skip it and keep streaming.
                        continue
                    raise  # fatal error → break out to outer handler
        except Exception as e:
            self._running = False
            if self._on_error:
                self._on_error(str(e))
