# SensDSv2

A radar-based gesture recognition and ML education tool built on the Infineon BGT60TR13C sensor.

---

## Environment Setup

### Requirements
- Python 3.11
- Miniforge or Anaconda
- Infineon BGT60TR13C radar sensor
- Platform-specific Infineon SDK `.whl` (not included in repo)

### Install
```bash
conda create -n sensds2 python=3.11 -y
conda activate sensds2
pip install -r requirements.txt
pip install <platform-specific-ifxradarsdk>.whl
```

**Mac:** `ifxradarsdk-3_6_4_4b4a6245-py3-none-macosx_10_14_universal2.whl`  
**Windows:** `ifxradarsdk-3_6_4_4b4a6245-py3-none-win_amd64.whl`

### Verify
```bash
python -c "import PyQt6; import pyqtgraph; import ifxradarsdk; print('all good')"
```

---

## Running the Application

From the project root:
```bash
python main.py
```

---

## Project Structure
```
SensDSv2/
├── main.py                      # Entry point
├── requirements.txt             # Pip dependencies
├── assets/
│   ├── SensDSLogo.png           # App logo
│   ├── SensDSLogo.ico           # Windows icon
│   └── SensDSLogo.icns          # macOS icon
├── core/
│   ├── radar.py                 # Radar connection and streaming
│   ├── processing.py            # Signal processing pipeline
│   ├── curve_fit.py             # Curve Fit models, Auto Fit tracing and peaks
│   ├── curve_explain.py         # The fit result in words for students
│   ├── range_map.py             # Range map settings; imports the two scripts
│   ├── range_map_v1.py          # range map script (exact copy)
│   └── range_map_live.py        # live range map script (exact copy)
└── ui/
    ├── main_window.py           # Main application window and tab container
    ├── spectrogram_widget.py    # Live spectrogram display (Visualize tab)
    ├── range_map_view.py        # Live range map, drawn by range_map_live.py
    ├── curve_fit_tab.py         # Curve Fit tab
    ├── collect_tab.py           # Gesture data collection
    ├── train_tab.py             # Fine-tunes the Doppler SSL encoder (radar_gesture/)
    └── test_tab.py              # Model testing and robot simulation
```

---

## Build Log

### Step 1 — Project structure and environment
- `ifxradarsdk` not on PyPI — install from local `.whl`, platform-specific, excluded from repo
- Conda env: Python 3.11, dependencies in `requirements.txt`

### Step 2 — core/radar.py
- Chirp parameters must be set on `cfg.chirp.*`, not on the config object directly (SDK 3.6.4)
- `rx_mask=7` required to enable all 3 RX antennas even though only antenna 0 is used
- Frame shape: `(3, 64, 64)` — antennas × chirps × samples (complex64)
- Verified on macOS (arm64) and Windows (x86_64)

### Step 3 — core/processing.py
- Pipeline: Range FFT → MTI filter → range bin sum → STFT → dB scale
- Accumulates 10 frames in a deque before first output — single frame has too few chirps for a clean STFT
- `WINDOW=256, NOVERLAP=248, NFFT=1024` — matched to v1 parameters
- Signal is complex so STFT must use both positive and negative Doppler bins

### Step 4 — ui/spectrogram_widget.py
- pyqtgraph ImageItem with rolling buffer for live scrolling display
- Jet colormap manually defined to match v1
- `DB_MIN=-20` clips noise floor so gestures stand out
- `gaussian_filter(sigma=[2.0, 1.5])` smooths across frequency and time axes
- Velocity axis: ±2.46 m/s derived from PRF=2000 Hz, wavelength=4.92mm (61 GHz)
- RadarBridge uses `pyqtSignal` to safely pass data from radar thread to GUI thread

### Step 5 — ui/main_window.py + ui/collect_tab.py
- Dark top bar with logo, connection status, session timer, connect/disconnect
- Full-width tab bar: Visualize, Collect, Train, Test, Results, RoboSoccer
- Tabs 4-6 are soft-locked placeholders
- RadarBridge emits two signals: `frame_ready` (processed spectrogram) and `raw_frame_ready` (raw frames)
- Collect tab: student name → personal data folder, gesture dropdown with custom label option
- Batch collection: countdown → capture → preview → save, repeats per sample count
- Saves both `.npy` (raw spectrogram) and `.png` (jet colormap, 400×300, for ViT training)
- The countdown (3, 2, 1, orange) and GO! (green, with a bar filling as the frames come in) are shown big over the preview with "Sample N of M" (team feedback: the status line was too hard to see while collecting), as the Maze shows its countdown; the web version does the same
- Open Data Folder button works on Mac and Windows
- Verified on macOS (arm64) and Windows (x86_64)

### Step 6 — ui/train_tab.py
- Scans `~/SensDSv2_data/` for gesture classes and sample counts
- Unlocks when ≥3 gesture classes and ≥20 total PNG samples are found
- Student selection: train on all students or select specific ones
- Training mode: Fast (head only, ~1 min on CPU) or Full fine-tune (~5-10 min)
- Fine-tunes `google/vit-base-patch16-224` via Hugging Face `transformers`
- Runs training on QThread — live loss/accuracy chart + log text update per epoch
- Auto-detects device: CUDA → MPS → CPU
- Saves trained model to `~/SensDSv2_data/models/` as a Hugging Face model directory

### Train tab: the team's Doppler SSL encoder (2026-12-01)
- The Train tab fine-tunes the team's pretrained **Doppler SSL encoder** (a ResNet-18 trained without labels, SimCLR, on 3,343 SensDS recordings) with the team's package, **exactly as given**: `radar_gesture/` is the package's code unchanged (`tests/test_doppler_ssl.py` checks every file's SHA-256), and the worker calls its `finetune()` with its own defaults. ViT training is gone; ViT models (the starter model, older models) still load in the Test and VEX AIM tabs
- Clips: every raw recording the Collect tab saved (`sample_NNN_raw.npy`, about 2 s), turned into the package's model input with `clip_to_image` (raw, antenna 0) at its folder's chirp speed range (4.112 m/s for 0.3 ms, 6.169 m/s for 0.2 ms), gathered into the package's `Dataset` (its README, case C)
- Recipe (the package's defaults): head initialised to the class means of the encoder's features; 150 steps of AdamW (encoder lr 3e-4, head lr 1e-3, weight decay 0.05, cosine schedule), batches of 32, augmentation, label smoothing 0.1, seed 0, device auto
- **Held-out students** (default 1): the package's `holdout` — a check run without them, scored on them (accuracy per gesture and a confusion table in the log), then the final model on everyone (`refit`). One student: `holdout=0.2`; 0: no check
- The encoder (`core/ssl_encoder.py`) is downloaded once from the web version (`assets/models/doppler_ssl_encoder/`, each file checked against its SHA-256) into `~/SensDSv2_data/models/doppler_ssl_encoder`; `python tools/fetch_base_model.py` puts it in `models/` for a build, and then nothing is downloaded
- The model folder is the package's `save_model` output (`model.safetensors`, `config.json`, `preprocessor_config.json`); the Test and VEX AIM tabs load it with the package's `load_model` and predict with its `predict_clip` on the last 52 frames (`core/gesture_models.py`). The web version runs a line-for-line port of the same code, checked against the package

### Step 7 — ui/test_tab.py
- Requires a trained model directory to be loaded before use
- Loads models using `AutoModelForImageClassification.from_pretrained` and `AutoImageProcessor.from_pretrained`
- Two modes: Single Prediction (capture one gesture → predict → robot animates) and RoboSoccer (continuous streaming → real-time robot steering)
- Top-down 2D soccer field drawn with QPainter — robot moves, steers, and trails
- Gesture → robot mapping: swipe_left = turn left, swipe_right = turn right, push = speed burst, idle = no change
- Confidence bars show per-class probabilities after each prediction
- All inference runs on QThread

### Range map (Visualize tab)
- **View** switches the Visualize tab between the Doppler spectrogram and the **Range map**: how far away things are (0 to 3.48 m, 512 bins) over time
- Drawn by `range_map_live.py` itself; `core/range_map_v1.py` and `core/range_map_live.py` are exact copies of the two scripts (tests check their hashes) and `core/range_map.py` only imports them
- **MTI filter (show only moving things)** turns MTI on and off; it starts off. `RANGE_MAP_MODE` in `core/range_map.py`, or the `SENSDS_RANGE_MODE` environment variable (`mti` or `raw`), sets the starting value
- **Distance shown (Y)**: From / To in metres. Only the bins inside are drawn and the colours are scaled to them
- MTI and the distance are shared with the Curve Fit tab

### Test tab: starter model and maze moves
- The three-gesture **starter model** (idle, push, swipe left) loads by itself the first time the Test tab opens with no model; **Use Starter Model** loads it again. Since 2026-12-01 it uses the Train tab's backbone: the team's Doppler SSL encoder fine-tuned with its recipe (Michael_v5: 142 recordings, held-out check 96.4%, accurate in the Maze), a `GestureModel` folder loaded with the package. It is kept out of git (45 MB): the first use downloads it from the web version (each part checked) and saves it as `~/SensDSv2_data/models/starter_ssl`, which **Load Model** can also open. A packaged app can carry it as `models/starter_ssl` (main.spec bundles `models/`) and then nothing is downloaded (`core/starter_model.py`). The earlier ViT starters (three_class, six_class) stay on the web site for older builds
- In the Maze, **Gesture Controls** has a menu for each class of the loaded model: Move forward, Turn left, Turn right, Turn around or Do nothing. Defaults: swipe left / right turn, push and swipe up move forward, swipe down turns around, idle does nothing. Changes are remembered per set of classes in `~/SensDSv2_data/maze_moves.json`
- The Maze counts down before each move (3, 2, 1, shown big over the maze and in the bar); at **GO!** the next 52 frames (2 s) are captured and classified, the robot moves, and the next countdown starts. The model sees as many frames as the Collect tab records for a sample (52 for "3 s"): Try a Gesture captures that many for its duration, RoboSoccer and the Maze use 52 (they used the last 30). The VEX AIM tab does the same: Single Command captures that many frames for its duration, RoboSoccer reads the last 52. The radar now stays on through RoboSoccer and the Maze; it used to be stopped after each prediction
- The VEX AIM tab has the starter model too: **Use Starter Model (3 gestures)** loads the Test tab's starter (the same folder, so nothing is downloaded twice), and it loads by itself the first time the tab opens with no model. Swipe left turns the robot left 30°, push kicks, idle does nothing, for the workbook's pretrained-model robot activity
- **Previous spectrogram (starter model)**, under the classes: the starter model was trained on spectrograms drawn before the October change note, so with it on the model is shown that drawing — the previous range bin rule, the previous colour scale (floor -20 dB), and each column stretched by 1.5 onto the speed range of the previous 0.2 ms chirp. The radar settings and other tabs do not change. On for the starter model, off for a student's own (`core/previous_picture.py`; byte for byte the same picture as the web version)
- **Previous radar chirp (0.2 ms)**, under Previous spectrogram: runs the radar on the chirp the starter model's recordings were made with (0.2 ms, 2 MHz, high-pass 80 kHz; `core/radar.py` as it was before the change note), restarting a running radar. With it on, the previous spectrogram needs no speed stretch. Every tab gets these frames: an orange "Previous chirp 0.2 ms" chip shows in the top bar (click it to switch back), Visualize and Curve Fit show the previous speed range (±6.17 m/s), Collect records the chirp in `capture_info.json` and warns before mixing chirps in one folder, and Analysis draws each sample with its own chirp's speed range. Off again when SensDS restarts. The web version has the same option

### Frame time
- A frame lasts its chirps: `frame_repetition_time_s = num_chirps × chirp_repetition_time_s` (team rule, 2026-12-01; it was 0.1 s). 128 × 0.3 ms = 38.4 ms, about 26 frames per second; the previous chirp (Test tab) gives 128 × 0.2 ms = 25.6 ms, about 39. The SDK accepts both exactly; on the radar they ran at 26.07 and 39.08 frames per second (`core/radar.py`)
- A Collect sample is `frames_for(duration)` = round(duration / 0.15 × 0.1 / 0.0384) frames: 52 for "3 s", the same 2 s of radar the 20 frames of 0.1 s were. The Test and VEX AIM tabs show the model the same count. It does not change with the chirp (1.3 s with the previous one)
- `capture_info.json` records `frame_repetition_time_s`; the Analysis tab reads each folder's times and speeds with it, and takes 0.1 s for folders without it (recorded before the change)
- Visualize, Curve Fit and the range map keep the same seconds of history at the radar's frame rate (5 s = 130 frames)

### Analysis: Physical Features
- Five measurements per sample: distance from radar, distance traveled, peak and mean speed (toward/away), and **velocity span** — the highest velocity in the gesture's micro-Doppler signature minus the lowest (bins 15 dB above the frame's noise and within 10 dB of its peak). It is not mean speed, and a still hand gives 0
- Clicking a point draws the sample from its raw recording with the Visualize tab's own plots: the micro-Doppler (`LiveSpectrogramPlot`) and the range map (`range_map_v1.py`, with the shared MTI and distance settings); click a picture to see it large (`core/sample_preview.py`)
- Doppler velocities use the chirp spacing recorded in each folder's `capture_info.json` (`chirp_repetition_time_s`, written by the Collect tab), or 0.3 ms when a folder does not say

### Curve Fit
- **Picture**: the Doppler spectrogram (speed) or the range map (distance, with the same MTI and distance controls)
- **Auto Fit** freezes, finds the strongest signal in each moment (on the spectrogram the louder of toward and away, ignoring the still band within 0.1 m/s), marks the high ▲ and low ▼ peaks and fits the chosen model starting from them
- Models: Sinusoid, Damped sinusoid, **Exponential** (y = A·e^(k·t) + c), Polynomial, Linear
- The result panel shows the fit quality (Excellent / Good / Fair / Poor with R²), the general equation and the one with the fitted numbers, a card per letter with its meaning, what the fit predicts (period and pendulum length, or time constant and half-life) and what the peaks show
- The Infineon picture's velocity axis is the reference script's ±4.11 m/s (the 0.3 ms chirp)

## Concepts Reference

### Doppler shift
Moving targets shift the reflected signal frequency. Toward the radar = higher frequency, away = lower. This is what makes gestures distinguishable.

### Frame structure (3, 64, 64)
3 RX antennas × 64 chirps × 64 samples. Chirps = time resolution, samples = range resolution. We use antenna 0 only.

### Range FFT
Converts each chirp from time domain to distance domain. Each output bin = a specific distance from the sensor.

### MTI filter
High-pass filter that removes static objects (walls, furniture). Only moving targets pass through.

### Range bin summation
Collapses the 2D range-time matrix to a 1D signal by summing across the distance bins where gestures occur.

### STFT
Sliding window FFT across the 1D signal. Output is frequency vs time — the spectrogram. X-axis = time, Y-axis = Doppler velocity.

### dB scale
Compresses signal dynamic range so the display is readable. Max signal = 0 dB, everything else is how far below that ceiling it falls.

---

## Notes
- Platform-specific SDK wheel must be installed manually per environment.
- Build executables separately on macOS and Windows using PyInstaller.
- Do not commit build artifacts (`dist/`, `build/`, `.spec`, `.zip`).

