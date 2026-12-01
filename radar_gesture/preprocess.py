"""Raw I/Q or range-Doppler maps (RDM) -> the Doppler-spectrogram image the model takes (1 x 128 x 128).

Pipeline (identical to the one used to pretrain and test the encoder):
    raw cube (F, RX, chirps, samples) --lab FFT recipe, one antenna--> RDM (F, range, Doppler)
    RDM --power summed over range--> Doppler profile per frame (F, Doppler)
    profile --interpolated onto the training velocity grid (512 bins over +/-6.19 m/s)--> (F, 512)
    dB, then clip((dB - floor) / (clip peak - floor), 0, 1) with floor = -26.8 dB
    resize to 128 x 128 (velocity x time), crop the rows covering +/-2.1 m/s, resize back to 128 x 128.

The lab FFT recipe is `compute_rdm` from SensDS/dataset_mgt.ipynb: per chirp mean removal, Blackman-Harris window,
4x zero-padded range FFT (first half kept), per range-bin mean removal over chirps, Chebyshev window (100 dB,
normalised to sum 1), 4x zero-padded Doppler FFT, fftshift. `raw_to_rdm_db` returns exactly what `compute_rdm` returns.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

# Fixed by how the encoder was trained. Do not change these.
TRAIN_V_MAX = 6.19          # m/s, half-span of the training velocity grid
TRAIN_BINS = 512            # bins of the training velocity grid
FLOOR_DB = -26.8            # absolute magnitude floor (dB, lab FFT scaling, raw ADC units)
IMG = 128                   # image size before the crop
CROP = (42, 86)             # rows of the 128-row image covering +/-2.1 m/s
LAB_CLIP_DB = -120.0        # compute_rdm writes this for cells with power < 1e-12

V_REF = (np.arange(TRAIN_BINS) - TRAIN_BINS // 2) / (TRAIN_BINS // 2) * TRAIN_V_MAX


def _velocity_grid(n_bins: int, max_speed: float) -> np.ndarray:
    """Velocity of each fftshifted Doppler bin."""
    return (np.arange(n_bins) - n_bins // 2) / (n_bins // 2) * max_speed


# ----------------------------------------------------------------------------------------------- raw -> RDM
def raw_to_rdm_complex(raw: np.ndarray, antenna: int = 0) -> np.ndarray:
    """Raw cube (F, RX, chirps, samples) -> complex RDM (F, range = 2*samples, Doppler = 4*chirps), lab recipe."""
    raw = np.asarray(raw)
    if raw.ndim != 4:
        raise ValueError(f"raw cube must be (frames, RX, chirps, samples), got shape {raw.shape}")
    x = raw[:, antenna].astype(np.float64)                                   # (F, C, S)
    n_chirp, n_sample = x.shape[1], x.shape[2]
    x = x - x.mean(-1, keepdims=True)
    x = x * signal.windows.blackmanharris(n_sample)
    rng = np.fft.fft(x, n=n_sample * 4, axis=-1)[..., : n_sample * 2]        # (F, C, range)
    rng = rng - rng.mean(1, keepdims=True)
    w = signal.windows.chebwin(n_chirp, at=100.0)
    rng = rng * (w / w.sum())[None, :, None]
    dop = np.fft.fftshift(np.fft.fft(rng, n=n_chirp * 4, axis=1), axes=1)    # (F, Doppler, range)
    return dop.transpose(0, 2, 1)


def raw_to_rdm_db(raw: np.ndarray, antenna: int = 0) -> np.ndarray:
    """Raw cube -> dB power RDM (F, range, Doppler), the same array the lab's compute_rdm returns."""
    p = np.abs(raw_to_rdm_complex(raw, antenna)) ** 2
    out = np.full(p.shape, LAB_CLIP_DB)
    ok = p >= 1e-12
    out[ok] = 10 * np.log10(p[ok])
    return out


# ------------------------------------------------------------------------------------- -> Doppler profile
def raw_to_profile(raw: np.ndarray, antenna: int = 0) -> np.ndarray:
    """Raw cube -> Doppler power profile (F, Doppler), linear power summed over range."""
    return (np.abs(raw_to_rdm_complex(raw, antenna)) ** 2).sum(1)


def rdm_to_profile(rdm: np.ndarray, rdm_scale: str = "db") -> np.ndarray:
    """RDM (F, range, Doppler) -> Doppler power profile (F, Doppler).

    rdm_scale: "db" = 10*log10(power) as compute_rdm returns it; "power" = |X|^2; "magnitude" = |X|; "complex".
    """
    r = np.asarray(rdm)
    if r.ndim != 3:
        raise ValueError(f"RDM must be (frames, range, Doppler), got shape {r.shape}")
    if rdm_scale == "db":
        p = 10.0 ** (r.astype(np.float64) / 10.0)
    elif rdm_scale == "power":
        p = r.astype(np.float64)
    elif rdm_scale == "magnitude":
        p = r.astype(np.float64) ** 2
    elif rdm_scale == "complex":
        p = np.abs(r) ** 2
    else:
        raise ValueError(f"rdm_scale must be db, power, magnitude or complex, not {rdm_scale!r}")
    return p.sum(1)


def regrid(profile: np.ndarray, max_speed: float) -> np.ndarray:
    """(F, D) on this radar's velocity grid -> (F, 512) on the training grid; zero beyond +/-max_speed."""
    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim == 1:
        profile = profile[None]
    d = profile.shape[1]
    v = _velocity_grid(d, max_speed)
    pos = (V_REF - v[0]) / (v[1] - v[0])                                       # fractional source index
    valid = (pos >= 0) & (pos <= d - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, d - 1)
    i1 = np.clip(i0 + 1, 0, d - 1)
    f = np.clip(pos - i0, 0, 1)
    out = profile[:, i0] * (1 - f) + profile[:, i1] * f
    return out * valid[None]


# ----------------------------------------------------------------------------------------- -> model image
def profile_to_image(profile_ref: np.ndarray, max_speed: float) -> np.ndarray:
    """Regridded profiles (F, 512) of one clip -> model input (1, 128, 128) float32."""
    inside = np.abs(V_REF) <= max_speed
    db = 10 * np.log10(np.maximum(profile_ref, 1e-30))
    peak = db[:, inside].max()
    mag = np.clip((db - FLOOR_DB) / max(peak - FLOOR_DB, 1e-6), 0, 1) * inside[None]
    t = torch.from_numpy(np.ascontiguousarray(mag.T.astype(np.float32)))[None, None]     # (1, 1, 512, F)
    img = F.interpolate(t, size=(IMG, IMG), mode="area")
    img = img.half().float()                                                 # training images were stored as float16
    img = F.interpolate(img[:, :, CROP[0]:CROP[1]], size=(IMG, IMG), mode="bilinear", align_corners=False)
    return img[0].numpy()


def detect_input(clip: np.ndarray) -> str:
    nd = np.ndim(clip)
    if nd == 4:
        return "raw"
    if nd == 3:
        return "rdm"
    raise ValueError(f"cannot tell raw (4-D) from RDM (3-D) for an array of shape {np.shape(clip)}")


def clip_to_image(clip: np.ndarray, input: str = "auto", max_speed: float = 4.112, antenna: int = 0,
                  rdm_scale: str = "db") -> np.ndarray:
    """One clip (about 2 s) -> model input (1, 128, 128).

    input: "raw" (F, RX, chirps, samples), "rdm" (F, range, Doppler), or "auto" (4-D = raw, 3-D = RDM).
    max_speed: the radar's maximum unambiguous speed in m/s (+/- span of the Doppler axis).
    antenna: receiver used for raw input (the encoder was trained on rx0). RDMs must already be from that receiver.
    rdm_scale: unit of the RDM values, see rdm_to_profile.
    """
    kind = detect_input(clip) if input == "auto" else input
    if kind == "raw":
        prof = raw_to_profile(clip, antenna)
    elif kind == "rdm":
        prof = rdm_to_profile(clip, rdm_scale)
    else:
        raise ValueError(f"input must be raw, rdm or auto, not {input!r}")
    return profile_to_image(regrid(prof, max_speed), max_speed)
