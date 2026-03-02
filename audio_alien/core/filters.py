"""Audio filters and overlays: harmonic/percussive, noise floor, onsets, beats."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import librosa

from audio_alien.config import AnalysisConfig


def harmonic_percussive(
    y: np.ndarray,
    margin: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split signal into harmonic (tonal) and percussive (transient) components.

    Returns:
        y_harmonic, y_percussive — both same shape as y
    """
    y_h, y_p = librosa.effects.hpss(y, margin=margin)
    return y_h, y_p


def estimate_noise_floor(magnitude_db: np.ndarray, percentile: float = 15.0) -> np.ndarray:
    """Estimate per-frequency noise floor from a spectrogram using a low percentile.

    Args:
        magnitude_db: shape (F, T)
        percentile: lower percentile used as noise estimate

    Returns:
        noise_floor: shape (F,) — one value per frequency bin
    """
    return np.percentile(magnitude_db, percentile, axis=1).astype(np.float32)


def spectral_gate(
    magnitude_db: np.ndarray,
    threshold_db: float = -40.0,
) -> np.ndarray:
    """Zero out spectrogram bins below threshold_db.

    Returns:
        gated: same shape as magnitude_db
    """
    gated = magnitude_db.copy()
    gated[gated < threshold_db] = threshold_db
    return gated


def detect_onsets(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Detect onset frames and corresponding times.

    Returns:
        onset_frames: shape (N,)
        onset_times: shape (N,) seconds
    """
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=cfg.hop_length, units="frames"
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=cfg.hop_length)
    return {
        "onset_frames": onset_frames.astype(np.int32),
        "onset_times": onset_times.astype(np.float32),
    }


def beat_track(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Estimate tempo and beat positions.

    Returns:
        tempo: estimated BPM (float)
        beat_frames: shape (N,)
        beat_times: shape (N,) seconds
    """
    tempo, beat_frames = librosa.beat.beat_track(
        y=y, sr=sr, hop_length=cfg.hop_length
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=cfg.hop_length)
    return {
        "tempo": float(tempo),
        "beat_frames": beat_frames.astype(np.int32),
        "beat_times": beat_times.astype(np.float32),
    }


def apply_bandpass(
    y: np.ndarray,
    sr: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to the signal.

    Returns filtered audio array of same shape as y.
    """
    from scipy.signal import butter, sosfilt
    nyq = sr / 2.0
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 1.0 - 1e-6)
    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfilt(sos, y).astype(np.float32)
