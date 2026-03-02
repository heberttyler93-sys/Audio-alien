"""Frequency feature extraction: STFT, Mel, MFCC, Chroma, spectral descriptors."""

from __future__ import annotations

from typing import Optional

import numpy as np
import librosa

from audio_alien.config import AnalysisConfig


def compute_stft(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Compute Short-Time Fourier Transform spectrogram.

    Returns:
        times: shape (T,) seconds
        freqs: shape (F,) Hz
        magnitude_db: shape (F, T) dB-scaled magnitude
    """
    D = librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length)
    magnitude_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    times = librosa.frames_to_time(
        np.arange(magnitude_db.shape[1]), sr=sr, hop_length=cfg.hop_length
    )
    return {
        "times": times.astype(np.float32),
        "freqs": freqs.astype(np.float32),
        "magnitude_db": magnitude_db.astype(np.float32),
    }


def compute_mel(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Compute Mel-scale power spectrogram.

    Returns:
        times: shape (T,)
        mel_freqs: shape (n_mels,) approximate center frequencies
        power_db: shape (n_mels, T) dB power
    """
    fmax = cfg.fmax if cfg.fmax is not None else sr / 2.0
    S = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=fmax,
    )
    power_db = librosa.power_to_db(S, ref=np.max)
    mel_freqs = librosa.mel_frequencies(n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=fmax)
    times = librosa.frames_to_time(
        np.arange(S.shape[1]), sr=sr, hop_length=cfg.hop_length
    )
    return {
        "times": times.astype(np.float32),
        "mel_freqs": mel_freqs.astype(np.float32),
        "power_db": power_db.astype(np.float32),
    }


def compute_mfcc(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Compute Mel-Frequency Cepstral Coefficients.

    Returns:
        times: shape (T,)
        coefficients: shape (n_mfcc, T)
    """
    fmax = cfg.fmax if cfg.fmax is not None else sr / 2.0
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        fmin=cfg.fmin,
        fmax=fmax,
    )
    times = librosa.frames_to_time(
        np.arange(mfcc.shape[1]), sr=sr, hop_length=cfg.hop_length
    )
    return {
        "times": times.astype(np.float32),
        "coefficients": mfcc.astype(np.float32),
    }


def compute_chroma(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Compute chromagram (12-bin pitch class energy).

    Returns:
        times: shape (T,)
        notes: list of 12 pitch class names
        values: shape (12, T)
    """
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
    )
    notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    times = librosa.frames_to_time(
        np.arange(chroma.shape[1]), sr=sr, hop_length=cfg.hop_length
    )
    return {
        "times": times.astype(np.float32),
        "notes": notes,
        "values": chroma.astype(np.float32),
    }


def compute_spectral_features(
    y: np.ndarray,
    sr: int,
    cfg: AnalysisConfig,
) -> dict:
    """Compute spectral descriptors: centroid, rolloff, bandwidth, flatness, RMS.

    Returns dict with shape-(T,) arrays for each descriptor.
    """
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )[0]
    rms = librosa.feature.rms(y=y, hop_length=cfg.hop_length)[0]
    times = librosa.frames_to_time(
        np.arange(len(centroid)), sr=sr, hop_length=cfg.hop_length
    )
    return {
        "times": times.astype(np.float32),
        "centroid": centroid.astype(np.float32),
        "rolloff": rolloff.astype(np.float32),
        "bandwidth": bandwidth.astype(np.float32),
        "flatness": flatness.astype(np.float32),
        "rms": rms.astype(np.float32),
    }


def compute_fft_frame(chunk: np.ndarray, n_fft: int, sr: int) -> dict:
    """Compute FFT for a single audio chunk (for streaming bar display).

    Returns:
        freqs: shape (n_fft//2 + 1,) Hz
        magnitude_db: shape (n_fft//2 + 1,)
    """
    # Pad or truncate chunk to n_fft
    if len(chunk) < n_fft:
        chunk = np.pad(chunk, (0, n_fft - len(chunk)))
    else:
        chunk = chunk[:n_fft]
    window = np.hanning(n_fft)
    fft = np.fft.rfft(chunk * window)
    magnitude = np.abs(fft)
    magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max(magnitude) + 1e-9)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    return {
        "freqs": freqs,
        "magnitude_db": magnitude_db.astype(np.float32),
    }
