"""Tests for audio_alien.core.features."""

import numpy as np
import pytest

from audio_alien.core.features import (
    compute_chroma,
    compute_fft_frame,
    compute_mel,
    compute_mfcc,
    compute_spectral_features,
    compute_stft,
)


def test_stft_shapes(sine_wave, config):
    y, sr = sine_wave
    result = compute_stft(y, sr, config.analysis)
    n_bins = config.analysis.n_fft // 2 + 1
    assert result["freqs"].shape == (n_bins,)
    assert result["magnitude_db"].shape[0] == n_bins
    assert result["times"].shape[0] == result["magnitude_db"].shape[1]


def test_stft_db_range(sine_wave, config):
    y, sr = sine_wave
    result = compute_stft(y, sr, config.analysis)
    # librosa.amplitude_to_db with ref=np.max → max should be 0 dB
    assert result["magnitude_db"].max() <= 0.1


def test_mel_shapes(sine_wave, config):
    y, sr = sine_wave
    result = compute_mel(y, sr, config.analysis)
    assert result["mel_freqs"].shape == (config.analysis.n_mels,)
    assert result["power_db"].shape[0] == config.analysis.n_mels


def test_mfcc_shapes(sine_wave, config):
    y, sr = sine_wave
    result = compute_mfcc(y, sr, config.analysis)
    assert result["coefficients"].shape[0] == config.analysis.n_mfcc
    assert len(result["times"]) == result["coefficients"].shape[1]


def test_chroma_shapes(sine_wave, config):
    y, sr = sine_wave
    result = compute_chroma(y, sr, config.analysis)
    assert result["values"].shape[0] == 12
    assert len(result["notes"]) == 12


def test_spectral_features_keys(sine_wave, config):
    y, sr = sine_wave
    result = compute_spectral_features(y, sr, config.analysis)
    for key in ("times", "centroid", "rolloff", "bandwidth", "flatness", "rms"):
        assert key in result
        assert isinstance(result[key], np.ndarray)


def test_fft_frame(config):
    sr = 22050
    chunk = np.random.randn(config.audio.chunk_size).astype(np.float32)
    result = compute_fft_frame(chunk, n_fft=config.analysis.n_fft, sr=sr)
    expected_bins = config.analysis.n_fft // 2 + 1
    assert result["freqs"].shape == (expected_bins,)
    assert result["magnitude_db"].shape == (expected_bins,)


def test_fft_frame_short_chunk(config):
    """Short chunks should be zero-padded, not error."""
    sr = 22050
    chunk = np.ones(10, dtype=np.float32)
    result = compute_fft_frame(chunk, n_fft=config.analysis.n_fft, sr=sr)
    assert result["freqs"].shape[0] == config.analysis.n_fft // 2 + 1


def test_sine_440_peak_frequency(config):
    """440 Hz sine wave should show a strong peak near 440 Hz in the FFT."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = (0.9 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    result = compute_fft_frame(y, n_fft=4096, sr=sr)
    peak_idx = np.argmax(result["magnitude_db"])
    peak_freq = result["freqs"][peak_idx]
    assert abs(peak_freq - 440) < 10, f"Expected ~440 Hz peak, got {peak_freq:.1f} Hz"
