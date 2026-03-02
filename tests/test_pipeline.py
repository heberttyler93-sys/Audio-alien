"""Tests for audio_alien.core.pipeline and loader."""

import pytest

from audio_alien.core.loader import get_audio_info, load_file, load_from_bytes, stream_file
from audio_alien.core.pipeline import analyze_file, run_full_analysis_sync


def test_load_file(tmp_wav, config):
    y, sr = load_file(tmp_wav, sr=config.audio.sample_rate)
    assert sr == config.audio.sample_rate
    assert len(y) > 0
    assert y.dtype.kind == "f"


def test_load_from_bytes(sine_bytes, config):
    y, sr = load_from_bytes(sine_bytes, sr=config.audio.sample_rate)
    assert len(y) > 0


def test_stream_file_chunks(tmp_wav, config):
    chunks = list(stream_file(tmp_wav, chunk_size=config.audio.chunk_size, sr=config.audio.sample_rate))
    assert len(chunks) > 0
    for chunk, sr, idx in chunks:
        assert sr == config.audio.sample_rate
        assert len(chunk) > 0


def test_get_audio_info(tmp_wav):
    info = get_audio_info(tmp_wav)
    assert "duration_seconds" in info
    assert info["duration_seconds"] > 0
    assert info["sample_rate"] > 0
    assert info["channels"] >= 1


def test_analyze_file_stft_only(tmp_wav, config):
    result = analyze_file(tmp_wav, config, modes=["stft"])
    assert result.stft is not None
    assert result.mel is None  # not requested


def test_analyze_file_all_modes(tmp_wav, config):
    result = analyze_file(
        tmp_wav, config,
        modes=["stft", "mel", "mfcc", "chroma", "spectral"],
        active_filters=["onsets", "beats"],
    )
    assert result.stft is not None
    assert result.mel is not None
    assert result.mfcc is not None
    assert result.chroma is not None
    assert result.spectral is not None
    assert result.onsets is not None
    assert result.beats is not None


def test_analysis_metadata(tmp_wav, config):
    result = analyze_file(tmp_wav, config, modes=["spectral"])
    assert result.metadata["duration_seconds"] > 0
    assert result.metadata["sample_rate"] == config.audio.sample_rate
    assert "test.wav" in result.metadata["filename"]


def test_run_full_analysis_sync(sine_wave, config):
    import numpy as np
    y, sr = sine_wave
    result = run_full_analysis_sync(y, sr, config, modes=["stft", "spectral"])
    assert result.stft is not None
    assert result.spectral is not None
