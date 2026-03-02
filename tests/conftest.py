"""Shared fixtures for Audio-alien tests."""

import io
import numpy as np
import pytest
import soundfile as sf

from audio_alien.config import Config, AudioConfig, AnalysisConfig, StreamingConfig, ServerConfig, ExportConfig


@pytest.fixture
def config():
    """Return a lightweight test config."""
    return Config(
        audio=AudioConfig(sample_rate=22050, chunk_size=1024),
        analysis=AnalysisConfig(n_fft=512, hop_length=128, n_mels=32, n_mfcc=8),
        streaming=StreamingConfig(rolling_window=20, worker_threads=2),
        server=ServerConfig(),
        export=ExportConfig(output_dir="/tmp/audio_alien_test_exports"),
        is_cloud=False,
    )


@pytest.fixture
def sine_wave():
    """Return a 1-second 440 Hz sine wave at 22050 Hz."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return y, sr


@pytest.fixture
def tmp_wav(tmp_path, sine_wave):
    """Write the sine wave to a temporary WAV file and return its path."""
    y, sr = sine_wave
    path = tmp_path / "test.wav"
    sf.write(str(path), y, sr)
    return str(path)


@pytest.fixture
def sine_bytes(sine_wave):
    """Return the sine wave as raw WAV bytes (for upload testing)."""
    y, sr = sine_wave
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf.read()
