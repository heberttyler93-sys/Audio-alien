"""Tests for audio_alien.export.exporter."""

import json
from pathlib import Path

import numpy as np
import pytest

from audio_alien.core.pipeline import analyze_file
from audio_alien.export.exporter import export_all, export_csv, export_json, export_npz


@pytest.fixture
def full_result(tmp_wav, config):
    return analyze_file(
        tmp_wav, config,
        modes=["stft", "mel", "mfcc", "chroma", "spectral"],
        active_filters=["onsets", "beats"],
    )


def test_export_json(full_result, tmp_path):
    path = export_json(full_result, str(tmp_path), stem="test_export")
    assert path.exists()
    with open(path) as f:
        data = json.load(f)
    assert "metadata" in data
    assert "stft" in data
    assert "mel" in data
    assert "mfcc" in data
    assert "chroma" in data
    assert "spectral" in data
    assert "onsets" in data
    assert "beats" in data


def test_export_json_metadata(full_result, tmp_path):
    path = export_json(full_result, str(tmp_path), stem="meta_test")
    with open(path) as f:
        data = json.load(f)
    assert data["metadata"]["sample_rate"] > 0
    assert data["metadata"]["duration_seconds"] > 0


def test_export_csv(full_result, tmp_path):
    path = export_csv(full_result, str(tmp_path), stem="test_export")
    assert path.exists()
    import pandas as pd
    df = pd.read_csv(path)
    assert "time" in df.columns
    assert "rms" in df.columns
    assert "centroid_hz" in df.columns
    assert len(df) > 0


def test_export_csv_mfcc_columns(full_result, tmp_path):
    path = export_csv(full_result, str(tmp_path), stem="mfcc_test")
    import pandas as pd
    df = pd.read_csv(path)
    mfcc_cols = [c for c in df.columns if c.startswith("mfcc_")]
    assert len(mfcc_cols) == full_result.mfcc["coefficients"].shape[0]


def test_export_npz(full_result, tmp_path):
    path = export_npz(full_result, str(tmp_path), stem="test_export")
    assert path.exists()
    arrays = np.load(str(path))
    assert "stft_magnitude_db" in arrays
    assert "mel_power_db" in arrays
    assert "mfcc_coefficients" in arrays
    assert "chroma_values" in arrays
    assert "spectral_centroid" in arrays
    assert "onset_frames" in arrays
    assert "tempo" in arrays


def test_export_all(full_result, tmp_path):
    paths = export_all(full_result, str(tmp_path), stem="all_test")
    assert "json" in paths
    assert "csv" in paths
    assert "npz" in paths
    for p in paths.values():
        assert p.exists()


def test_export_creates_output_dir(full_result, tmp_path):
    out = str(tmp_path / "nested" / "dir")
    path = export_json(full_result, out, stem="dir_test")
    assert path.exists()
