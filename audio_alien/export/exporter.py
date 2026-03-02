"""Export AnalysisResult to JSON, CSV, and NumPy NPZ formats."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np


def _make_output_path(output_dir: str, stem: str, ext: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{stem}{ext}"


def _array_to_list(obj):
    """Recursively convert numpy arrays to Python lists for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _array_to_list(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_array_to_list(i) for i in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def export_json(result, output_dir: str, stem: Optional[str] = None) -> Path:
    """Export AnalysisResult to a JSON file.

    The JSON is human-readable and analysis-ready:
    {
      "metadata": {...},
      "stft": {"times": [...], "freqs": [...], "magnitude_db": [[...]]},
      ...
    }
    """
    from audio_alien.core.pipeline import AnalysisResult
    assert isinstance(result, AnalysisResult)

    name = stem or Path(result.metadata.get("filename", "analysis")).stem
    out_path = _make_output_path(output_dir, name, ".json")

    payload = {"metadata": result.metadata}
    for key in ("stft", "mel", "mfcc", "chroma", "spectral", "onsets", "beats"):
        val = getattr(result, key, None)
        if val is not None:
            payload[key] = _array_to_list(val)

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    return out_path


def export_csv(result, output_dir: str, stem: Optional[str] = None) -> Path:
    """Export AnalysisResult spectral features to CSV.

    One row per time frame. Columns include: time, rms, centroid, rolloff,
    bandwidth, flatness, mfcc_0..n, chroma_C..B
    """
    import pandas as pd
    from audio_alien.core.pipeline import AnalysisResult
    assert isinstance(result, AnalysisResult)

    name = stem or Path(result.metadata.get("filename", "analysis")).stem
    out_path = _make_output_path(output_dir, name, ".csv")

    rows: dict = {}

    # Use spectral times as the master time axis if available
    if result.spectral:
        rows["time"] = result.spectral["times"].tolist()
        rows["rms"] = result.spectral["rms"].tolist()
        rows["centroid_hz"] = result.spectral["centroid"].tolist()
        rows["rolloff_hz"] = result.spectral["rolloff"].tolist()
        rows["bandwidth_hz"] = result.spectral["bandwidth"].tolist()
        rows["flatness"] = result.spectral["flatness"].tolist()
    elif result.stft:
        rows["time"] = result.stft["times"].tolist()

    n_rows = len(rows.get("time", []))

    if result.mfcc and n_rows:
        coeffs = result.mfcc["coefficients"]  # (n_mfcc, T_mfcc)
        # Interpolate to match row count if needed
        T_mfcc = coeffs.shape[1]
        for i in range(coeffs.shape[0]):
            if T_mfcc == n_rows:
                rows[f"mfcc_{i}"] = coeffs[i].tolist()
            else:
                rows[f"mfcc_{i}"] = np.interp(
                    np.linspace(0, 1, n_rows),
                    np.linspace(0, 1, T_mfcc),
                    coeffs[i],
                ).tolist()

    if result.chroma and n_rows:
        chroma_vals = result.chroma["values"]  # (12, T_chroma)
        notes = result.chroma["notes"]
        T_chr = chroma_vals.shape[1]
        for i, note in enumerate(notes):
            if T_chr == n_rows:
                rows[f"chroma_{note}"] = chroma_vals[i].tolist()
            else:
                rows[f"chroma_{note}"] = np.interp(
                    np.linspace(0, 1, n_rows),
                    np.linspace(0, 1, T_chr),
                    chroma_vals[i],
                ).tolist()

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return out_path


def export_npz(result, output_dir: str, stem: Optional[str] = None) -> Path:
    """Export AnalysisResult to a compressed NumPy .npz file.

    Arrays stored by key, e.g. stft_magnitude_db, mel_power_db, mfcc_coefficients, etc.
    Most efficient format for large files and downstream ML pipelines.
    """
    from audio_alien.core.pipeline import AnalysisResult
    assert isinstance(result, AnalysisResult)

    name = stem or Path(result.metadata.get("filename", "analysis")).stem
    out_path = _make_output_path(output_dir, name, ".npz")

    arrays = {}

    if result.stft:
        arrays["stft_times"] = result.stft["times"]
        arrays["stft_freqs"] = result.stft["freqs"]
        arrays["stft_magnitude_db"] = result.stft["magnitude_db"]

    if result.mel:
        arrays["mel_times"] = result.mel["times"]
        arrays["mel_freqs"] = result.mel["mel_freqs"]
        arrays["mel_power_db"] = result.mel["power_db"]

    if result.mfcc:
        arrays["mfcc_times"] = result.mfcc["times"]
        arrays["mfcc_coefficients"] = result.mfcc["coefficients"]

    if result.chroma:
        arrays["chroma_times"] = result.chroma["times"]
        arrays["chroma_values"] = result.chroma["values"]

    if result.spectral:
        for k in ("times", "centroid", "rolloff", "bandwidth", "flatness", "rms"):
            arrays[f"spectral_{k}"] = result.spectral[k]

    if result.onsets:
        arrays["onset_frames"] = result.onsets["onset_frames"]
        arrays["onset_times"] = result.onsets["onset_times"]

    if result.beats:
        arrays["beat_frames"] = result.beats["beat_frames"]
        arrays["beat_times"] = result.beats["beat_times"]
        arrays["tempo"] = np.array([result.beats["tempo"]], dtype=np.float32)

    np.savez_compressed(str(out_path), **arrays)
    return out_path


def export_all(result, output_dir: str, stem: Optional[str] = None) -> dict:
    """Export to all formats. Returns dict of {format: path}."""
    paths = {}
    paths["json"] = export_json(result, output_dir, stem)
    paths["csv"] = export_csv(result, output_dir, stem)
    paths["npz"] = export_npz(result, output_dir, stem)
    return paths
