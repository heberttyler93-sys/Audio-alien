"""Audio file loading: full load, chunked streaming, and bytes-based upload."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Generator, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa


def load_file(path: str | Path, sr: Optional[int] = 22050) -> Tuple[np.ndarray, int]:
    """Load an entire audio file and resample to target sample rate.

    Returns:
        y: mono float32 audio array
        sr: actual sample rate used
    """
    y, file_sr = librosa.load(str(path), sr=sr, mono=True)
    return y, file_sr


def stream_file(
    path: str | Path,
    chunk_size: int = 4096,
    sr: Optional[int] = 22050,
) -> Generator[Tuple[np.ndarray, int, int], None, None]:
    """Yield (chunk, sample_rate, chunk_index) tuples by streaming from disk.

    Reads in native format then resamples per block to avoid loading all at once.
    chunk_size is in samples at the native file rate; resampling is applied after.
    """
    path = str(path)
    with sf.SoundFile(path) as f:
        native_sr = f.samplerate
        resample = (sr is not None and sr != native_sr)
        chunk_index = 0

        while True:
            block = f.read(chunk_size, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            # Convert to mono
            mono = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
            if resample:
                mono = librosa.resample(mono, orig_sr=native_sr, target_sr=sr)
                out_sr = sr
            else:
                out_sr = native_sr
            yield mono, out_sr, chunk_index
            chunk_index += 1


def load_from_bytes(
    data: bytes,
    sr: Optional[int] = 22050,
    content_type: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """Load audio from raw bytes (e.g. from a Dash dcc.Upload component).

    The content_type hint is unused by soundfile (it auto-detects format)
    but kept for API clarity.
    """
    buf = io.BytesIO(data)
    y, file_sr = sf.read(buf, dtype="float32", always_2d=True)
    # Convert to mono
    mono = y.mean(axis=1) if y.ndim == 2 and y.shape[1] > 1 else y[:, 0] if y.ndim == 2 else y
    if sr is not None and sr != file_sr:
        mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        return mono, sr
    return mono, file_sr


def get_audio_info(path: str | Path) -> dict:
    """Return metadata about an audio file without loading the audio data."""
    path = str(path)
    with sf.SoundFile(path) as f:
        duration = f.frames / f.samplerate
        return {
            "path": str(path),
            "filename": Path(path).name,
            "sample_rate": f.samplerate,
            "channels": f.channels,
            "frames": f.frames,
            "duration_seconds": round(duration, 4),
            "format": f.format,
            "subtype": f.subtype,
        }
