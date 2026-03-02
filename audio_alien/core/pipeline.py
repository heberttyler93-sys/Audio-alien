"""Async full-analysis pipeline using ThreadPoolExecutor for parallel feature computation."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from audio_alien.config import Config
from audio_alien.core import features as F
from audio_alien.core import filters as Filt
from audio_alien.core.loader import load_file


VALID_MODES = {"stft", "mel", "mfcc", "chroma", "spectral"}
VALID_FILTERS = {"harmonic", "percussive", "onsets", "beats", "noise_floor"}


@dataclass
class AnalysisResult:
    """Complete analysis result for one audio file."""
    metadata: dict = field(default_factory=dict)
    stft: Optional[dict] = None
    mel: Optional[dict] = None
    mfcc: Optional[dict] = None
    chroma: Optional[dict] = None
    spectral: Optional[dict] = None
    onsets: Optional[dict] = None
    beats: Optional[dict] = None
    harmonic: Optional[np.ndarray] = None
    percussive: Optional[np.ndarray] = None

    def summary(self) -> dict:
        out = {**self.metadata}
        if self.spectral:
            out["mean_centroid_hz"] = round(float(np.mean(self.spectral["centroid"])), 1)
            out["mean_rms"] = round(float(np.mean(self.spectral["rms"])), 6)
        if self.beats:
            out["estimated_bpm"] = round(self.beats["tempo"], 2)
        if self.onsets:
            out["onset_count"] = len(self.onsets["onset_frames"])
        return out


def _run_stft(y, sr, cfg): return F.compute_stft(y, sr, cfg)
def _run_mel(y, sr, cfg): return F.compute_mel(y, sr, cfg)
def _run_mfcc(y, sr, cfg): return F.compute_mfcc(y, sr, cfg)
def _run_chroma(y, sr, cfg): return F.compute_chroma(y, sr, cfg)
def _run_spectral(y, sr, cfg): return F.compute_spectral_features(y, sr, cfg)
def _run_onsets(y, sr, cfg): return Filt.detect_onsets(y, sr, cfg)
def _run_beats(y, sr, cfg): return Filt.beat_track(y, sr, cfg)
def _run_hp(y): return Filt.harmonic_percussive(y)


async def run_full_analysis(
    y: np.ndarray,
    sr: int,
    config: Config,
    modes: Optional[List[str]] = None,
    active_filters: Optional[List[str]] = None,
    filename: str = "",
) -> AnalysisResult:
    """Run all requested analysis modes in parallel via a thread pool.

    Args:
        y: mono float32 audio array
        sr: sample rate
        config: Config instance
        modes: list of modes to compute, e.g. ["stft", "mel", "chroma"]
                None → compute all
        active_filters: list of filters to apply, e.g. ["onsets", "beats"]
                None → none
        filename: used for metadata
    """
    modes = set(modes or VALID_MODES)
    active_filters = set(active_filters or [])
    cfg = config.analysis

    duration = len(y) / sr
    result = AnalysisResult(
        metadata={
            "filename": filename,
            "duration_seconds": round(duration, 4),
            "sample_rate": sr,
            "total_samples": len(y),
        }
    )

    loop = asyncio.get_event_loop()
    max_workers = config.streaming.worker_threads

    tasks: dict[str, tuple] = {}
    if "stft" in modes:
        tasks["stft"] = (_run_stft, y, sr, cfg)
    if "mel" in modes:
        tasks["mel"] = (_run_mel, y, sr, cfg)
    if "mfcc" in modes:
        tasks["mfcc"] = (_run_mfcc, y, sr, cfg)
    if "chroma" in modes:
        tasks["chroma"] = (_run_chroma, y, sr, cfg)
    if "spectral" in modes:
        tasks["spectral"] = (_run_spectral, y, sr, cfg)
    if "onsets" in active_filters:
        tasks["onsets"] = (_run_onsets, y, sr, cfg)
    if "beats" in active_filters:
        tasks["beats"] = (_run_beats, y, sr, cfg)
    if "harmonic" in active_filters or "percussive" in active_filters:
        tasks["hp"] = (_run_hp, y)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for key, args in tasks.items():
            fn, *fn_args = args
            futures[executor.submit(fn, *fn_args)] = key

        futures_done = {
            key: await loop.run_in_executor(None, lambda k=key, a=args: args[0](*args[1:]))
            for key, args in tasks.items()
        }

    for key, data in futures_done.items():
        if key == "stft":
            result.stft = data
        elif key == "mel":
            result.mel = data
        elif key == "mfcc":
            result.mfcc = data
        elif key == "chroma":
            result.chroma = data
        elif key == "spectral":
            result.spectral = data
        elif key == "onsets":
            result.onsets = data
        elif key == "beats":
            result.beats = data
        elif key == "hp":
            result.harmonic, result.percussive = data

    return result


def run_full_analysis_sync(
    y: np.ndarray,
    sr: int,
    config: Config,
    modes: Optional[List[str]] = None,
    active_filters: Optional[List[str]] = None,
    filename: str = "",
) -> AnalysisResult:
    """Synchronous version of run_full_analysis using ThreadPoolExecutor directly."""
    modes = set(modes or VALID_MODES)
    active_filters = set(active_filters or [])
    cfg = config.analysis

    duration = len(y) / sr
    result = AnalysisResult(
        metadata={
            "filename": filename,
            "duration_seconds": round(duration, 4),
            "sample_rate": sr,
            "total_samples": len(y),
        }
    )

    tasks: dict[str, tuple] = {}
    if "stft" in modes:
        tasks["stft"] = (_run_stft, y, sr, cfg)
    if "mel" in modes:
        tasks["mel"] = (_run_mel, y, sr, cfg)
    if "mfcc" in modes:
        tasks["mfcc"] = (_run_mfcc, y, sr, cfg)
    if "chroma" in modes:
        tasks["chroma"] = (_run_chroma, y, sr, cfg)
    if "spectral" in modes:
        tasks["spectral"] = (_run_spectral, y, sr, cfg)
    if "onsets" in active_filters:
        tasks["onsets"] = (_run_onsets, y, sr, cfg)
    if "beats" in active_filters:
        tasks["beats"] = (_run_beats, y, sr, cfg)
    if "harmonic" in active_filters or "percussive" in active_filters:
        tasks["hp"] = (_run_hp, y)

    max_workers = config.streaming.worker_threads
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_key = {
            executor.submit(fn, *fn_args): key
            for key, (fn, *fn_args) in tasks.items()
        }
        for future in as_completed(future_to_key):
            key = future_to_key[future]
            data = future.result()
            if key == "stft":
                result.stft = data
            elif key == "mel":
                result.mel = data
            elif key == "mfcc":
                result.mfcc = data
            elif key == "chroma":
                result.chroma = data
            elif key == "spectral":
                result.spectral = data
            elif key == "onsets":
                result.onsets = data
            elif key == "beats":
                result.beats = data
            elif key == "hp":
                result.harmonic, result.percussive = data

    return result


def analyze_file(
    path: str,
    config: Config,
    modes: Optional[List[str]] = None,
    active_filters: Optional[List[str]] = None,
) -> AnalysisResult:
    """High-level convenience: load file and run full synchronous analysis."""
    y, sr = load_file(path, sr=config.audio.sample_rate)
    return run_full_analysis_sync(
        y, sr, config,
        modes=modes,
        active_filters=active_filters,
        filename=Path(path).name,
    )
