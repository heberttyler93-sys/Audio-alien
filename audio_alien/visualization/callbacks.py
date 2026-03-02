"""Dash callbacks for Audio-alien: file loading, streaming, and visualization updates."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback, no_update, ctx
from dash.exceptions import PreventUpdate

from audio_alien.config import Config
from audio_alien.core.loader import get_audio_info, load_file, load_from_bytes
from audio_alien.core.filters import estimate_noise_floor, spectral_gate
from audio_alien.core.pipeline import analyze_file, run_full_analysis_sync
from audio_alien.streaming.streamer import AudioStreamer, RollingBuffer
from audio_alien.streaming.worker import WorkerPool


# ── Module-level streaming state (shared across callbacks) ──────────────────

_rolling_buffer: RollingBuffer = RollingBuffer(maxlen=200)
_streamer: Optional[AudioStreamer] = None
_worker_pool: Optional[WorkerPool] = None
_analysis_cache: dict = {}
_config: Optional[Config] = None


def _get_config() -> Config:
    global _config
    if _config is None:
        from audio_alien.config import load_config
        _config = load_config()
    return _config


def _empty_figure(message: str = "") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message or "No data",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#888"},
    )
    fig.update_layout(
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font_color="#eee",
        margin={"l": 40, "r": 20, "t": 20, "b": 40},
    )
    return fig


def _dark_layout(**kwargs) -> dict:
    base = {
        "paper_bgcolor": "#1a1a2e",
        "plot_bgcolor": "#16213e",
        "font": {"color": "#eee", "size": 11},
        "margin": {"l": 50, "r": 20, "t": 20, "b": 40},
    }
    base.update(kwargs)
    return base


def register_callbacks(app, config: Config) -> None:
    """Register all Dash callbacks on the app instance."""
    global _config
    _config = config

    # ── Load audio file (local path) ────────────────────────────────────────

    @app.callback(
        Output("audio-store", "data"),
        Output("status-alert", "children"),
        Output("status-alert", "color"),
        Input("load-local-btn", "n_clicks"),
        State("local-file-path", "value"),
        prevent_initial_call=True,
    )
    def load_local_file(n_clicks, path):
        if not path:
            return no_update, "Enter a file path.", "warning"
        p = Path(path)
        if not p.exists():
            return no_update, f"File not found: {path}", "danger"
        try:
            info = get_audio_info(p)
            return (
                {"path": str(p), "source": "local"},
                f"Loaded: {p.name} — {info['duration_seconds']:.2f}s | {info['sample_rate']} Hz | {info['channels']}ch",
                "success",
            )
        except Exception as e:
            return no_update, f"Error loading file: {e}", "danger"

    # ── Upload audio (cloud mode) ────────────────────────────────────────────

    @app.callback(
        Output("audio-store", "data", allow_duplicate=True),
        Output("status-alert", "children", allow_duplicate=True),
        Output("status-alert", "color", allow_duplicate=True),
        Input("upload-audio", "contents"),
        State("upload-audio", "filename"),
        prevent_initial_call=True,
    )
    def load_uploaded_file(contents, filename):
        if contents is None:
            raise PreventUpdate
        try:
            _type, b64 = contents.split(",", 1)
            raw = base64.b64decode(b64)
            # Write to temp file so info can be read
            suffix = Path(filename).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            info = get_audio_info(tmp_path)
            return (
                {"path": tmp_path, "source": "upload", "original_name": filename},
                f"Uploaded: {filename} — {info['duration_seconds']:.2f}s | {info['sample_rate']} Hz",
                "success",
            )
        except Exception as e:
            return no_update, f"Upload error: {e}", "danger"

    # ── Run full analysis when audio is loaded ──────────────────────────────

    @app.callback(
        Output("analysis-store", "data"),
        Output("audio-info-strip", "children"),
        Output("stream-interval", "disabled"),
        Output("live-badge", "style"),
        Input("audio-store", "data"),
        State("analysis-mode", "value"),
        State("filter-checklist", "value"),
        prevent_initial_call=True,
    )
    def run_analysis(audio_data, mode, active_filters):
        if not audio_data:
            raise PreventUpdate

        path = audio_data["path"]
        cfg = _get_config()

        try:
            modes = ["stft", "mel", "mfcc", "chroma", "spectral"]
            filters = list(active_filters or [])
            # Always compute onsets and beats for overlays
            extra = [f for f in ["onsets", "beats"] if f not in filters]
            filters += extra

            result = analyze_file(path, cfg, modes=modes, active_filters=filters)
            _analysis_cache["result"] = result

            # Start streamer for live FFT bars
            global _streamer, _worker_pool
            if _streamer:
                _streamer.stop()
            _rolling_buffer.clear()
            _streamer = AudioStreamer(cfg)
            _worker_pool = WorkerPool(cfg, _rolling_buffer)
            _streamer.start(path)
            _worker_pool.start(_streamer.chunk_queue)

            # Serializable summary for dcc.Store
            summary = result.summary()

            from dash import html
            import dash_bootstrap_components as dbc
            info_strip = dbc.Row([
                dbc.Col(dbc.Badge(f"SR: {summary['sample_rate']} Hz", color="secondary"), width="auto"),
                dbc.Col(dbc.Badge(f"Duration: {summary['duration_seconds']:.2f}s", color="secondary"), width="auto"),
                dbc.Col(dbc.Badge(f"BPM: {summary.get('estimated_bpm', '?')}", color="info"), width="auto"),
                dbc.Col(dbc.Badge(f"Onsets: {summary.get('onset_count', '?')}", color="info"), width="auto"),
                dbc.Col(dbc.Badge(f"Centroid: {summary.get('mean_centroid_hz', '?')} Hz", color="warning"), width="auto"),
            ], className="g-2")

            return summary, info_strip, False, {"display": "inline"}
        except Exception as e:
            return {}, f"Analysis error: {e}", True, {"display": "none"}

    # ── Main spectrogram / heatmap ──────────────────────────────────────────

    @app.callback(
        Output("main-spectrogram", "figure"),
        Output("main-panel-title", "children"),
        Input("analysis-mode", "value"),
        Input("filter-checklist", "value"),
        Input("colormap-dropdown", "value"),
        State("analysis-store", "data"),
        prevent_initial_call=True,
    )
    def update_main_spectrogram(mode, active_filters, colormap, analysis_summary):
        result = _analysis_cache.get("result")
        if result is None:
            return _empty_figure("Load an audio file to view the spectrogram."), "Spectrogram"

        active_filters = active_filters or []
        fig = go.Figure()

        if mode == "stft" and result.stft:
            data = result.stft
            z = data["magnitude_db"]
            y_axis = data["freqs"]
            title = "Spectrogram (STFT)"
            if "noise_floor" in active_filters:
                nf = estimate_noise_floor(z)
                z = z - nf[:, None]
        elif mode == "mel" and result.mel:
            data = result.mel
            z = data["power_db"]
            y_axis = data["mel_freqs"]
            title = "Mel Spectrogram"
        elif mode == "mfcc" and result.mfcc:
            data = result.mfcc
            z = data["coefficients"]
            y_axis = np.arange(z.shape[0])
            title = "MFCC Coefficients"
        elif mode == "chroma" and result.chroma:
            data = result.chroma
            z = data["values"]
            y_axis = np.arange(12)
            title = "Chromagram"
        elif mode == "3d":
            return _build_3d_surface(result, colormap), "3D Spectrogram Surface"
        else:
            return _empty_figure(f"Mode '{mode}' data not available."), mode

        fig.add_trace(go.Heatmap(
            z=z,
            x=data["times"],
            y=y_axis,
            colorscale=colormap,
            showscale=True,
            colorbar={"title": "dB", "thickness": 12},
        ))

        # Overlay filters
        if "onsets" in active_filters and result.onsets:
            for t in result.onsets["onset_times"]:
                fig.add_vline(x=float(t), line_color="white", line_width=0.7, opacity=0.6)

        if "beats" in active_filters and result.beats:
            for t in result.beats["beat_times"]:
                fig.add_vline(x=float(t), line_color="cyan", line_width=0.8,
                              line_dash="dot", opacity=0.5)

        if "centroid" in active_filters and result.spectral:
            fig.add_trace(go.Scatter(
                x=result.spectral["times"],
                y=result.spectral["centroid"],
                mode="lines",
                line={"color": "orange", "width": 1.5},
                name="Centroid",
            ))

        if "rolloff" in active_filters and result.spectral:
            fig.add_trace(go.Scatter(
                x=result.spectral["times"],
                y=result.spectral["rolloff"],
                mode="lines",
                line={"color": "red", "width": 1.5, "dash": "dash"},
                name="Rolloff",
            ))

        fig.update_layout(
            **_dark_layout(
                xaxis={"title": "Time (s)"},
                yaxis={"title": "Frequency (Hz)" if mode in ("stft", "mel") else ""},
            )
        )
        return fig, title

    # ── Waveform ────────────────────────────────────────────────────────────

    @app.callback(
        Output("waveform-graph", "figure"),
        Input("analysis-store", "data"),
        State("audio-store", "data"),
        prevent_initial_call=True,
    )
    def update_waveform(analysis_summary, audio_data):
        if not audio_data:
            raise PreventUpdate
        cfg = _get_config()
        try:
            y, sr = load_file(audio_data["path"], sr=cfg.audio.sample_rate)
        except Exception:
            return _empty_figure("Could not load waveform.")

        # Downsample for display
        max_pts = 4000
        step = max(1, len(y) // max_pts)
        y_ds = y[::step]
        t_ds = np.arange(len(y_ds)) * step / sr

        result = _analysis_cache.get("result")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=t_ds, y=y_ds,
            mode="lines",
            line={"color": "#7ecfff", "width": 0.8},
            name="Waveform",
        ))

        # Onset markers on waveform
        if result and result.onsets:
            for t in result.onsets["onset_times"]:
                fig.add_vline(x=float(t), line_color="orange", line_width=0.8, opacity=0.7)

        fig.update_layout(
            **_dark_layout(
                xaxis={"title": "Time (s)"},
                yaxis={"title": "Amplitude", "range": [-1.1, 1.1]},
            )
        )
        return fig

    # ── Live FFT bars ────────────────────────────────────────────────────────

    @app.callback(
        Output("fft-bars", "figure"),
        Output("stream-state", "data"),
        Input("stream-interval", "n_intervals"),
        State("stream-state", "data"),
        prevent_initial_call=True,
    )
    def update_fft_bars(n_intervals, stream_state):
        frames = _rolling_buffer.snapshot()
        if not frames:
            return _empty_figure("Waiting for stream..."), stream_state

        latest = frames[-1]
        freqs = np.array(latest["freqs"])
        mag = np.array(latest["magnitude_db"])

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=freqs,
            y=mag,
            marker_color=mag,
            marker_colorscale="Viridis",
            showlegend=False,
        ))
        fig.update_layout(
            **_dark_layout(
                xaxis={
                    "title": "Frequency (Hz)",
                    "type": "log",
                    "range": [np.log10(20), np.log10(max(freqs[-1], 1000))],
                },
                yaxis={"title": "dB", "range": [-90, 0]},
                bargap=0,
            )
        )
        stream_state = {**stream_state, "chunk": latest["chunk_index"]}
        return fig, stream_state

    # ── Export ──────────────────────────────────────────────────────────────

    @app.callback(
        Output("export-download", "data"),
        Output("export-status", "children"),
        Input("export-btn", "n_clicks"),
        State("export-format", "value"),
        State("audio-store", "data"),
        prevent_initial_call=True,
    )
    def handle_export(n_clicks, fmt, audio_data):
        result = _analysis_cache.get("result")
        if result is None:
            return no_update, "No analysis data. Load a file first."

        from audio_alien.export.exporter import export_json, export_csv, export_npz, export_all
        cfg = _get_config()
        out_dir = cfg.export.output_dir
        stem = Path(result.metadata.get("filename", "analysis")).stem

        try:
            if fmt == "json":
                path = export_json(result, out_dir, stem)
                # Send as download
                with open(path) as f:
                    content = f.read()
                return dict(content=content, filename=f"{stem}.json"), f"Saved: {path}"

            elif fmt == "csv":
                path = export_csv(result, out_dir, stem)
                with open(path) as f:
                    content = f.read()
                return dict(content=content, filename=f"{stem}.csv"), f"Saved: {path}"

            elif fmt == "npz":
                path = export_npz(result, out_dir, stem)
                with open(path, "rb") as f:
                    content = base64.b64encode(f.read()).decode()
                return dict(base64=True, content=content, filename=f"{stem}.npz"), f"Saved: {path}"

            elif fmt == "all":
                paths = export_all(result, out_dir, stem)
                return no_update, f"Saved: {', '.join(str(p) for p in paths.values())}"

        except Exception as e:
            return no_update, f"Export error: {e}"

        return no_update, "Done."

    # ── 3D panel visibility ─────────────────────────────────────────────────

    @app.callback(
        Output("3d-panel", "style"),
        Output("3d-surface", "figure"),
        Input("analysis-mode", "value"),
        State("colormap-dropdown", "value"),
        prevent_initial_call=True,
    )
    def toggle_3d(mode, colormap):
        if mode != "3d":
            return {"display": "none"}, no_update
        result = _analysis_cache.get("result")
        if result is None:
            return {"display": "block"}, _empty_figure("Load a file first.")
        return {"display": "block"}, _build_3d_surface(result, colormap)


def _build_3d_surface(result, colormap: str = "Viridis") -> go.Figure:
    if result.stft is None:
        return _empty_figure("STFT data not available for 3D view.")

    data = result.stft
    z = data["magnitude_db"]
    times = data["times"]
    freqs = data["freqs"]

    # Downsample for performance
    t_step = max(1, len(times) // 200)
    f_step = max(1, len(freqs) // 150)
    z_ds = z[::f_step, ::t_step]
    times_ds = times[::t_step]
    freqs_ds = freqs[::f_step]

    fig = go.Figure(data=[
        go.Surface(
            z=z_ds,
            x=times_ds,
            y=freqs_ds,
            colorscale=colormap,
            showscale=True,
            colorbar={"title": "dB", "thickness": 12},
        )
    ])
    fig.update_layout(
        paper_bgcolor="#1a1a2e",
        scene={
            "xaxis_title": "Time (s)",
            "yaxis_title": "Frequency (Hz)",
            "zaxis_title": "dB",
            "bgcolor": "#16213e",
        },
        font={"color": "#eee"},
        margin={"l": 0, "r": 0, "t": 20, "b": 0},
    )
    return fig
