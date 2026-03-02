"""Dash layout definitions for Audio-alien web UI."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html


ANALYSIS_MODES = [
    {"label": "Spectrogram (STFT)", "value": "stft"},
    {"label": "Mel Spectrogram", "value": "mel"},
    {"label": "MFCC", "value": "mfcc"},
    {"label": "Chromagram", "value": "chroma"},
    {"label": "3D Surface", "value": "3d"},
]

FILTER_OPTIONS = [
    {"label": "Harmonic Component", "value": "harmonic"},
    {"label": "Percussive Component", "value": "percussive"},
    {"label": "Onset Markers", "value": "onsets"},
    {"label": "Beat Grid", "value": "beats"},
    {"label": "Noise Floor", "value": "noise_floor"},
    {"label": "Spectral Centroid", "value": "centroid"},
    {"label": "Spectral Rolloff", "value": "rolloff"},
]

EXPORT_FORMATS = [
    {"label": "JSON (analysis-ready)", "value": "json"},
    {"label": "CSV (tabular)", "value": "csv"},
    {"label": "NPZ (NumPy compressed)", "value": "npz"},
    {"label": "All formats", "value": "all"},
]

COLORMAPS = ["Viridis", "Plasma", "Inferno", "Magma", "Hot", "RdBu", "Turbo"]


def _file_input_local() -> html.Div:
    return html.Div([
        dbc.Label("Local file path"),
        dbc.InputGroup([
            dbc.Input(
                id="local-file-path",
                placeholder="/path/to/audio.wav",
                type="text",
                debounce=True,
            ),
            dbc.Button("Load", id="load-local-btn", color="primary"),
        ]),
        html.Small("Supports WAV, FLAC, MP3, OGG, AIFF", className="text-muted"),
    ], id="file-input-local")


def _file_input_cloud() -> html.Div:
    return html.Div([
        dbc.Label("Upload audio file"),
        dcc.Upload(
            id="upload-audio",
            children=html.Div([
                "Drag and drop or ",
                html.A("click to select a file"),
            ]),
            style={
                "width": "100%",
                "height": "80px",
                "lineHeight": "80px",
                "borderWidth": "2px",
                "borderStyle": "dashed",
                "borderRadius": "8px",
                "textAlign": "center",
                "cursor": "pointer",
            },
            max_size=200 * 1024 * 1024,  # 200 MB
        ),
        html.Small("Max 200 MB. Supports WAV, FLAC, MP3, OGG, AIFF", className="text-muted"),
    ], id="file-input-cloud")


def build_layout(is_cloud: bool = False) -> dbc.Container:
    """Build the full Dash application layout."""
    file_input = _file_input_cloud() if is_cloud else _file_input_local()

    return dbc.Container(
        fluid=True,
        children=[
            # Header
            dbc.Row([
                dbc.Col([
                    html.H2("Audio-alien", className="text-primary fw-bold mb-0"),
                    html.Small("Interactive Frequency Analyzer", className="text-muted"),
                ], width="auto"),
                dbc.Col([
                    dbc.Badge(
                        "Cloud Mode" if is_cloud else "Local Mode",
                        color="info" if is_cloud else "secondary",
                        className="ms-2 align-middle",
                    ),
                ], className="d-flex align-items-center"),
            ], className="py-3 border-bottom mb-3"),

            dbc.Row([
                # ── Left Sidebar: Controls ────────────────────────────────
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("File Input"),
                        dbc.CardBody(file_input),
                    ], className="mb-3"),

                    dbc.Card([
                        dbc.CardHeader("Analysis Mode"),
                        dbc.CardBody([
                            dcc.RadioItems(
                                id="analysis-mode",
                                options=ANALYSIS_MODES,
                                value="stft",
                                labelStyle={"display": "block", "marginBottom": "6px"},
                            ),
                        ]),
                    ], className="mb-3"),

                    dbc.Card([
                        dbc.CardHeader("Overlay Filters"),
                        dbc.CardBody([
                            dcc.Checklist(
                                id="filter-checklist",
                                options=FILTER_OPTIONS,
                                value=[],
                                labelStyle={"display": "block", "marginBottom": "6px"},
                            ),
                        ]),
                    ], className="mb-3"),

                    dbc.Card([
                        dbc.CardHeader("Display"),
                        dbc.CardBody([
                            dbc.Label("Rolling window (frames)"),
                            dcc.Slider(
                                id="window-slider",
                                min=50, max=500, step=50, value=200,
                                marks={50: "50", 200: "200", 500: "500"},
                            ),
                            dbc.Label("Colormap", className="mt-3"),
                            dcc.Dropdown(
                                id="colormap-dropdown",
                                options=[{"label": c, "value": c} for c in COLORMAPS],
                                value="Viridis",
                                clearable=False,
                            ),
                        ]),
                    ], className="mb-3"),

                    dbc.Card([
                        dbc.CardHeader("Export"),
                        dbc.CardBody([
                            dcc.Dropdown(
                                id="export-format",
                                options=EXPORT_FORMATS,
                                value="json",
                                clearable=False,
                            ),
                            dbc.Button(
                                "Export",
                                id="export-btn",
                                color="success",
                                className="mt-2 w-100",
                            ),
                            dcc.Download(id="export-download"),
                            html.Div(id="export-status", className="mt-2 text-muted small"),
                        ]),
                    ], className="mb-3"),

                ], width=3),

                # ── Main Content: Visualizations ──────────────────────────
                dbc.Col([
                    # Status / Info bar
                    dbc.Alert(
                        id="status-alert",
                        children="Load an audio file to begin.",
                        color="secondary",
                        className="py-2 mb-3",
                        is_open=True,
                    ),

                    # Audio info strip
                    html.Div(id="audio-info-strip", className="mb-3"),

                    # Main spectrogram / heatmap
                    dbc.Card([
                        dbc.CardHeader([
                            html.Span("Spectrogram", id="main-panel-title"),
                            dbc.Badge("Live", id="live-badge", color="success",
                                      className="ms-2", style={"display": "none"}),
                        ]),
                        dbc.CardBody([
                            dcc.Graph(
                                id="main-spectrogram",
                                config={"displayModeBar": True, "scrollZoom": True},
                                style={"height": "380px"},
                            ),
                        ]),
                    ], className="mb-3"),

                    dbc.Row([
                        # Waveform
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Waveform"),
                                dbc.CardBody([
                                    dcc.Graph(
                                        id="waveform-graph",
                                        config={"displayModeBar": False},
                                        style={"height": "180px"},
                                    ),
                                ]),
                            ]),
                        ], width=6),

                        # Real-time FFT bar
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Frequency Bars (Live FFT)"),
                                dbc.CardBody([
                                    dcc.Graph(
                                        id="fft-bars",
                                        config={"displayModeBar": False},
                                        style={"height": "180px"},
                                    ),
                                ]),
                            ]),
                        ], width=6),
                    ], className="mb-3"),

                    # 3D surface (initially hidden)
                    html.Div(
                        id="3d-panel",
                        children=[
                            dbc.Card([
                                dbc.CardHeader("3D Spectrogram Surface"),
                                dbc.CardBody([
                                    dcc.Graph(
                                        id="3d-surface",
                                        config={"displayModeBar": True},
                                        style={"height": "450px"},
                                    ),
                                ]),
                            ]),
                        ],
                        style={"display": "none"},
                    ),

                    # Streaming interval
                    dcc.Interval(id="stream-interval", interval=150, n_intervals=0, disabled=True),

                ], width=9),
            ]),

            # Hidden state stores
            dcc.Store(id="analysis-store", data={}),
            dcc.Store(id="stream-state", data={"running": False, "chunk": 0}),
            dcc.Store(id="audio-store", data=None),
        ],
        style={"fontFamily": "Inter, system-ui, sans-serif"},
    )
