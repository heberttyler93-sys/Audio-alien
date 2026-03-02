"""Textual TUI application — terminal-based frequency analyzer.

Controls:
  Space  — pause / resume streaming
  m      — cycle through analysis modes
  f      — toggle filter overlay
  e      — export current analysis
  q      — quit
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Container, Horizontal, Vertical
    from textual.reactive import reactive
    from textual.widgets import Footer, Header, Label, ProgressBar, Static
    from textual_plotext import PlotextPlot
    _TEXTUAL_AVAILABLE = True
except ImportError:
    _TEXTUAL_AVAILABLE = False


MODES = ["stft", "mel", "mfcc", "chroma"]
FILTER_NAMES = ["none", "harmonic", "percussive", "onsets"]


if _TEXTUAL_AVAILABLE:
    class SpectrogramWidget(PlotextPlot):
        """Renders a scrolling spectrogram as a Plotext heatmap."""

        DEFAULT_CSS = """
        SpectrogramWidget {
            height: 20;
        }
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._frames: list = []
            self._mode = "stft"

        def update_frames(self, frames: list, mode: str = "stft") -> None:
            self._frames = frames
            self._mode = mode
            self.refresh()

        def on_mount(self) -> None:
            self._draw()

        def _on_plot(self) -> None:
            self._draw()

        def _draw(self) -> None:
            import plotext as plt
            plt.clf()
            if not self._frames:
                plt.title("Waiting for audio data...")
                return

            # Build a 2D matrix from rolling FFT frames
            mags = [np.array(f["magnitude_db"]) for f in self._frames[-80:]]
            if not mags:
                return
            # Trim all to same length
            min_len = min(len(m) for m in mags)
            matrix = np.array([m[:min_len] for m in mags]).T  # (freq_bins, time_frames)

            # Subsample for terminal resolution
            f_step = max(1, matrix.shape[0] // 40)
            matrix_ds = matrix[::f_step, :]

            plt.matrix_plot(matrix_ds.tolist())
            plt.title(f"Spectrogram [{self._mode}] — {len(self._frames)} frames")
            plt.xlabel("Time frames →")
            plt.ylabel("Freq bins ↑")

    class FFTBarsWidget(PlotextPlot):
        """Renders real-time FFT bar chart for the latest chunk."""

        DEFAULT_CSS = """
        FFTBarsWidget {
            height: 12;
        }
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._latest: Optional[dict] = None

        def update_frame(self, frame: dict) -> None:
            self._latest = frame
            self.refresh()

        def _on_plot(self) -> None:
            import plotext as plt
            plt.clf()
            if not self._latest:
                plt.title("No FFT data yet")
                return
            freqs = np.array(self._latest["freqs"])
            mag = np.array(self._latest["magnitude_db"])
            # Log-spaced bins for display
            step = max(1, len(freqs) // 64)
            plt.bar(freqs[::step].tolist(), mag[::step].tolist())
            plt.title("Live FFT")
            plt.xlabel("Hz")
            plt.ylabel("dB")

    class InfoBar(Static):
        """Small status line showing current analysis metadata."""
        text: reactive[str] = reactive("Ready")

        def render(self) -> str:
            return self.text

    class AudioAlienTUI(App):
        """Main Textual TUI application."""

        CSS = """
        Screen { background: #1a1a2e; }
        Header { background: #0f3460; }
        Footer { background: #0f3460; }
        InfoBar { height: 1; background: #16213e; color: #aef; padding: 0 1; }
        Label { color: #7ecfff; }
        """

        BINDINGS = [
            Binding("space", "toggle_pause", "Pause/Resume"),
            Binding("m", "next_mode", "Next Mode"),
            Binding("f", "next_filter", "Toggle Filter"),
            Binding("e", "export", "Export"),
            Binding("q", "quit", "Quit"),
        ]

        def __init__(self, path: str, config, **kwargs):
            super().__init__(**kwargs)
            self.audio_path = path
            self.config = config
            self._paused = False
            self._mode_idx = 0
            self._filter_idx = 0
            self._analysis_result = None
            self._rolling_buffer = None
            self._streamer = None
            self._worker_pool = None
            self._update_timer = None

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Vertical():
                yield InfoBar(id="info-bar")
                yield SpectrogramWidget(id="spectrogram")
                yield FFTBarsWidget(id="fft-bars")
            yield Footer()

        def on_mount(self) -> None:
            self._start_analysis()
            self.set_interval(0.15, self._tick)

        def _start_analysis(self) -> None:
            from audio_alien.core.pipeline import analyze_file
            from audio_alien.streaming.streamer import AudioStreamer, RollingBuffer
            from audio_alien.streaming.worker import WorkerPool

            self._rolling_buffer = RollingBuffer(maxlen=self.config.streaming.rolling_window)

            def _bg():
                self._analysis_result = analyze_file(
                    self.audio_path, self.config,
                    modes=["stft", "mel", "mfcc", "chroma", "spectral"],
                    active_filters=["onsets", "beats"],
                    )
                # Start streaming
                self._streamer = AudioStreamer(self.config)
                self._worker_pool = WorkerPool(self.config, self._rolling_buffer)
                self._streamer.start(self.audio_path)
                self._worker_pool.start(self._streamer.chunk_queue)

            threading.Thread(target=_bg, daemon=True, name="TUIAnalysis").start()

        def _tick(self) -> None:
            if self._paused:
                return
            frames = self._rolling_buffer.snapshot() if self._rolling_buffer else []
            mode = MODES[self._mode_idx]
            spec: SpectrogramWidget = self.query_one("#spectrogram", SpectrogramWidget)
            spec.update_frames(frames, mode=mode)
            fft_w: FFTBarsWidget = self.query_one("#fft-bars", FFTBarsWidget)
            if frames:
                fft_w.update_frame(frames[-1])

            info: InfoBar = self.query_one("#info-bar", InfoBar)
            n = len(frames)
            meta = self._analysis_result.metadata if self._analysis_result else {}
            bpm = ""
            if self._analysis_result and self._analysis_result.beats:
                bpm = f" | BPM: {self._analysis_result.beats['tempo']:.1f}"
            dur = meta.get("duration_seconds", "?")
            sr = meta.get("sample_rate", "?")
            fname = Path(self.audio_path).name
            filt = FILTER_NAMES[self._filter_idx]
            info.text = (
                f" {fname}  sr={sr}  dur={dur}s{bpm}"
                f"  mode={mode}  filter={filt}  frames={n}"
                f"  [PAUSED]" if self._paused else
                f" {fname}  sr={sr}  dur={dur}s{bpm}"
                f"  mode={mode}  filter={filt}  frames={n}"
            )

        def action_toggle_pause(self) -> None:
            self._paused = not self._paused
            if self._streamer:
                if self._paused:
                    self._streamer.stop()
                else:
                    self._streamer.start(self.audio_path)
                    if self._worker_pool:
                        self._worker_pool.start(self._streamer.chunk_queue)

        def action_next_mode(self) -> None:
            self._mode_idx = (self._mode_idx + 1) % len(MODES)

        def action_next_filter(self) -> None:
            self._filter_idx = (self._filter_idx + 1) % len(FILTER_NAMES)

        def action_export(self) -> None:
            if self._analysis_result is None:
                self.notify("Analysis not complete yet.", severity="warning")
                return
            from audio_alien.export.exporter import export_all
            paths = export_all(self._analysis_result, self.config.export.output_dir)
            self.notify(f"Exported to {self.config.export.output_dir}", severity="information")

        def on_unmount(self) -> None:
            if self._streamer:
                self._streamer.stop()


def run_tui(path: str, config) -> None:
    """Launch the Textual TUI for a given audio file."""
    if not _TEXTUAL_AVAILABLE:
        from rich.console import Console
        Console().print(
            "[red]Textual is not installed.[/red] "
            "Run [bold]pip install textual textual-plotext[/bold] to enable the TUI."
        )
        return
    app = AudioAlienTUI(path=path, config=config)
    app.run()
