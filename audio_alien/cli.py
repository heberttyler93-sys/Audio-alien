"""Audio-alien CLI entry points (Click)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from audio_alien.config import load_config

console = Console()


def _load_cfg(config_file, cloud, local):
    cfg = load_config(config_file)
    if cloud:
        cfg.is_cloud = True
        cfg.server.host = "0.0.0.0"
    elif local:
        cfg.is_cloud = False
        cfg.server.host = "127.0.0.1"
    return cfg


@click.group()
@click.version_option(package_name="audio-alien")
def main():
    """Audio-alien — Interactive audio frequency analyzer."""


# ── serve ───────────────────────────────────────────────────────────────────

@main.command()
@click.option("--port", "-p", default=None, type=int, help="Server port (default: 8050)")
@click.option("--host", "-H", default=None, help="Bind host")
@click.option("--cloud", is_flag=True, default=False, help="Force cloud (upload) mode")
@click.option("--local", "local_mode", is_flag=True, default=False, help="Force local mode")
@click.option("--debug", is_flag=True, default=False, help="Enable Dash debug mode")
@click.option("--config", "config_file", default="config.yaml", show_default=True,
              help="Path to config.yaml")
def serve(port, host, cloud, local_mode, debug, config_file):
    """Launch the web UI (Dash + Plotly) in your browser.

    In Codespaces/Gitpod, port-forward port 8050 to access the UI.
    """
    cfg = _load_cfg(config_file, cloud, local_mode)
    if port:
        cfg.server.port = port
    if host:
        cfg.server.host = host
    if debug:
        cfg.server.debug = True

    mode_label = "cloud (upload)" if cfg.is_cloud else "local (path)"
    console.print(
        f"\n[bold cyan]Audio-alien[/bold cyan] web UI starting...\n"
        f"  Mode  : [yellow]{mode_label}[/yellow]\n"
        f"  URL   : [green]http://{cfg.server.host}:{cfg.server.port}[/green]\n"
    )

    from audio_alien.visualization.dash_app import run_server
    run_server(cfg)


# ── analyze (TUI) ────────────────────────────────────────────────────────────

@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--mode", "-m",
              type=click.Choice(["stft", "mel", "mfcc", "chroma"], case_sensitive=False),
              default="stft", show_default=True,
              help="Initial analysis mode")
@click.option("--filter", "-f", "active_filter",
              type=click.Choice(["none", "harmonic", "percussive", "onsets", "beats"],
                                case_sensitive=False),
              default="none", show_default=True,
              help="Active overlay filter")
@click.option("--config", "config_file", default="config.yaml", show_default=True)
def analyze(file, mode, active_filter, config_file):
    """Analyze FILE with a streaming terminal UI (Textual TUI).

    Keyboard shortcuts:\n
      Space — pause/resume  |  m — cycle mode  |  f — cycle filter  |  e — export  |  q — quit
    """
    cfg = _load_cfg(config_file, cloud=False, local=True)
    from audio_alien.visualization.tui import run_tui
    run_tui(path=file, config=cfg)


# ── capture ──────────────────────────────────────────────────────────────────

@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None,
              help="Output directory (default: ./exports)")
@click.option("--format", "-f", "fmt",
              type=click.Choice(["json", "csv", "npz", "all"], case_sensitive=False),
              default="json", show_default=True,
              help="Export format")
@click.option("--modes", "-m", default=None,
              help="Comma-separated analysis modes: stft,mel,mfcc,chroma,spectral (default: all)")
@click.option("--filters", default=None,
              help="Comma-separated filters: onsets,beats,harmonic,percussive (default: onsets,beats)")
@click.option("--config", "config_file", default="config.yaml", show_default=True)
def capture(file, output, fmt, modes, filters, config_file):
    """Full capture: extract ALL frequency data from FILE and export.

    Examples:\n
      audio-alien capture song.wav --format all --output ./results\n
      audio-alien capture clip.flac --modes stft,mel --format npz
    """
    cfg = _load_cfg(config_file, cloud=False, local=True)
    if output:
        cfg.export.output_dir = output

    mode_list = [m.strip() for m in modes.split(",")] if modes else None
    filter_list = [f.strip() for f in filters.split(",")] if filters else ["onsets", "beats"]

    from audio_alien.core.pipeline import analyze_file
    from audio_alien.export.exporter import export_json, export_csv, export_npz, export_all

    console.print(f"\n[cyan]Analyzing[/cyan] [bold]{file}[/bold]...")
    with console.status("Running parallel feature extraction..."):
        result = analyze_file(file, cfg, modes=mode_list, active_filters=filter_list)

    console.print(f"\n[green]Analysis complete.[/green]")
    _print_summary(result)

    console.print(f"\n[cyan]Exporting[/cyan] as [bold]{fmt}[/bold] → {cfg.export.output_dir}")
    stem = Path(result.metadata.get("filename", "analysis")).stem

    if fmt == "json":
        p = export_json(result, cfg.export.output_dir, stem)
        console.print(f"[green]Saved:[/green] {p}")
    elif fmt == "csv":
        p = export_csv(result, cfg.export.output_dir, stem)
        console.print(f"[green]Saved:[/green] {p}")
    elif fmt == "npz":
        p = export_npz(result, cfg.export.output_dir, stem)
        console.print(f"[green]Saved:[/green] {p}")
    elif fmt == "all":
        paths = export_all(result, cfg.export.output_dir, stem)
        for ext, p in paths.items():
            console.print(f"[green]Saved ({ext}):[/green] {p}")


# ── snapshot ─────────────────────────────────────────────────────────────────

@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
@click.option("--format", "-f", "fmt",
              type=click.Choice(["json", "csv", "npz"], case_sensitive=False),
              default="json", show_default=True)
@click.option("--config", "config_file", default="config.yaml", show_default=True)
def snapshot(file, output, fmt, config_file):
    """Lightweight snapshot: extract key spectral features from FILE (faster than capture)."""
    cfg = _load_cfg(config_file, cloud=False, local=True)
    if output:
        cfg.export.output_dir = output

    from audio_alien.core.pipeline import analyze_file
    from audio_alien.export.exporter import export_json, export_csv, export_npz

    console.print(f"\n[cyan]Snapshot[/cyan] [bold]{file}[/bold]...")
    with console.status("Extracting spectral features..."):
        result = analyze_file(file, cfg, modes=["stft", "spectral"], active_filters=["onsets"])

    _print_summary(result)
    stem = Path(result.metadata.get("filename", "analysis")).stem
    out_dir = cfg.export.output_dir

    if fmt == "json":
        p = export_json(result, out_dir, stem)
    elif fmt == "csv":
        p = export_csv(result, out_dir, stem)
    else:
        p = export_npz(result, out_dir, stem)

    console.print(f"\n[green]Saved:[/green] {p}")


# ── info ─────────────────────────────────────────────────────────────────────

@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, default=False, help="Output raw JSON")
def info(file, as_json):
    """Show metadata about an audio FILE without loading audio data."""
    from audio_alien.core.loader import get_audio_info
    data = get_audio_info(file)

    if as_json:
        click.echo(json.dumps(data, indent=2))
        return

    table = Table(title=f"Audio Info: {Path(file).name}", show_header=True)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    for k, v in data.items():
        table.add_row(str(k), str(v))
    console.print(table)


# ── helpers ───────────────────────────────────────────────────────────────────

def _print_summary(result) -> None:
    summary = result.summary()
    table = Table(title="Analysis Summary", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    for k, v in summary.items():
        table.add_row(str(k), str(v))
    console.print(table)
