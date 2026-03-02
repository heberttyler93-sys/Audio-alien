"""Dash application factory for Audio-alien."""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc

from audio_alien.config import Config
from audio_alien.visualization.layouts import build_layout
from audio_alien.visualization.callbacks import register_callbacks


def create_app(config: Config) -> dash.Dash:
    """Create and configure the Dash application.

    Args:
        config: loaded Config instance (includes is_cloud flag)

    Returns:
        Configured Dash app (not yet running).
    """
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        title="Audio-alien",
        update_title=None,
        suppress_callback_exceptions=True,
    )

    app.layout = build_layout(is_cloud=config.is_cloud)
    register_callbacks(app, config)

    return app


def run_server(config: Config) -> None:
    """Create the app and start the development server."""
    app = create_app(config)
    app.run(
        host=config.server.host,
        port=config.server.port,
        debug=config.server.debug,
    )
