"""Environment detection and configuration management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


def is_cloud_environment() -> bool:
    """Return True when running inside a cloud-based IDE or codespace."""
    return any([
        os.environ.get("CODESPACES"),
        os.environ.get("GITPOD_WORKSPACE_ID"),
        os.environ.get("CLOUD_SHELL"),
        os.environ.get("AUDIO_ALIEN_CLOUD", "").lower() in ("1", "true", "yes"),
    ])


@dataclass
class AudioConfig:
    sample_rate: int = 22050
    chunk_size: int = 4096


@dataclass
class AnalysisConfig:
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    n_mfcc: int = 20
    fmin: float = 20.0
    fmax: Optional[float] = None


@dataclass
class StreamingConfig:
    rolling_window: int = 200
    update_interval_ms: int = 100
    worker_threads: int = 4


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8050
    debug: bool = False
    upload_max_mb: int = 200


@dataclass
class ExportConfig:
    default_format: str = "json"
    output_dir: str = "./exports"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    is_cloud: bool = field(default_factory=is_cloud_environment)

    def apply_cloud_defaults(self) -> None:
        """Adjust settings for cloud environments."""
        if self.is_cloud:
            self.server.host = "0.0.0.0"


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load configuration from YAML file, falling back to defaults."""
    config = Config()

    yaml_path = Path(path)
    if yaml_path.exists():
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}

        if "audio" in data:
            a = data["audio"]
            if a.get("sample_rate") is not None:
                config.audio.sample_rate = int(a["sample_rate"])
            if a.get("chunk_size") is not None:
                config.audio.chunk_size = int(a["chunk_size"])

        if "analysis" in data:
            an = data["analysis"]
            for k in ("n_fft", "hop_length", "n_mels", "n_mfcc"):
                if an.get(k) is not None:
                    setattr(config.analysis, k, int(an[k]))
            if an.get("fmin") is not None:
                config.analysis.fmin = float(an["fmin"])
            if an.get("fmax") is not None:
                config.analysis.fmax = float(an["fmax"])

        if "streaming" in data:
            s = data["streaming"]
            for k in ("rolling_window", "update_interval_ms", "worker_threads"):
                if s.get(k) is not None:
                    setattr(config.streaming, k, int(s[k]))

        if "server" in data:
            sv = data["server"]
            if sv.get("host"):
                config.server.host = str(sv["host"])
            if sv.get("port"):
                config.server.port = int(sv["port"])
            if sv.get("debug") is not None:
                config.server.debug = bool(sv["debug"])
            if sv.get("upload_max_mb"):
                config.server.upload_max_mb = int(sv["upload_max_mb"])

        if "export" in data:
            e = data["export"]
            if e.get("default_format"):
                config.export.default_format = str(e["default_format"])
            if e.get("output_dir"):
                config.export.output_dir = str(e["output_dir"])

    config.apply_cloud_defaults()
    return config
