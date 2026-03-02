# Audio-alien

**Interactive audio frequency analyzer with streaming visualization.**

Works locally, in GitHub Codespaces, Gitpod, or any online IDE.
Extracts STFT, Mel spectrogram, MFCC, Chromagram, spectral features, onsets, and beats from audio files with a parallel processing pipeline and a Dash web UI + Textual terminal UI.

---

## Features

| Feature | Details |
|---------|---------|
| **Analysis modes** | STFT spectrogram, Mel spectrogram, MFCC, Chromagram, 3D surface |
| **Overlay filters** | Harmonic/percussive separation, noise floor gate, onset markers, beat grid, spectral centroid, spectral rolloff |
| **Streaming view** | Chunked parallel processing — live FFT bars update as the file is read |
| **Full capture** | All frequency data extracted in parallel and exported in one command |
| **Export formats** | JSON (analysis-ready), CSV (tabular), NPZ (NumPy compressed for ML pipelines) |
| **Dual UI** | Dash web app (browser-based) + Textual TUI (terminal) |
| **Cloud-aware** | Auto-detects Codespaces/Gitpod, switches to upload mode automatically |
| **Parallel processing** | `ThreadPoolExecutor` + asyncio, N worker threads configurable |

---

## Quick Start

### 1. Install

```bash
pip install -e .
# or install just the requirements:
pip install -r requirements.txt
```

### 2. Launch the web UI

```bash
audio-alien serve
# Opens at http://localhost:8050
```

In **GitHub Codespaces or Gitpod**, the tool auto-detects the environment and binds to `0.0.0.0`. Just port-forward port `8050` and open it in your browser.

### 3. Analyze a file in the terminal

```bash
audio-alien analyze path/to/audio.wav
```

Keyboard shortcuts in the TUI: `Space` pause/resume | `m` cycle mode | `f` cycle filter | `e` export | `q` quit

### 4. Full capture export

```bash
# Export everything in all formats
audio-alien capture song.wav --format all --output ./results

# Just export STFT + Mel as NPZ (efficient for ML)
audio-alien capture song.wav --modes stft,mel --format npz
```

### 5. Quick file info

```bash
audio-alien info song.wav
audio-alien info song.wav --json   # raw JSON output
```

---

## Installation for Specific Environments

### GitHub Codespaces / Gitpod

```bash
pip install -e .
audio-alien serve  # auto-detects cloud, uses 0.0.0.0
```

Forward port `8050` via the Ports tab, then open in browser.
Files are uploaded via drag-and-drop directly in the browser UI.

### Local development

```bash
pip install -e .
audio-alien serve --local
# Browse local files by typing the path in the UI
```

### Optional: Real-time microphone

```bash
pip install pyaudio
# Then use --mic flag (future feature, currently disabled)
```

---

## CLI Reference

```
audio-alien serve [--port PORT] [--host HOST] [--cloud | --local] [--debug]
audio-alien analyze FILE [--mode stft|mel|mfcc|chroma] [--filter FILTER]
audio-alien capture FILE [--output DIR] [--format json|csv|npz|all]
                         [--modes stft,mel,...] [--filters onsets,beats,...]
audio-alien snapshot FILE [--output DIR] [--format json|csv|npz]
audio-alien info FILE [--json]
```

---

## Project Structure

```
audio_alien/
├── config.py               # Environment detection + YAML config
├── cli.py                  # Click CLI entry points
├── core/
│   ├── loader.py           # Audio loading: file, stream, bytes
│   ├── features.py         # STFT, Mel, MFCC, Chroma, spectral, FFT frame
│   ├── filters.py          # Harmonic/percussive, noise floor, onsets, beats, bandpass
│   └── pipeline.py         # Parallel analysis via ThreadPoolExecutor
├── streaming/
│   ├── streamer.py         # Chunked audio → queue; RollingBuffer
│   └── worker.py           # Worker threads: chunk → FFT result
├── visualization/
│   ├── dash_app.py         # Dash app factory + server runner
│   ├── layouts.py          # Full Dash layout (cloud/local aware)
│   ├── callbacks.py        # All Dash callbacks + streaming state
│   └── tui.py              # Textual TUI (terminal fallback)
└── export/
    └── exporter.py         # JSON, CSV, NPZ export functions
```

---

## Export Format Reference

### JSON
```json
{
  "metadata": {"filename": "...", "duration_seconds": 10.5, "sample_rate": 22050},
  "stft": {"times": [...], "freqs": [...], "magnitude_db": [[...]]},
  "mel": {"times": [...], "mel_freqs": [...], "power_db": [[...]]},
  "mfcc": {"times": [...], "coefficients": [[...]]},
  "chroma": {"times": [...], "notes": ["C","C#",...], "values": [[...]]},
  "spectral": {"centroid": [...], "rolloff": [...], "bandwidth": [...], "flatness": [...], "rms": [...]},
  "onsets": {"onset_frames": [...], "onset_times": [...]},
  "beats": {"tempo": 120.0, "beat_frames": [...], "beat_times": [...]}
}
```

### CSV
One row per time frame. Columns: `time, rms, centroid_hz, rolloff_hz, bandwidth_hz, flatness, mfcc_0..N, chroma_C..B`

### NPZ (NumPy)
```python
arrays = np.load("output.npz")
arrays["stft_magnitude_db"]   # shape (freq_bins, time_frames)
arrays["mel_power_db"]        # shape (n_mels, time_frames)
arrays["mfcc_coefficients"]   # shape (n_mfcc, time_frames)
arrays["chroma_values"]       # shape (12, time_frames)
arrays["spectral_centroid"]   # shape (time_frames,)
arrays["tempo"]               # shape (1,)
```

---

## Configuration

Edit `config.yaml` to change defaults:

```yaml
audio:
  sample_rate: 22050     # null = preserve original
  chunk_size: 4096

analysis:
  n_fft: 2048
  hop_length: 512
  n_mels: 128
  n_mfcc: 20

streaming:
  rolling_window: 200
  worker_threads: 4      # parallel worker threads

server:
  port: 8050
```

Override via env var: `AUDIO_ALIEN_CLOUD=true audio-alien serve`

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Supported Audio Formats

Via `soundfile`: WAV, FLAC, OGG, AIFF, AU, RAW
Via `librosa` (uses ffmpeg/audioread): MP3, M4A, AAC (requires ffmpeg installed)

---

## Architecture: Concurrency Model

```
Audio File (path or uploaded bytes)
       │
 [Loader Thread] ──→ ChunkQueue ──→ [N × Worker Threads]
                                         │  FFT per chunk
                                         ↓
                                   RollingBuffer (deque)
                                         │
                         [Dash dcc.Interval @ 150ms polls]
                                         │
                              [Plotly figures update]
```

Full-file analysis runs all feature extractors (STFT, Mel, MFCC, Chroma, spectral, onsets, beats)
concurrently via `ThreadPoolExecutor`. NumPy/librosa operations release the GIL, enabling true
parallel computation.
