"""Chunked audio streamer: reads a file and feeds chunks to a thread-safe queue."""

from __future__ import annotations

import threading
from collections import deque
from queue import Queue
from typing import Optional

from audio_alien.config import Config
from audio_alien.core.loader import stream_file


# Sentinel value to signal end-of-stream to workers
_STREAM_END = object()


class AudioStreamer:
    """Reads an audio file in chunks and pushes them onto a Queue.

    Runs in its own daemon thread so it does not block the caller.

    Usage:
        streamer = AudioStreamer(config)
        streamer.start("path/to/file.wav")
        chunk, sr, idx = streamer.chunk_queue.get()
        ...
        streamer.stop()
    """

    def __init__(self, config: Config):
        self.config = config
        self.chunk_queue: Queue = Queue(maxsize=config.streaming.worker_threads * 4)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.is_running = False
        self.total_chunks_sent = 0

    def start(self, path: str) -> None:
        """Begin streaming from path in a background thread."""
        self._stop_event.clear()
        self.total_chunks_sent = 0
        self.is_running = True
        self._thread = threading.Thread(
            target=self._stream_worker,
            args=(path,),
            daemon=True,
            name="AudioStreamer",
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the streamer to stop after the current chunk."""
        self._stop_event.set()
        self.is_running = False
        # Drain the queue so the producer thread can unblock
        while not self.chunk_queue.empty():
            try:
                self.chunk_queue.get_nowait()
            except Exception:
                break

    def _stream_worker(self, path: str) -> None:
        sr = self.config.audio.sample_rate
        chunk_size = self.config.audio.chunk_size
        try:
            for chunk, actual_sr, idx in stream_file(path, chunk_size=chunk_size, sr=sr):
                if self._stop_event.is_set():
                    break
                self.chunk_queue.put((chunk, actual_sr, idx))
                self.total_chunks_sent += 1
        finally:
            # Always send the sentinel so workers can exit
            self.chunk_queue.put(_STREAM_END)
            self.is_running = False


def is_stream_end(item) -> bool:
    """Return True if item is the end-of-stream sentinel."""
    return item is _STREAM_END


class RollingBuffer:
    """Thread-safe rolling buffer of processed FFT frames for visualization.

    Each entry is a dict from worker.py: {freqs, magnitude_db, chunk_index, ...}
    """

    def __init__(self, maxlen: int = 200):
        self._buf: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, frame: dict) -> None:
        with self._lock:
            self._buf.append(frame)

    def snapshot(self) -> list:
        """Return a copy of current frames (oldest → newest)."""
        with self._lock:
            return list(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)
