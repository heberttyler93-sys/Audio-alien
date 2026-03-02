"""Worker thread pool: consumes audio chunks and produces per-chunk analysis results."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from typing import Callable, Optional

import numpy as np

from audio_alien.config import Config
from audio_alien.core.features import compute_fft_frame
from audio_alien.streaming.streamer import RollingBuffer, _STREAM_END, is_stream_end


class ChunkResult:
    """Single-chunk analysis result (lightweight, for streaming display)."""

    __slots__ = ("chunk_index", "freqs", "magnitude_db", "rms")

    def __init__(self, chunk_index: int, freqs: np.ndarray, magnitude_db: np.ndarray, rms: float):
        self.chunk_index = chunk_index
        self.freqs = freqs
        self.magnitude_db = magnitude_db
        self.rms = rms

    def to_dict(self) -> dict:
        return {
            "chunk_index": self.chunk_index,
            "freqs": self.freqs.tolist(),
            "magnitude_db": self.magnitude_db.tolist(),
            "rms": self.rms,
        }


class WorkerPool:
    """Manages N worker threads that each consume from chunk_queue.

    Results are appended to a RollingBuffer and optionally forwarded
    to an optional result_queue for further processing.
    """

    def __init__(
        self,
        config: Config,
        rolling_buffer: RollingBuffer,
        result_queue: Optional[Queue] = None,
        on_result: Optional[Callable[[ChunkResult], None]] = None,
    ):
        self.config = config
        self.rolling_buffer = rolling_buffer
        self.result_queue = result_queue
        self.on_result = on_result
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()
        self.processed_count = 0
        self._count_lock = threading.Lock()

    def start(self, chunk_queue: Queue, n_workers: Optional[int] = None) -> None:
        """Spin up n_workers threads all reading from chunk_queue."""
        n = n_workers or self.config.streaming.worker_threads
        self._stop_event.clear()
        self._threads = []
        for i in range(n):
            t = threading.Thread(
                target=self._worker_loop,
                args=(chunk_queue,),
                daemon=True,
                name=f"ChunkWorker-{i}",
            )
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 10.0) -> None:
        for t in self._threads:
            t.join(timeout=timeout)

    def _worker_loop(self, chunk_queue: Queue) -> None:
        n_fft = self.config.analysis.n_fft
        while not self._stop_event.is_set():
            item = chunk_queue.get()

            if is_stream_end(item):
                # Forward sentinel to any other threads waiting on the queue
                chunk_queue.put(item)
                break

            chunk, sr, idx = item
            result = self._process_chunk(chunk, sr, idx, n_fft)

            self.rolling_buffer.append(result.to_dict())

            if self.result_queue is not None:
                self.result_queue.put(result)

            if self.on_result is not None:
                self.on_result(result)

            with self._count_lock:
                self.processed_count += 1

    @staticmethod
    def _process_chunk(chunk: np.ndarray, sr: int, idx: int, n_fft: int) -> ChunkResult:
        fft = compute_fft_frame(chunk, n_fft=n_fft, sr=sr)
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        return ChunkResult(
            chunk_index=idx,
            freqs=fft["freqs"],
            magnitude_db=fft["magnitude_db"],
            rms=rms,
        )
