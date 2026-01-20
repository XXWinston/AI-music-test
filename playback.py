"""
Playback control module using PyAudio.

运行环境要求:
- 本地 Anaconda/Miniconda: 安装 PyAudio 并确保系统音频设备可用。
- Colab: 不支持实时播放，仅用于处理演示。
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import torch


class PlaybackError(Exception):
    pass


class AudioPlayer:
    def __init__(self, chunk_size: int = 1024) -> None:
        self.chunk_size = chunk_size
        self.sample_rate: Optional[int] = None
        self._background: Optional[torch.Tensor] = None
        self._control: Optional[torch.Tensor] = None
        self._position = 0
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._state = "stopped"
        self._bg_volume = 1.0
        self._ctrl_volume = 1.0
        self.last_error: Optional[str] = None
        self._pyaudio = None
        self._stream = None

    def load_tracks(
        self, background: torch.Tensor, control: torch.Tensor, sample_rate: int
    ) -> None:
        if background.dim() != 2 or control.dim() != 2:
            raise PlaybackError("音轨格式错误，需为 (channels, samples)")
        if background.size(0) != 1 or control.size(0) != 1:
            raise PlaybackError("当前版本仅支持单声道音轨")
        with self._lock:
            self._background = background.contiguous().float()
            self._control = control.contiguous().float()
            self.sample_rate = int(sample_rate)
            self._position = 0
            self.last_error = None

    def update_control_track(self, control: torch.Tensor) -> None:
        if control.dim() != 2 or control.size(0) != 1:
            raise PlaybackError("控制轨格式错误")
        with self._lock:
            self._control = control.contiguous().float()

    def set_volumes(self, background: float, control: float) -> None:
        with self._lock:
            self._bg_volume = max(0.0, min(1.0, background))
            self._ctrl_volume = max(0.0, min(1.0, control))

    def play(self) -> None:
        if self._background is None or self._control is None:
            raise PlaybackError("请先加载音频")
        if self._thread and self._thread.is_alive():
            self._pause_event.clear()
            self._state = "playing"
            return
        self._stop_event.clear()
        self._pause_event.clear()
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()
        self._state = "playing"

    def pause(self) -> None:
        if self._state == "playing":
            self._pause_event.set()
            self._state = "paused"

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._close_stream()
        with self._lock:
            self._position = 0
        self._state = "stopped"

    def get_position_seconds(self) -> float:
        if not self.sample_rate:
            return 0.0
        with self._lock:
            return self._position / self.sample_rate

    def get_total_duration(self) -> float:
        if not self.sample_rate or self._background is None:
            return 0.0
        return float(self._background.size(1) / self.sample_rate)

    def is_playing(self) -> bool:
        return self._state == "playing"

    def is_paused(self) -> bool:
        return self._state == "paused"

    def _playback_loop(self) -> None:
        try:
            self._open_stream()
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.05)
                    continue

                with self._lock:
                    background = self._background
                    control = self._control
                    position = self._position
                    bg_volume = self._bg_volume
                    ctrl_volume = self._ctrl_volume

                if background is None or control is None:
                    break

                total_len = max(background.size(1), control.size(1))
                if position >= total_len:
                    break

                end = min(position + self.chunk_size, total_len)
                bg_chunk = self._slice_chunk(background, position, end)
                ctrl_chunk = self._slice_chunk(control, position, end)
                mixed = bg_chunk * bg_volume + ctrl_chunk * ctrl_volume
                mixed = mixed.clamp(-1.0, 1.0)

                data = mixed.t().contiguous().cpu().numpy().astype("float32")
                self._stream.write(data.tobytes())

                with self._lock:
                    self._position = end

            self._state = "stopped"
            with self._lock:
                if self._position >= (self._background.size(1) if self._background is not None else 0):
                    self._position = 0
        except Exception as exc:
            self.last_error = f"播放中断: {exc}"
            self._state = "error"
        finally:
            self._close_stream()

    def _slice_chunk(self, waveform: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if start >= waveform.size(1):
            return torch.zeros((1, end - start), device=waveform.device)
        if end <= waveform.size(1):
            return waveform[:, start:end]
        pad = end - waveform.size(1)
        tail = waveform[:, start:]
        padding = torch.zeros((1, pad), device=waveform.device)
        return torch.cat([tail, padding], dim=1)

    def _open_stream(self) -> None:
        if self.sample_rate is None:
            raise PlaybackError("采样率未设置")
        try:
            import pyaudio
        except Exception as exc:
            raise PlaybackError("PyAudio 未安装或不可用") from exc

        self._pyaudio = pyaudio.PyAudio()
        self._stream = self._pyaudio.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=self.chunk_size,
        )

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
        if self._pyaudio is not None:
            try:
                self._pyaudio.terminate()
            except Exception:
                pass
        self._stream = None
        self._pyaudio = None
