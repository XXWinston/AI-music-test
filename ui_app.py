"""
Tkinter UI module.

运行环境要求:
- 本地 Anaconda/Miniconda: tkinter 可用。
- Colab: 不支持 tkinter，需注释本模块调用。
"""

from __future__ import annotations

import queue
import threading
import time
from bisect import bisect_left, bisect_right
from typing import Dict, List, Optional

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except Exception:  # pragma: no cover - Colab or headless env
    tk = None
    ttk = None
    messagebox = None

import torch

from audio_processing import AudioProcessor, AudioProcessingError
from playback import AudioPlayer, PlaybackError


class BeatManager:
    def __init__(self, beats: Optional[List[float]] = None) -> None:
        self.beats: List[float] = beats or []
        self.triggered = set()

    def reset(self, beats: List[float]) -> None:
        self.beats = beats
        self.triggered.clear()

    def current_index(self, current_time: float) -> int:
        if not self.beats:
            return 0
        idx = bisect_right(self.beats, current_time)
        return idx

    def current_time(self, current_time: float) -> float:
        if not self.beats:
            return 0.0
        idx = bisect_right(self.beats, current_time) - 1
        if idx < 0:
            return 0.0
        return self.beats[idx]

    def trigger(self, current_time: float, window: float = 0.15) -> Dict[str, str]:
        if not self.beats:
            return {"status": "fail", "message": "未检测到节拍"}
        idx = bisect_left(self.beats, current_time)
        candidates = []
        if idx < len(self.beats):
            candidates.append((idx, abs(self.beats[idx] - current_time)))
        if idx > 0:
            candidates.append((idx - 1, abs(self.beats[idx - 1] - current_time)))
        if not candidates:
            return {"status": "fail", "message": "未检测到节拍"}
        beat_idx, diff = min(candidates, key=lambda item: item[1])
        if diff > window:
            return {"status": "fail", "message": "未命中节拍"}
        if beat_idx in self.triggered:
            return {"status": "repeat", "message": f"第{beat_idx + 1}拍已触发"}
        self.triggered.add(beat_idx)
        return {"status": "success", "message": f"第{beat_idx + 1}拍触发成功"}


class StatusWorker(threading.Thread):
    def __init__(
        self,
        player: AudioPlayer,
        beat_manager: BeatManager,
        output_queue: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True)
        self.player = player
        self.beat_manager = beat_manager
        self.output_queue = output_queue
        self.stop_event = stop_event

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                position = self.player.get_position_seconds()
                current_idx = self.beat_manager.current_index(position)
                current_time = self.beat_manager.current_time(position)
                total = len(self.beat_manager.beats)
                triggered = len(self.beat_manager.triggered)
                self.output_queue.put(
                    {
                        "type": "status",
                        "position": position,
                        "current_idx": current_idx,
                        "current_time": current_time,
                        "total": total,
                        "triggered": triggered,
                    }
                )
                time.sleep(0.1)
            except Exception as exc:
                self.output_queue.put({"type": "error", "message": f"UI更新失败: {exc}"})
                break


class BeatTriggerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("按节拍触发乐器音轨演奏")
        self.root.geometry("880x560")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.processor = AudioProcessor()
        self.player = AudioPlayer()
        self.beat_manager = BeatManager()

        self.ui_queue: queue.Queue = queue.Queue()
        self.status_stop_event = threading.Event()
        self.status_thread: Optional[StatusWorker] = None

        self.loader_thread: Optional[threading.Thread] = None
        self.loader_stop_event = threading.Event()
        self.load_start_time: Optional[float] = None
        self.load_timeout_sec = 30.0

        self.waveform: Optional[torch.Tensor] = None
        self.tracks: Dict[str, torch.Tensor] = {}
        self.control_track: Optional[torch.Tensor] = None

        self._build_ui()
        self._bind_events()
        self._schedule_queue_check()

    def _build_ui(self) -> None:
        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill=tk.X, padx=10, pady=10)

        self.path_var = tk.StringVar()
        self.path_entry = ttk.Entry(top_frame, textvariable=self.path_var, width=70)
        self.path_entry.pack(side=tk.LEFT, padx=(0, 8))

        self.load_button = ttk.Button(top_frame, text="加载音频", command=self.on_load_audio)
        self.load_button.pack(side=tk.LEFT)

        mid_frame = ttk.Frame(self.root)
        mid_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(mid_frame, text="乐器选择:").pack(side=tk.LEFT)
        self.instrument_var = tk.StringVar(value="鼓")
        self.instrument_combo = ttk.Combobox(
            mid_frame,
            textvariable=self.instrument_var,
            values=["鼓", "贝斯", "人声", "其他"],
            state="readonly",
            width=10,
        )
        self.instrument_combo.pack(side=tk.LEFT, padx=(4, 14))

        self.play_button = ttk.Button(mid_frame, text="播放", command=self.on_play)
        self.play_button.pack(side=tk.LEFT, padx=4)
        self.pause_button = ttk.Button(mid_frame, text="暂停", command=self.on_pause)
        self.pause_button.pack(side=tk.LEFT, padx=4)
        self.stop_button = ttk.Button(mid_frame, text="停止", command=self.on_stop)
        self.stop_button.pack(side=tk.LEFT, padx=4)

        volume_frame = ttk.Frame(mid_frame)
        volume_frame.pack(side=tk.RIGHT, padx=8)

        self.bg_volume_var = tk.IntVar(value=70)
        self.ctrl_volume_var = tk.IntVar(value=100)

        ttk.Label(volume_frame, text="背景音量").grid(row=0, column=0, padx=4)
        self.bg_volume_scale = ttk.Scale(
            volume_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            command=self.on_volume_change,
        )
        self.bg_volume_scale.set(self.bg_volume_var.get())
        self.bg_volume_scale.grid(row=0, column=1, padx=4)

        ttk.Label(volume_frame, text="控制轨音量").grid(row=1, column=0, padx=4)
        self.ctrl_volume_scale = ttk.Scale(
            volume_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            command=self.on_volume_change,
        )
        self.ctrl_volume_scale.set(self.ctrl_volume_var.get())
        self.ctrl_volume_scale.grid(row=1, column=1, padx=4)

        bottom_frame = ttk.Frame(self.root)
        bottom_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        info_frame = ttk.LabelFrame(bottom_frame, text="节拍信息")
        info_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.current_beat_label = ttk.Label(info_frame, text="当前节拍: 0")
        self.current_beat_label.pack(anchor=tk.W, padx=8, pady=4)

        self.triggered_label = ttk.Label(info_frame, text="已触发节拍: 0")
        self.triggered_label.pack(anchor=tk.W, padx=8, pady=4)

        self.current_time_label = ttk.Label(info_frame, text="当前节拍时间戳: 0.00s")
        self.current_time_label.pack(anchor=tk.W, padx=8, pady=4)

        self.position_label = ttk.Label(info_frame, text="当前播放位置: 0.00s")
        self.position_label.pack(anchor=tk.W, padx=8, pady=4)

        self.beat_listbox = tk.Listbox(info_frame, height=12)
        self.beat_listbox.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        status_frame = ttk.LabelFrame(bottom_frame, text="触发状态")
        status_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.status_label = ttk.Label(status_frame, text="等待加载音频", foreground="gray")
        self.status_label.pack(anchor=tk.CENTER, pady=20)

        self.error_label = ttk.Label(status_frame, text="", foreground="red")
        self.error_label.pack(anchor=tk.CENTER, pady=6)

    def _bind_events(self) -> None:
        self.root.bind("<space>", self.on_space_press)
        self.instrument_combo.bind("<<ComboboxSelected>>", self.on_instrument_change)

    def _schedule_queue_check(self) -> None:
        self.root.after(100, self.process_queue)

    def on_load_audio(self) -> None:
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("提示", "请输入音频路径")
            return
        if self.loader_thread and self.loader_thread.is_alive():
            messagebox.showwarning("提示", "正在加载，请稍候")
            return
        self._set_status("正在加载音频...", "blue")
        self.error_label.config(text="")
        self.loader_stop_event.clear()
        self.loader_thread = threading.Thread(
            target=self._load_audio_worker, args=(path,), daemon=True
        )
        self.loader_thread.start()
        self.load_start_time = time.time()
        self.root.after(200, self._check_load_timeout)

    def _check_load_timeout(self) -> None:
        if self.loader_thread and self.loader_thread.is_alive():
            if self.load_start_time and (time.time() - self.load_start_time) > self.load_timeout_sec:
                self.loader_stop_event.set()
                self.ui_queue.put(
                    {"type": "error", "message": "加载音频超时，请检查文件大小或路径"}
                )
                return
            self.root.after(200, self._check_load_timeout)

    def _load_audio_worker(self, path: str) -> None:
        try:
            waveform, sr = self.processor.load_audio(path)
            if self.loader_stop_event.is_set():
                return
            waveform = self.processor.preprocess(waveform, sr)
            if self.loader_stop_event.is_set():
                return
            beat_result = self.processor.detect_beats(waveform)
            if self.loader_stop_event.is_set():
                return
            tracks = self.processor.separate_tracks(waveform)
            if self.loader_stop_event.is_set():
                return
            self.ui_queue.put(
                {
                    "type": "load_done",
                    "waveform": waveform,
                    "beats": beat_result.beats,
                    "tracks": tracks,
                }
            )
        except Exception as exc:
            self.ui_queue.put({"type": "error", "message": str(exc)})

    def on_instrument_change(self, _event: Optional[tk.Event] = None) -> None:
        if not self.tracks:
            return
        try:
            self.control_track = self.processor.select_control_track(
                self.tracks, self.instrument_var.get()
            )
            if self.player.is_playing() or self.player.is_paused():
                self.player.update_control_track(self.control_track)
            self._set_status("控制轨已切换", "blue")
        except Exception as exc:
            self._set_error(f"切换失败: {exc}")

    def on_play(self) -> None:
        if self.waveform is None or self.control_track is None:
            messagebox.showwarning("提示", "请先加载音频")
            return
        try:
            self.player.play()
            self._ensure_status_thread()
            self._set_status("播放中... 按空格触发节拍", "green")
        except Exception as exc:
            self._set_error(str(exc))

    def on_pause(self) -> None:
        try:
            self.player.pause()
            self._set_status("已暂停", "blue")
        except Exception as exc:
            self._set_error(str(exc))

    def on_stop(self) -> None:
        try:
            self.player.stop()
            self._reset_beat_state()
            self._set_status("已停止", "blue")
        except Exception as exc:
            self._set_error(str(exc))

    def on_volume_change(self, _value: str) -> None:
        try:
            bg_volume = self.bg_volume_scale.get() / 100.0
            ctrl_volume = self.ctrl_volume_scale.get() / 100.0
            self.player.set_volumes(bg_volume, ctrl_volume)
        except Exception as exc:
            self._set_error(f"音量设置失败: {exc}")

    def on_space_press(self, _event: Optional[tk.Event] = None) -> None:
        try:
            current_time = self.player.get_position_seconds()
            result = self.beat_manager.trigger(current_time)
            if result["status"] == "success":
                self._set_status(result["message"], "green")
            elif result["status"] == "repeat":
                self._set_status(result["message"], "orange")
            else:
                self._set_status(result["message"], "red")
            self.triggered_label.config(
                text=f"已触发节拍: {len(self.beat_manager.triggered)}"
            )
        except Exception as exc:
            self._set_error(f"触发失败: {exc}")

    def process_queue(self) -> None:
        try:
            while True:
                item = self.ui_queue.get_nowait()
                if item["type"] == "load_done":
                    self._apply_loaded_audio(item)
                elif item["type"] == "status":
                    self._update_status(item)
                elif item["type"] == "error":
                    self._set_error(item["message"])
        except queue.Empty:
            pass

        if self.player.last_error:
            self._set_error(self.player.last_error)
            self.player.last_error = None
        self._schedule_queue_check()

    def _apply_loaded_audio(self, item: Dict[str, object]) -> None:
        self.waveform = item["waveform"]  # type: ignore[assignment]
        self.tracks = item["tracks"]  # type: ignore[assignment]
        beats = item["beats"]  # type: ignore[assignment]
        self.beat_manager.reset(beats)
        self.control_track = self.processor.select_control_track(
            self.tracks, self.instrument_var.get()
        )

        self.player.load_tracks(self.waveform, self.control_track, self.processor.target_sr)
        self.player.set_volumes(
            self.bg_volume_scale.get() / 100.0, self.ctrl_volume_scale.get() / 100.0
        )
        self._refresh_beat_list(beats)
        self._set_status("音频加载完成", "green")
        self._reset_beat_state(reset_triggered=False)

    def _refresh_beat_list(self, beats: List[float]) -> None:
        self.beat_listbox.delete(0, tk.END)
        for idx, beat_time in enumerate(beats, start=1):
            self.beat_listbox.insert(tk.END, f"{idx:03d}: {beat_time:.2f}s")

    def _update_status(self, data: Dict[str, object]) -> None:
        current_idx = int(data.get("current_idx", 0))
        triggered = int(data.get("triggered", 0))
        current_time = float(data.get("current_time", 0.0))
        position = float(data.get("position", 0.0))
        total = int(data.get("total", 0))
        self.current_beat_label.config(text=f"当前节拍: {current_idx}/{total}")
        self.triggered_label.config(text=f"已触发节拍: {triggered}")
        self.current_time_label.config(text=f"当前节拍时间戳: {current_time:.2f}s")
        self.position_label.config(text=f"当前播放位置: {position:.2f}s")

    def _ensure_status_thread(self) -> None:
        if self.status_thread and self.status_thread.is_alive():
            return
        self.status_stop_event.clear()
        self.status_thread = StatusWorker(
            self.player, self.beat_manager, self.ui_queue, self.status_stop_event
        )
        self.status_thread.start()

    def _reset_beat_state(self, reset_triggered: bool = True) -> None:
        if reset_triggered:
            self.beat_manager.triggered.clear()
        self.current_beat_label.config(text="当前节拍: 0")
        self.triggered_label.config(text=f"已触发节拍: {len(self.beat_manager.triggered)}")
        self.current_time_label.config(text="当前节拍时间戳: 0.00s")
        self.position_label.config(text="当前播放位置: 0.00s")

    def _set_status(self, message: str, color: str) -> None:
        self.status_label.config(text=message, foreground=color)

    def _set_error(self, message: str) -> None:
        self.error_label.config(text=message)
        self.status_label.config(text="发生错误", foreground="red")

    def on_close(self) -> None:
        try:
            self.status_stop_event.set()
            self.player.stop()
        finally:
            self.root.destroy()


def run_ui() -> None:
    if tk is None:
        raise AudioProcessingError("tkinter 不可用，请在本地环境运行 UI")
    root = tk.Tk()
    BeatTriggerApp(root)
    root.mainloop()
