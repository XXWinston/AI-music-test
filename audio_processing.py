"""
Audio processing module based on torchaudio.

运行环境要求:
- 本地 Anaconda/Miniconda: torchaudio + PyAudio + tkinter 可用。
- Colab: 可运行音频处理，但 UI(tkinter) 不支持。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torchaudio
import torchaudio.functional as F


class AudioProcessingError(Exception):
    pass


@dataclass
class BeatDetectionResult:
    beats: List[float]
    onset_envelope: torch.Tensor
    frame_times: torch.Tensor


class AudioProcessor:
    def __init__(
        self,
        target_sr: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 512,
        min_beat_interval: float = 0.25,
    ) -> None:
        self.target_sr = target_sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.min_beat_interval = min_beat_interval
        self._mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=80,
            power=2.0,
        )

    def load_audio(self, path: str) -> Tuple[torch.Tensor, int]:
        try:
            audio_path = Path(path).expanduser()
            if not audio_path.exists():
                raise AudioProcessingError(f"音频路径不存在: {audio_path}")
            waveform, sample_rate = torchaudio.load(str(audio_path))
            return waveform, sample_rate
        except Exception as exc:
            if isinstance(exc, AudioProcessingError):
                raise
            raise AudioProcessingError(f"加载音频失败: {exc}") from exc

    def preprocess(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        try:
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.size(0) > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = waveform.float()
            max_val = waveform.abs().max().item()
            if max_val > 0:
                waveform = waveform / max_val
            if sample_rate != self.target_sr:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=self.target_sr
                )
                waveform = resampler(waveform)
            return waveform
        except Exception as exc:
            raise AudioProcessingError(f"预处理失败: {exc}") from exc

    def detect_beats(self, waveform: torch.Tensor) -> BeatDetectionResult:
        try:
            if waveform.dim() != 2 or waveform.size(0) != 1:
                raise AudioProcessingError("节拍检测要求单声道波形 (1, N)")
            if waveform.size(1) < self.hop_length * 2:
                raise AudioProcessingError("音频过短，无法进行节拍检测")

            mel = self._mel(waveform)
            log_mel = torch.log1p(mel)
            diff = torch.relu(log_mel[:, :, 1:] - log_mel[:, :, :-1])
            onset_env = diff.sum(dim=1).squeeze(0)

            onset_env = self._smooth(onset_env, window_size=5)
            onset_env = self._normalize(onset_env)

            frame_time = self.hop_length / self.target_sr
            frame_times = torch.arange(onset_env.numel()) * frame_time

            peaks = self._peak_pick(onset_env, frame_time)
            if not peaks:
                tempo = self._estimate_tempo(onset_env, frame_time)
                peaks = self._fallback_beats(onset_env, frame_time, tempo)

            beat_times = [idx * frame_time for idx in peaks]
            return BeatDetectionResult(
                beats=beat_times,
                onset_envelope=onset_env,
                frame_times=frame_times,
            )
        except Exception as exc:
            if isinstance(exc, AudioProcessingError):
                raise
            raise AudioProcessingError(f"节拍检测失败: {exc}") from exc

    def separate_tracks(self, waveform: torch.Tensor) -> Dict[str, torch.Tensor]:
        try:
            if waveform.dim() != 2:
                raise AudioProcessingError("音轨分离要求波形维度为 (channels, samples)")
            drums = F.highpass_biquad(waveform, self.target_sr, cutoff_freq=150.0)
            drums = F.lowpass_biquad(drums, self.target_sr, cutoff_freq=5000.0)

            bass = F.lowpass_biquad(waveform, self.target_sr, cutoff_freq=200.0)

            vocals = F.highpass_biquad(waveform, self.target_sr, cutoff_freq=300.0)
            vocals = F.lowpass_biquad(vocals, self.target_sr, cutoff_freq=3000.0)

            other = F.highpass_biquad(waveform, self.target_sr, cutoff_freq=3000.0)

            return {
                "drums": drums,
                "bass": bass,
                "vocals": vocals,
                "other": other,
            }
        except Exception as exc:
            if isinstance(exc, AudioProcessingError):
                raise
            raise AudioProcessingError(f"音轨分离失败: {exc}") from exc

    @staticmethod
    def select_control_track(tracks: Dict[str, torch.Tensor], label: str) -> torch.Tensor:
        mapping = {
            "鼓": "drums",
            "贝斯": "bass",
            "人声": "vocals",
            "其他": "other",
        }
        key = mapping.get(label, "drums")
        if key not in tracks:
            raise AudioProcessingError(f"未找到音轨: {label}")
        return tracks[key]

    def _peak_pick(self, onset_env: torch.Tensor, frame_time: float) -> List[int]:
        if onset_env.numel() < 3:
            return []
        threshold = onset_env.mean() + 0.5 * onset_env.std()
        min_frames = max(1, int(self.min_beat_interval / frame_time))
        peaks: List[int] = []
        last_idx = -min_frames
        for idx in range(1, onset_env.numel() - 1):
            if idx - last_idx < min_frames:
                continue
            if (
                onset_env[idx] > onset_env[idx - 1]
                and onset_env[idx] >= onset_env[idx + 1]
                and onset_env[idx] > threshold
            ):
                peaks.append(idx)
                last_idx = idx
        return peaks

    @staticmethod
    def _smooth(values: torch.Tensor, window_size: int = 5) -> torch.Tensor:
        if window_size <= 1:
            return values
        kernel = torch.ones(1, 1, window_size, device=values.device) / window_size
        padded = torch.nn.functional.pad(values.view(1, 1, -1), (window_size // 2,) * 2)
        smoothed = torch.nn.functional.conv1d(padded, kernel).squeeze()
        return smoothed

    @staticmethod
    def _normalize(values: torch.Tensor) -> torch.Tensor:
        min_val = values.min()
        max_val = values.max()
        if max_val - min_val < 1e-6:
            return torch.zeros_like(values)
        return (values - min_val) / (max_val - min_val)

    @staticmethod
    def _estimate_tempo(
        onset_env: torch.Tensor,
        frame_time: float,
        bpm_min: int = 60,
        bpm_max: int = 180,
    ) -> float:
        if onset_env.numel() < 8:
            return 120.0
        x = onset_env - onset_env.mean()
        n = int(2 ** math.ceil(math.log2(x.numel() * 2)))
        fft = torch.fft.rfft(x, n=n)
        acf = torch.fft.irfft(fft * torch.conj(fft))
        acf = acf[: x.numel()]
        lag_min = max(1, int((60 / bpm_max) / frame_time))
        lag_max = int((60 / bpm_min) / frame_time)
        if lag_max <= lag_min + 1 or lag_max > acf.numel():
            return 120.0
        segment = acf[lag_min:lag_max]
        if segment.numel() == 0:
            return 120.0
        best_lag = torch.argmax(segment).item() + lag_min
        tempo = 60 / (best_lag * frame_time)
        return float(max(min(tempo, bpm_max), bpm_min))

    @staticmethod
    def _fallback_beats(
        onset_env: torch.Tensor, frame_time: float, tempo: float
    ) -> List[int]:
        period = 60.0 / tempo
        total_duration = onset_env.numel() * frame_time
        peaks: List[int] = []
        t = 0.0
        while t < total_duration:
            peaks.append(int(round(t / frame_time)))
            t += period
        return [idx for idx in peaks if idx < onset_env.numel()]
