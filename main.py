"""
按节拍触发乐器音轨演奏 - 主入口

运行环境要求:
- 本地 Anaconda/Miniconda: 可运行 UI(tkinter) + PyAudio。
- Colab: 不支持 tkinter，请注释 UI 入口代码，仅运行处理演示函数。

本地运行说明:
1) python main.py
2) 在 UI 中加载音频并播放，按空格触发节拍。

Colab 运行说明:
1) 上传音频后调用 run_colab_demo("路径")
2) 注释掉 UI 入口代码（见 main.py 最下方标注）
"""

from __future__ import annotations

import os

from audio_processing import AudioProcessor


def run_colab_demo(audio_path: str) -> None:
    """Colab 示例：仅检测节拍并打印前20个节拍时间戳。"""
    processor = AudioProcessor()
    waveform, sr = processor.load_audio(audio_path)
    waveform = processor.preprocess(waveform, sr)
    result = processor.detect_beats(waveform)
    print(f"检测到节拍数: {len(result.beats)}")
    print("前20个节拍时间戳(s):")
    for idx, beat_time in enumerate(result.beats[:20], start=1):
        print(f"{idx:02d}: {beat_time:.2f}s")


if __name__ == "__main__":
    if os.environ.get("COLAB_RELEASE_TAG"):
        print("检测到 Colab 环境，请调用 run_colab_demo() 进行演示。")
    else:
        # Colab 运行时请注释掉下面两行（tkinter 不可用）
        from ui_app import run_ui

        run_ui()
