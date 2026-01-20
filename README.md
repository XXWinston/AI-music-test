# 按节拍触发乐器音轨演奏（torchaudio 版）

本项目基于 **torchaudio** 完成音频加载/预处理/节拍检测，并使用 **tkinter** 构建本地可视化 UI，支持：

- 按节拍触发（空格键）
- 乐器音轨选择（鼓/贝斯/人声/其他）
- 背景音轨 & 控制轨独立音量调节
- 播放/暂停/停止（停止后重置状态）

> Colab 不支持 tkinter，请参考 `main.py` 中的 `run_colab_demo`。

## 运行环境

- Python 3.9+
- torch, torchaudio
- PyAudio（本地播放）
- tkinter（本地 UI）

## 启动

```bash
python main.py
```

## 模块说明

- `audio_processing.py`: 音频加载、预处理、节拍检测、简易音轨分离
- `playback.py`: 多线程播放控制（PyAudio）
- `ui_app.py`: tkinter UI + 按键触发逻辑
- `main.py`: 入口（本地 UI / Colab demo）
