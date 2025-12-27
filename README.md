# 🎵 Music Visual Converter

Convert music to animated visuals and **perfectly reconstruct the original audio** from the video!

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ Features

- 🔄 **Reversible**: Audio data is embedded IN the video - no separate files needed
- 🎨 **Beautiful visuals**: Animated frequency bars with glow effects
- 🎬 **One file**: The video IS the data - share it, get audio back
- ⚡ **Lossless**: FFV1 codec preserves exact audio quality

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python main_app.py
```

## 📖 Usage

1. **Audio → Video**: Load audio file → Export as `.avi`
2. **Video → Audio**: Load the `.avi` → Extract original audio

## 🔬 How It Works

1. Audio analyzed with STFT (magnitude + phase)
2. Compressed and stored as pixels in video frames
3. FFV1 lossless codec preserves exact data
4. Inverse STFT reconstructs original audio

## 📦 Requirements

- numpy, scipy, librosa
- opencv-python
- customtkinter
- soundfile

## 📜 License

MIT
