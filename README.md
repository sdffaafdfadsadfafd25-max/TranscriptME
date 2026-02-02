# TranscriptME

TranscriptME is a lightweight, cross-platform speech recognition tool that lets you start/stop recording with a global hotkey and instantly type the transcription into the currently focused textbox.

## Features
- **Global hotkey (\\)** to start/stop recording
- **Audible beep** when recording starts
- **Local, lightweight model** using [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- **GPU acceleration** with NVIDIA CUDA or AMD ROCm when available; CPU fallback
- **Instant typing** of the full transcript into the active application
- Works on **macOS, Linux, Windows**

## Requirements
- Python 3.9+
- Microphone access
- OS permissions for global keyboard hooks (macOS will prompt)

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Optional GPU acceleration
- **NVIDIA CUDA**: install CUDA toolkit + compatible `ctranslate2` wheels (handled by `faster-whisper`)
- **AMD ROCm**: install ROCm build of PyTorch so `torch.cuda.is_available()` is true

## Run
```bash
python transcriptme.py
```

### Common options
```bash
python transcriptme.py --model tiny --device auto --compute-type auto
```

- `--model`: Whisper model size (`tiny` is the lightest and fastest)
- `--device`: `auto`, `cuda`, or `cpu`
- `--compute-type`: `auto`, `float16`, `int8` (auto picks float16 for GPU, int8 for CPU)

## Usage
1. Focus a text field in any app.
2. Press **\\** to start recording (you’ll hear a beep).
3. Speak.
4. Press **\\** again to stop and transcribe.
5. The transcript will be typed instantly into the focused text field.

## Notes
- If the hotkey also types a `\\` into your text field, use `--suppress` to prevent it (requires accessibility permissions on macOS).
- The first run will download the model.

## Troubleshooting
- If you get permission errors on macOS, enable **Accessibility** and **Input Monitoring** for your terminal.
- If microphone is silent, set the correct input device via `sounddevice` defaults or OS settings.

## License
MIT
