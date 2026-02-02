#!/usr/bin/env python3
"""TranscriptME: global hotkey speech-to-text with instant typing."""

import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from pynput import keyboard
from pynput.keyboard import Controller, KeyCode

try:
    import torch
except ImportError:  # pragma: no cover - torch is optional for device detection
    torch = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TranscriptME: hotkey speech-to-text")
    parser.add_argument("--model", default="tiny", help="Whisper model size")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--compute-type",
        choices=["auto", "float16", "int8"],
        default="auto",
        help="Compute type for inference",
    )
    parser.add_argument(
        "--suppress",
        action="store_true",
        help="Suppress the hotkey from reaching applications",
    )
    return parser.parse_args()


@dataclass
class Recording:
    sample_rate: int = 16000
    channels: int = 1

    def __post_init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.stream: Optional[sd.InputStream] = None
        self.queue: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        self.queue.put(indata.copy())

    def start(self) -> None:
        self.frames.clear()
        self.queue = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()

    def stop(self) -> np.ndarray:
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        while not self.queue.empty():
            self.frames.append(self.queue.get())
        if not self.frames:
            return np.zeros((0, self.channels), dtype=np.float32)
        return np.concatenate(self.frames, axis=0)


def beep(duration: float = 0.2, freq: float = 880.0, sample_rate: int = 16000) -> None:
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = 0.3 * np.sin(2 * np.pi * freq * t)
    sd.play(tone.astype(np.float32), sample_rate)
    sd.wait()


def select_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def select_compute_type(compute_arg: str, device: str) -> str:
    if compute_arg != "auto":
        return compute_arg
    return "float16" if device == "cuda" else "int8"


def transcribe_and_type(
    model: WhisperModel,
    audio: np.ndarray,
    controller: Controller,
) -> None:
    if audio.size == 0:
        print("No audio captured.")
        return
    audio = np.squeeze(audio)
    segments, _info = model.transcribe(audio, beam_size=5)
    text = "".join(segment.text for segment in segments).strip()
    if not text:
        print("No transcription output.")
        return
    print(f"Transcript: {text}")
    controller.type(text)


def main() -> int:
    args = parse_args()
    device = select_device(args.device)
    compute_type = select_compute_type(args.compute_type, device)

    print(f"Loading model '{args.model}' on {device} ({compute_type})...")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    recorder = Recording()
    controller = Controller()
    state = {"recording": False, "transcribing": False}
    lock = threading.Lock()

    def start_recording() -> None:
        with lock:
            if state["recording"] or state["transcribing"]:
                return
            state["recording"] = True
        beep()
        recorder.start()
        print("Recording... Press \\ to stop.")

    def stop_recording() -> None:
        with lock:
            if not state["recording"]:
                return
            state["recording"] = False
            state["transcribing"] = True
        audio = recorder.stop()

        def worker() -> None:
            try:
                transcribe_and_type(model, audio, controller)
            finally:
                with lock:
                    state["transcribing"] = False
                print("Ready. Press \\ to record.")

        threading.Thread(target=worker, daemon=True).start()

    hotkey = KeyCode.from_char("\\")

    def on_press(key):  # noqa: ANN001
        if key == hotkey:
            if state["recording"]:
                stop_recording()
            else:
                start_recording()

    print("Ready. Press \\ to record.")
    with keyboard.Listener(on_press=on_press, suppress=args.suppress) as listener:
        try:
            listener.join()
        except KeyboardInterrupt:
            print("Exiting...")
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
