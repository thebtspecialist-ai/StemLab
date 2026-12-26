import os
import time
import threading
import numpy as np
import soundfile as sf
import sounddevice as sd
import torch
import torchaudio

from .config import SAMPLE_RATE

_model_cache = None
_MODEL_NAME = "umxhq"


def _load_separator(device="cpu"):
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    import openunmix
    _model_cache = openunmix.umxhq(device=device)
    return _model_cache


def capture_live_mix(duration: float, device=None, out_path: str = "live_mix.wav"):
    print(f"Capturing {duration}s from device {device if device is not None else 'default'}...")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device
    )
    sd.wait()
    audio = audio.flatten()
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    sf.write(out_path, audio, SAMPLE_RATE)
    print(f"Saved live capture: {out_path}")
    return out_path


def separate_file(input_path: str, output_dir: str, device: str = "cpu"):
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model '{_MODEL_NAME}'...")
    separator = _load_separator(device=device)
    target_sr = separator.sample_rate

    print(f"Loading audio: {input_path}")
    audio, sr = torchaudio.load(input_path)

    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    if sr != target_sr:
        print(f"Resampling {sr} Hz -> {target_sr} Hz")
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        audio = resampler(audio)

    peak = audio.abs().max().item()
    if peak > 0:
        audio = audio / peak * 0.95

    print("Separating (this may take a while on CPU)...")
    with torch.no_grad():
        estimates = separator(audio.unsqueeze(0).to(device))

    stems = ["vocals", "drums", "bass", "other"]
    written = []
    for i, stem in enumerate(stems):
        stem_audio = estimates[0, i].cpu().numpy()
        mono = stem_audio.mean(axis=0)
        peak = np.max(np.abs(mono))
        if peak > 0:
            mono = mono / peak * 0.95
        out_path = os.path.join(output_dir, f"{stem}.wav")
        sf.write(out_path, mono, target_sr)
        written.append(out_path)
        print(f"  wrote {out_path}")

    return written


def separate_live(duration: float, output_dir: str, capture_device=None, model_device="cpu"):
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        tmp = os.path.join(output_dir, "_live_capture.wav")
    else:
        tmp = "_live_capture.wav"
    capture_live_mix(duration, device=capture_device, out_path=tmp)
    return separate_file(tmp, output_dir, device=model_device)


class LiveGroupSeparator:
    """
    Rolling capture -> separate loop.
    Calls on_cycle(stems_dict) after each chunk is separated.
    stems_dict = {"vocals": path, "drums": path, "bass": path, "other": path}
    """

    def __init__(self, capture_device=None, capture_seconds=5.0,
                 output_dir="stems_live", model_device="cpu"):
        self.capture_device = capture_device
        self.capture_seconds = capture_seconds
        self.output_dir = output_dir
        self.model_device = model_device
        self._stop = threading.Event()
        self._thread = None
        self._cycle = 0

    def start(self, on_cycle, on_error=None):
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(on_cycle, on_error), daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self, on_cycle, on_error):
        os.makedirs(self.output_dir, exist_ok=True)
        while not self._stop.is_set():
            try:
                self._cycle += 1
                cap_path = os.path.join(
                    self.output_dir, f"_capture_{self._cycle:04d}.wav"
                )
                capture_live_mix(
                    self.capture_seconds,
                    device=self.capture_device,
                    out_path=cap_path
                )
                if self._stop.is_set():
                    break
                stems = separate_file(
                    cap_path, self.output_dir, device=self.model_device
                )
                named = {}
                for p in stems:
                    base = os.path.splitext(os.path.basename(p))[0]
                    new_path = os.path.join(
                        self.output_dir, f"{base}_{self._cycle:04d}.wav"
                    )
                    try:
                        os.replace(p, new_path)
                    except OSError:
                        new_path = p
                    named[base] = new_path
                on_cycle(named)
            except Exception as e:
                if on_error:
                    on_error(f"{type(e).__name__}: {e}")
                else:
                    print(f"[live loop error] {e}")
                time.sleep(1.0)