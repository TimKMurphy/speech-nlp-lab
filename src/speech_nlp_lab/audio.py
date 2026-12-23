from __future__ import annotations

from pathlib import Path
import numpy as np
import librosa


def load_mono_audio(audio_path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    waveform, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
    return waveform.astype(np.float32), sr

def extract_f0_and_rms(
    waveform: np.ndarray,
    sr: int,
    fmin_hz: float,
    fmax_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f0, _, _ = librosa.pyin(
        waveform,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sr
    )
    rms = librosa.feature.rms(y=waveform)[0]
    times = librosa.times_like(rms, sr=sr)
    min_len = min(len(times), len(f0), len(rms))
    return times[:min_len], f0[:min_len], rms[:min_len]

def summarize_window(
        values: np.ndarray,
        times:np.ndarray,
        start_sec: float,
        end_sec: float,
        stat: str = "mean",
        ignore_nan: bool = True,
) -> float:
    mask = (times >= start_sec) & (times < end_sec)
    window = values[mask]
    if window.size == 0:
        return float("nan")
    if ignore_nan:
        window = window[~np.isnan(window)]
    if window.size == 0:
        return float("nan")
    if stat == "median":
        return float(np.median(window))
    if stat == "std":
        return float(np.std(window))
    return float(np.mean(window))
                     