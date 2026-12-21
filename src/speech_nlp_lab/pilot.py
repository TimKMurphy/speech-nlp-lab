from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
import librosa
import torch
import whisper

def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class PilotConfig:
    manifest_path: Path
    output_dir: Path
    whisper_model_name: str = "base"
    sample_rate: int = 16000
    fmin_hz: float = 75.0
    fmax_hz: float = 400.0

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
                     
def run_pilot(config: PilotConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    device = resolve_device()
    model = whisper.load_model(config.whisper_model_name, device=device)

    records = json.loads(config.manifest_path.read_text(encoding='utf-8'))
    clip_rows: list[dict] = []
    word_rows: list[dict] = []

    for item in records:
        clip_id = str(item["clip_id"])
        speaker_id = str(item["speaker_id"])
        condition = str(item["condition"])
        audio_path = Path(item["audio_path"])

        waveform, sr = load_mono_audio(audio_path, config.sample_rate)
        duration_sec = float(len(waveform)/sr)
        times, f0, rms, = extract_f0_and_rms(
            waveform,
            sr,
            config.fmin_hz,
            config.fmax_hz  
        )

        result = model.transcribe(str(audio_path), word_timestamps = True)
        words: list[dict] = []
        for seg in result.get("segments", []) or []:
            raw_words = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
            for w in raw_words or []:
                if w is None:
                    continue
                if isinstance(w, dict):
                    word_text = w.get("word", "")
                    start_sec = w.get("start", 0.0)
                    end_sec = w.get("end", 0.0)
                else:
                    word_text = getattr(w, "word", "")
                    start_sec = getattr(w, "start", 0.0)
                    end_sec = getattr(w, "end", 0.0)

                words.append(
                    {
                        "word": str(word_text or "").strip(),
                        "start": float(start_sec if start_sec is not None else 0.0),
                        "end": float(end_sec if end_sec is not None else 0.0),
                    }
                )

        gaps: list[float] = []
        prev_end = 0.0
        for idx, w in enumerate(words):
            gap_sec = max(0.0, w["start"] - prev_end)
            gaps.append(gap_sec)
            prev_end = max(prev_end, w["end"])
            word_rows.append(
                {
                    "clip_id": clip_id,
                    "speaker_id": speaker_id,
                    "condition": condition,
                    "token_idx": idx,
                    "word": w["word"],
                    "end_sec": w["end"],
                    "prev_gap_sec": gap_sec,
                    "word_f0_median_hz": summarize_window(
                        f0, times, w["start"], w["end"], stat="median"
                    ),
                    "word_rms_mean": summarize_window(
                                            rms, times, w["start"], w["end"], stat="median"
                                        ),
                    "device_used": str(device),
                    "whisper_model": config.whisper_model_name
                }
            )

        word_count = len(words)
        speech_rate_wps = float(word_count / duration_sec) if duration_sec > 0 else float("nan")
        mean_pause_sec = float(np.mean(gaps)) if gaps else 0.0
        voiced_f0 = f0[~np.isnan(f0)]
        f0_mean_hz = float(np.mean(voiced_f0)) if voiced_f0.size > 0 else float("nan")
        f0_std_hz = float(np.std(voiced_f0)) if voiced_f0.size > 0 else float("nan")
        rms_energy_mean = float(np.mean(rms)) if rms.size > 0 else float("nan")

        baseline_score = mean_pause_sec

        clip_rows.append(
            {
                "clip_id": clip_id,
                "speaker_id": speaker_id,
                "condition": condition,
                "duration_sec": duration_sec,
                "word_count": word_count,
                "speech_rate_wps": speech_rate_wps,
                "mean_pause_sec": mean_pause_sec,
                "f0_mean_hz": f0_mean_hz,
                "f0_std_hz": f0_std_hz,
                "rms_energy_mean": rms_energy_mean,
                "baseline_score": baseline_score,
                "error_note": "",
                "device_used": str(device),
                "whisper_model": config.whisper_model_name
            }
        )

    config.output_dir.mkdir(parents = True, exist_ok = True)
    clip_df = pd.DataFrame(clip_rows)
    word_df = pd.DataFrame(word_rows)

    clip_df.to_csv(config.output_dir / "pilot_clip_summary.csv", index=False)
    word_df.to_csv(config.output_dir / "pilot_word_details.csv", index=False)
    return clip_df, word_df

def main(config_path: Path) -> None:
    run_pilot(config_path)