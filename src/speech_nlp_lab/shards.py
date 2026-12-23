from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from faster_whisper import WhisperModel
import numpy as np
import pandas as pd
import torch

from speech_nlp_lab.audio import extract_f0_and_rms, load_mono_audio, summarize_window
from speech_nlp_lab.device import resolve_device

@dataclass
class ShardConfig:
    manifest_path: Path
    shard_dir: Path
    output_dir: Path
    num_shards: int = 6
    whisper_model_name: str = "base"
    sample_rate: int = 16000
    fmin_hz: float = 75.0
    fmax_hz: float = 400.0
    vad_filter: bool = True
    overwrite_shards: bool = False

def resolve_faster_whisper_settings() -> tuple[str, str]:
    device = resolve_device()
    if device.type == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"

def iter_manifest_shards(
        records: list[dict],
        num_shards: int = 6,
) -> list[tuple[int, list[dict]]]:
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not records:
        return []

    shard_size = math.ceil(len(records) / num_shards)
    shards: list[tuple[int, list[dict]]] = []
    for shard_idx in range(num_shards):
        start = shard_idx * shard_size
        end = min(start + shard_size, len(records))
        if start < end:
            shards.append((shard_idx, records[start:end]))
    return shards

def transcribe_words_faster(
    model: WhisperModel,
    audio_path: Path,
    vad_filter: bool = True,
) -> list[dict]:
    """Transcribe a clip with faster-whisper and return normalized word spans."""
    segments, _ = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        vad_filter=vad_filter,
    )
    words: list[dict] = []
    for seg in segments:
        for w in seg.words or []:
            if w is None:
                continue
            words.append(
                {
                    "word": str(w.word or "").strip(),
                    "start": float(w.start if w.start is not None else 0.0),
                    "end": float(w.end if w.end is not None else 0.0),
                }
            )
    return words

def _extract_clip_and_word_rows(
    item: dict,
    model: WhisperModel,
    device_label: str,
    config: ShardConfig,
) -> tuple[dict, list[dict]]:
    """Compute acoustic summaries, word timings, and baseline for one clip."""
    clip_id = str(item["clip_id"])
    speaker_id = str(item["speaker_id"])
    condition = str(item["condition"])
    audio_path = Path(item["audio_path"])

    waveform, sr = load_mono_audio(audio_path, config.sample_rate)
    duration_sec = float(len(waveform) / sr) if sr > 0 else float("nan")
    times, f0, rms = extract_f0_and_rms(
        waveform,
        sr,
        fmin_hz=config.fmin_hz,
        fmax_hz=config.fmax_hz,
    )

    words = transcribe_words_faster(
        model,
        audio_path,
        vad_filter=config.vad_filter,
    )

    gaps: list[float] = []
    prev_end = 0.0
    word_rows: list[dict] = []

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
                "start_sec": w["start"],
                "end_sec": w["end"],
                "prev_gap_sec": gap_sec,
                "word_f0_median_hz": summarize_window(
                    f0, times, w["start"], w["end"], stat="median"
                ),
                "word_rms_mean": summarize_window(
                    rms, times, w["start"], w["end"], stat="mean"
                ),
                "device_used": device_label,
                "whisper_backend": "faster-whisper",
                "whisper_model": config.whisper_model_name,
            }
        )

    word_count = len(words)
    speech_rate_wps = (
        float(word_count / duration_sec)
        if duration_sec and duration_sec > 0
        else float("nan")
    )
    mean_pause_sec = float(np.mean(gaps)) if gaps else 0.0
    voiced_f0 = f0[~np.isnan(f0)]
    f0_mean_hz = float(np.mean(voiced_f0)) if voiced_f0.size > 0 else float("nan")
    f0_std_hz = float(np.std(voiced_f0)) if voiced_f0.size > 0 else float("nan")
    rms_energy_mean = float(np.mean(rms)) if rms.size > 0 else float("nan")

    clip_row = {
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
        "baseline_score": mean_pause_sec,
        "error_note": "",
        "device_used": device_label,
        "whisper_backend": "faster-whisper",
        "whisper_model": config.whisper_model_name,
    }
    return clip_row, word_rows

def run_sharded_pilot(config: ShardConfig) -> None:
    """Process a manifest in resume-safe shards and write per-shard CSVs."""
    config.shard_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    shards = iter_manifest_shards(records, num_shards=config.num_shards)

    if not shards:
        print("Manifest is empty; nothing to process.", flush=True)
        return

    device, compute_type = resolve_faster_whisper_settings()
    print(
        f"Loading faster-whisper '{config.whisper_model_name}' on {device} ({compute_type})",
        flush=True,
    )
    model = WhisperModel(
        config.whisper_model_name,
        device=device,
        compute_type=compute_type,
    )

    for shard_idx, shard_records in shards:
        clip_out = config.shard_dir / f"shard_{shard_idx:02d}_clips.csv"
        word_out = config.shard_dir / f"shard_{shard_idx:02d}_words.csv"

        if not config.overwrite_shards and clip_out.exists() and word_out.exists():
            print(f"Skipping shard {shard_idx:02d} (already exists)", flush=True)
            continue

        t0 = time.perf_counter()
        clip_rows: list[dict] = []
        word_rows: list[dict] = []

        for item in shard_records:
            clip_row, clip_words = _extract_clip_and_word_rows(
                item=item,
                model=model,
                device_label=device,
                config=config,
            )
            clip_rows.append(clip_row)
            word_rows.extend(clip_words)

        pd.DataFrame(clip_rows).to_csv(clip_out, index=False)
        pd.DataFrame(word_rows).to_csv(word_out, index=False)
        elapsed = time.perf_counter() - t0
        print(
            f"Wrote shard {shard_idx:02d} ({len(shard_records)} clips) in {elapsed:.1f}s",
            flush=True,
        )


def merge_shards(shard_dir: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge completed shard CSVs into final deduplicated clip and word tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_files = sorted(shard_dir.glob("shard_*_clips.csv"))
    word_files = sorted(shard_dir.glob("shard_*_words.csv"))

    if not clip_files or not word_files:
        raise FileNotFoundError(f"No shard CSV pairs found in {shard_dir}")

    clips = pd.concat((pd.read_csv(p) for p in clip_files), ignore_index=True)
    words = pd.concat((pd.read_csv(p) for p in word_files), ignore_index=True)

    clips = clips.drop_duplicates(subset=["clip_id"], keep="last").reset_index(drop=True)
    words = words.drop_duplicates(
        subset=["clip_id", "token_idx"], keep="last"
    ).reset_index(drop=True)

    clips.to_csv(output_dir / "pilot_clip_summary.csv", index=False)
    words.to_csv(output_dir / "pilot_word_details.csv", index=False)
    return clips, words
