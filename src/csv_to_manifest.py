from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def normalize_visit(visit_value: object) -> str:
    """Return a folder name like 'visit_1' whether CSV has 'visit_1' or '1'."""
    text = str(visit_value).strip()
    if text.startswith("visit_"):
        return text
    return f"visit_{text}"


def csv_to_manifest(
    csv_path: Path,
    data_dir: Path,
    output_path: Path,
    check_files: bool = True,
) -> list[dict[str, str]]:
    """Convert pilot metadata CSV into the JSON manifest used by PilotConfig."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_cols = {"snum", "visit", "trialnum", "cond"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_cols)}")

    entries: list[dict[str, str]] = []
    missing_audio: list[str] = []

    for row in df.itertuples(index=False):
        speaker_id = str(row.snum).strip()
        visit_folder = normalize_visit(row.visit)
        trial_stem = str(row.trialnum).strip()
        if trial_stem.endswith(".wav"):
            trial_stem = Path(trial_stem).stem
        condition = str(row.cond).strip()

        audio_path = data_dir / speaker_id / visit_folder / f"{trial_stem}.wav"
        if check_files and not audio_path.exists():
            missing_audio.append(audio_path.as_posix())

        entries.append(
            {
                "clip_id": f"{speaker_id}_{visit_folder}_{trial_stem}",
                "speaker_id": speaker_id,
                "condition": condition,
                "audio_path": audio_path.as_posix(),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    if missing_audio:
        print(f"Warning: {len(missing_audio)} audio files were not found on disk.")
        for p in missing_audio[:10]:
            print(f"  missing: {p}")

    return entries


def project_root() -> Path:
    """Return the repo root assuming this script lives in <root>/src/."""
    return Path(__file__).resolve().parent.parent


def main() -> None:
    root = project_root()

    parser = argparse.ArgumentParser(
        description="Convert pilot metadata CSV to JSON manifest."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=root / "data" / "pilot_wavs"/ "metadata.csv",
        help="Path to input metadata CSV",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "data",
        help="Root data directory containing participant folders",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / "data" / "pilot_wavs" / "pilot_manifest.json",
        help="Output JSON manifest path",
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="Skip checking whether each .wav file exists",
    )
    args = parser.parse_args()

    entries = csv_to_manifest(
        csv_path=args.csv,
        data_dir=args.data_dir,
        output_path=args.output,
        check_files=not args.no_check,
    )
    print(f"Wrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()