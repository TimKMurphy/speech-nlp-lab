from faster_whisper import WhisperModel
import torch

def transcribe_words_faster(
        model: WhisperModel,
        audio_path: str
) -> list[dict]:
    segments, _ = model.transcribe(
        audio_path,
        word_timestampes=True,
        vad_filter=True
    )
    words: list[dict] = []
    for seg in segments:
        for w in seg.words or []:
            words.append(
                {
                    "word": str(w.word or "").strip(),
                    "start": float(w.start or 0.0)
                    "end": float(w.start or 0.0),
                }
            )
    return words