"""
transcriber.py
--------------
Transcribes audio/video files using OpenAI Whisper.
Supports: mp3, mp4, wav, m4a, webm, ogg
Saves transcript to data/transcripts/ with speaker timestamps.
"""

import os
import json
from pathlib import Path
from datetime import datetime
import openai
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

TRANSCRIPTS_DIR = Path(__file__).parent.parent / "data" / "transcripts"
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_FORMATS = {".mp3", ".mp4", ".wav", ".m4a", ".webm", ".ogg", ".mpeg"}


def transcribe_audio(file_path: str, language: str = "en") -> dict:
    """
    Transcribe an audio/video file using OpenAI Whisper.

    Args:
        file_path: Path to the audio/video file.
        language: Language code (default: 'en').

    Returns:
        dict with keys: text, segments, language, duration, file_name
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {path.suffix}. Use: {SUPPORTED_FORMATS}")

    print(f"  Transcribing: {path.name} ...")

    with open(file_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=language,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    segments = []
    for seg in response.segments:
        segments.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })

    result = {
        "file_name": path.name,
        "language": response.language,
        "duration_seconds": round(response.duration, 2),
        "full_text": response.text.strip(),
        "segments": segments,
        "transcribed_at": datetime.now().isoformat(),
    }

    # Save to data/transcripts/
    out_file = TRANSCRIPTS_DIR / f"{path.stem}_transcript.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"  Transcript saved → {out_file}")
    return result


def load_transcript(transcript_path: str) -> dict:
    """Load a previously saved transcript JSON file."""
    with open(transcript_path, "r") as f:
        return json.load(f)


def format_transcript_for_llm(transcript: dict) -> str:
    """
    Format the raw transcript into a clean string for LLM analysis.
    Adds timestamps so the LLM knows when things were said.
    """
    lines = []
    lines.append(f"MEETING TRANSCRIPT")
    lines.append(f"File: {transcript['file_name']}")
    lines.append(f"Duration: {transcript['duration_seconds']}s")
    lines.append(f"Language: {transcript['language']}")
    lines.append("=" * 60)
    lines.append("")

    for seg in transcript["segments"]:
        start = _format_time(seg["start"])
        lines.append(f"[{start}] {seg['text']}")

    return "\n".join(lines)


def _format_time(seconds: float) -> str:
    """Convert seconds to MM:SS format."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"
