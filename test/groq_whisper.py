"""Transcribe microphone recordings or an audio file with Groq Whisper."""

import argparse
import io
import os
import wave
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = ROOT / "tests" / "jfk.flac"
OUTPUT_PATH = Path(__file__).with_name("output.txt")
SAMPLE_RATE = 16000


def transcribe(client, audio, language):
    result = client.audio.transcriptions.create(
        file=audio,
        model="whisper-large-v3-turbo",
        response_format="verbose_json",
        temperature=0,
        language=language,
    )
    transcript = result.text.strip()
    if transcript:
        output = f"Language: {result.language}\n{transcript}"
        with OUTPUT_PATH.open("a", encoding="utf-8") as output_file:
            output_file.write(f"{output}\n\n")
        print(output)
    else:
        print("No speech transcribed.")


def microphone_loop(client, language):
    import sounddevice as sd

    try:
        while input("\nPress Enter to record, or type q to quit: ").strip().lower() != "q":
            recording = io.BytesIO()
            with wave.open(recording, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))

                def capture(data, frames, time_info, status):
                    wav.writeframesraw(data)

                with sd.RawInputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=capture
                ):
                    input("Recording. Speak now, then press Enter to transcribe: ")

            if recording.tell() <= 44:
                print("No audio captured. Try recording again.")
                continue

            print("Transcribing…", flush=True)
            transcribe(client, ("microphone.wav", recording.getvalue(), "audio/wav"), language)
    except (EOFError, KeyboardInterrupt):
        print("\nDone.")
    except sd.PortAudioError as error:
        raise SystemExit(f"Could not open the default microphone: {error}") from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path)
    parser.add_argument("--sample", action="store_true", help="Transcribe the bundled JFK sample")
    parser.add_argument("--language", help="Optional ISO 639-1 hint, such as hi")
    args = parser.parse_args()

    if args.sample and args.audio:
        parser.error("Choose either --sample or an audio file.")
    audio_path = DEFAULT_AUDIO if args.sample else args.audio
    if audio_path and not audio_path.is_file():
        parser.error(f"Audio file does not exist: {audio_path}")

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        parser.exit(1, "Set GROQ_API_KEY in the environment or repository .env file.\n")

    try:
        with OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=30.0,
            max_retries=0,
        ) as client:
            if audio_path:
                with audio_path.open("rb") as audio:
                    transcribe(client, audio, args.language)
            else:
                microphone_loop(client, args.language)
    except ModuleNotFoundError as error:
        if error.name != "sounddevice":
            raise
        parser.exit(1, "Microphone mode requires sounddevice from requirements-live.txt.\n")
    except APIError as error:
        status = getattr(error, "status_code", None)
        detail = f" (HTTP {status})" if status is not None else ""
        parser.exit(1, f"Groq transcription failed: {type(error).__name__}{detail}.\n")

if __name__ == "__main__":
    main()
