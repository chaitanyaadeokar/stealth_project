"""Faster-Whisper adapter for revisable live transcripts."""

import asyncio
import io
import logging
import threading
import wave
from collections.abc import Awaitable, Callable
from typing import Any
from datetime import datetime, timezone
from math import isfinite
from uuid import uuid4

import numpy as np
from openai import APIError, AsyncOpenAI

import live_whisper_diarize as live_whisper
from backend.app.core.config import Settings
from backend.app.pipelines.base import Pipeline
from backend.app.schemas.events import LiveEvent

logger = logging.getLogger(__name__)


class WhisperModelResource:
    """Load one model per manager and serialize inference across microphones."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: Any | None = None
        self.lock = threading.Lock()

    def get(self) -> Any:
        # Called under the inference lock.
        if self.model is None:
            settings = self.settings
            logger.info("stage=whisper_loading model=%s", settings.whisper_model)
            self.model = live_whisper.create_whisper_model(
                model_size=settings.whisper_model,
                device=None if settings.whisper_device == "auto" else settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            logger.info("stage=whisper_ready model=%s", settings.whisper_model)
        return self.model


def configure_reasoning(settings: Settings) -> None:
    live_whisper.configure_llm(settings.groq_api_key, settings.groq_model)


class WhisperPipeline(Pipeline):
    """Transcribe the active utterance and analyze it once after finalization."""

    def __init__(
        self, microphone_id: int, settings: Settings, model: WhisperModelResource | None = None
    ) -> None:
        self._microphone_id = microphone_id
        self._settings = settings
        self._model = model or WhisperModelResource(settings)
        self._last_partial = ""
        self._partial_revision = 0
        self._utterance_id = uuid4().hex
        self._utterance_timestamp = None
        self._publish_event: Callable[[LiveEvent], Awaitable[None]] | None = None
        self._analysis_tasks: set[asyncio.Task[None]] = set()
        self._final_handler = None
        self.language = "local"
        self._groq_audio = None

    def set_final_handler(self, handler) -> None:
        self._final_handler = handler

    def set_event_publisher(
        self, callback: Callable[[LiveEvent], Awaitable[None]]
    ) -> None:
        self._publish_event = callback

    async def process(self, chunk: Any) -> list[LiveEvent]:
        if self.language != "local":
            return []
        if self._utterance_timestamp is None:
            self._utterance_timestamp = datetime.now(timezone.utc)
        text = await self._decode(chunk, beam_size=1)
        if not text or text == self._last_partial:
            return []
        self._last_partial = text
        self._partial_revision += 1
        return [self._transcript_event("transcript.partial", text)]

    async def process_final(self, chunk: Any) -> list[LiveEvent]:
        if self._utterance_timestamp is None:
            self._utterance_timestamp = datetime.now(timezone.utc)
        try:
            if self.language == "local":
                text = await self._decode(chunk, self._settings.whisper_final_beam_size)
            else:
                text = await self._decode_groq(chunk)
        except APIError as error:
            logger.warning("stage=groq_transcription_failed mic_id=%s error=%s",
                           self._microphone_id, type(error).__name__)
            return [*await self.discard_pending(), self._event(
                "error", "Groq transcription failed. Try speaking again or select Current behavior."
            )]
        except Exception:
            logger.exception(
                "stage=final_decode_failed mic_id=%s utterance_id=%s",
                self._microphone_id, self._utterance_id,
            )
            return await self.discard_pending()
        if not text:
            return await self.discard_pending()
        event = self._transcript_event("transcript.final", text)
        self._reset()
        return [event]

    async def _decode_groq(self, chunk: bytes) -> str:
        if self._groq_audio is None:
            self._groq_audio = AsyncOpenAI(
                api_key=self._settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                timeout=15.0,
                max_retries=0,
            )
        samples = np.frombuffer(chunk, dtype="<f4")
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        audio = io.BytesIO()
        with wave.open(audio, "wb") as recording:
            recording.setparams((1, 2, self._settings.audio_sample_rate, 0, "NONE", "not compressed"))
            recording.writeframes(pcm.tobytes())
        options = {} if self.language in {"auto", "hinglish"} else {"language": self.language}
        result = await self._groq_audio.audio.transcriptions.create(
            file=("recording.wav", audio.getvalue(), "audio/wav"),
            model="whisper-large-v3-turbo",
            temperature=0,
            **options,
        )
        text = result.text.strip()
        if self.language == "hinglish":
            text = live_whisper.devanagari_to_hinglish(text)
        return text if any(character.isalnum() for character in text) else ""

    async def discard_pending(self) -> list[LiveEvent]:
        logger.debug(
            "stage=utterance_discarded mic_id=%s utterance_id=%s",
            self._microphone_id, self._utterance_id,
        )
        events = (
            [self._transcript_event("transcript.discarded", "")]
            if self._last_partial else []
        )
        self._reset()
        return events

    def _reset(self) -> None:
        self._last_partial = ""
        self._partial_revision = 0
        self._utterance_id = uuid4().hex
        self._utterance_timestamp = None

    def _transcript_event(self, event_type: str, text: str) -> LiveEvent:
        return self._event(event_type, text).model_copy(update={
            "event_id": self._utterance_id,
            "revision": self._partial_revision,
            "timestamp": self._utterance_timestamp,
        })

    async def _decode(self, chunk: Any, beam_size: int) -> str:
        audio = np.frombuffer(chunk, dtype="<f4")
        logger.debug(
            "stage=audio_decode mic_id=%s utterance_id=%s samples=%s beam_size=%s",
            self._microphone_id, self._utterance_id, audio.size, beam_size,
        )
        if not audio.size:
            return ""
        segments = await asyncio.to_thread(self._transcribe, audio, beam_size)
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        if self._settings.whisper_language == "hinglish" and text:
            text = live_whisper.devanagari_to_hinglish(text)
        return text if any(character.isalnum() for character in text) else ""

    def _transcribe(self, audio: np.ndarray, beam_size: int) -> list[Any]:
        with self._model.lock:
            segments, info = live_whisper.transcribe_audio(
                model=self._model.get(),
                audio=audio,
                language_mode=self._settings.whisper_language,
                task=self._settings.whisper_task,
                beam_size=beam_size,
                initial_prompt=self._settings.whisper_initial_prompt,
            )
        if info.duration_after_vad < 0.15:
            return []
        # Faster-Whisper's internal silence check can retain high-probability
        # silence when the decoder is confident in its generated text.
        return [
            segment for segment in segments
            if isfinite(segment.avg_logprob) and segment.avg_logprob >= -1.0
            and segment.no_speech_prob < 0.6 and segment.compression_ratio <= 2.4
        ]

    async def on_final(self, event: LiveEvent) -> None:
        """Start analysis only after the finalized transcript was published."""
        if self._final_handler is not None:
            self._final_handler(event, self._publish)
            return
        if not self._settings.groq_api_key:
            return
        task = asyncio.create_task(
            self._analyze(event),
            name=f"reasoning-mic-{self._microphone_id}",
        )
        self._analysis_tasks.add(task)
        task.add_done_callback(self._analysis_tasks.discard)

    async def _analyze(self, source: LiveEvent) -> None:
        statement = source.text
        try:
            reasoning = await asyncio.wait_for(
                asyncio.to_thread(live_whisper.fact_check_statement, statement),
                timeout=self._settings.llm_timeout_sec,
            )
            await self._publish(
                self._event("reasoning", reasoning, source_text=statement).model_copy(
                    update={"source_event_id": source.event_id}
                )
            )
        except TimeoutError:
            await self._publish(
                self._event(
                    "error",
                    "Reasoning timed out; live transcription is still running.",
                    source_text=statement,
                ).model_copy(update={"source_event_id": source.event_id})
            )
        except Exception as error:
            logger.exception("Reasoning failed for microphone %s", self._microphone_id)
            await self._publish(
                self._event(
                    "error",
                    f"Reasoning unavailable: {error}",
                    source_text=statement,
                ).model_copy(update={"source_event_id": source.event_id})
            )

    async def _publish(self, event: LiveEvent) -> None:
        if self._publish_event is not None:
            await self._publish_event(event)

    def _event(
        self, event_type: str, text: str, source_text: str | None = None
    ) -> LiveEvent:
        return LiveEvent(
            type=event_type,
            mic_id=self._microphone_id,
            speaker=f"Mic {self._microphone_id}",
            text=text,
            source_text=source_text,
        )

    async def shutdown(self) -> None:
        if self._groq_audio is not None:
            await self._groq_audio.close()
        for task in list(self._analysis_tasks):
            task.cancel()
        if self._analysis_tasks:
            await asyncio.gather(*self._analysis_tasks, return_exceptions=True)
