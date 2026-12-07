"""Asynchronous worker for one microphone's streaming pipeline."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from enum import StrEnum

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from backend.app.core.config import Settings
from backend.app.pipelines.base import Pipeline
from backend.app.schemas.events import LiveEvent

logger = logging.getLogger(__name__)
BYTES_PER_SAMPLE = 4
MIN_SPEECH_SECONDS = 0.15
FRAME_SECONDS = 0.2
VAD_OPTIONS = VadOptions(min_speech_duration_ms=64, speech_pad_ms=0)


class PipelineStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"


class PipelineWorker:
    """Preserve audio order while decoding coalesced utterance snapshots."""

    def __init__(
        self,
        microphone_id: int,
        pipeline: Pipeline,
        on_event: Callable[[LiveEvent], Awaitable[None]],
        settings: Settings,
    ) -> None:
        self.microphone_id = microphone_id
        self._pipeline = pipeline
        self.on_event = on_event
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=settings.audio_queue_size)
        self._ready = asyncio.Event()
        self._active = False
        self._generation = 0
        self._gap = False
        self._state_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._sample_rate = settings.audio_sample_rate
        bytes_per_second = self._sample_rate * BYTES_PER_SAMPLE
        self._frame_bytes = int(self._sample_rate * FRAME_SECONDS) * BYTES_PER_SAMPLE
        self._window_bytes = int(bytes_per_second * settings.streaming_window_sec)
        self._step_bytes = int(bytes_per_second * settings.streaming_update_sec)
        self._silence_samples = round(self._sample_rate * settings.sentence_silence_sec)
        self._speech_threshold = settings.speech_rms_threshold
        self._max_buffer_bytes = int(bytes_per_second * settings.max_utterance_sec)
        self._min_speech_samples = round(self._sample_rate * MIN_SPEECH_SECONDS)
        self._buffer = bytearray()
        self._remainder = bytearray()
        self._previous_frame = b""
        self._suppress_until_silence = False
        self._reset_utterance()

    @property
    def status(self) -> PipelineStatus:
        return PipelineStatus.RUNNING if self._active else PipelineStatus.IDLE

    def start(self) -> None:
        self._active = True

    async def start_configured(self, configure: Callable[[], None]) -> None:
        async with self._state_lock:
            if not self._active:
                configure()
                self.start()

    async def stop(self) -> None:
        self._active = False
        await self.flush()

    async def abort(self) -> None:
        """Drop audio from a disconnected source, including an in-flight decode."""
        self._active = False
        self._generation += 1
        async with self._state_lock:
            self._drain_queue()
            self._gap = False
            self._suppress_until_silence = False
            self._remainder.clear()
            self._previous_frame = b""
            self._reset_utterance()
            await self._publish_events(await self._pipeline.discard_pending())

    async def flush(self) -> None:
        """Use an explicit capture boundary, such as push-to-talk release."""
        async with self._state_lock:
            await self._process_batch(self._drain_queue(), flush=True)

    async def submit(self, chunk: bytes) -> None:
        if not self._active or not chunk:
            return
        if len(chunk) % BYTES_PER_SAMPLE or len(chunk) > self._frame_bytes * 10:
            self._mark_gap()
            return
        if self._queue.full():
            self._mark_gap()
        self._queue.put_nowait(chunk)
        self._ready.set()

    def _mark_gap(self) -> None:
        self._drain_queue()
        self._gap = True
        self._generation += 1
        self._ready.set()
        logger.warning("stage=audio_gap mic_id=%s", self.microphone_id)

    def launch(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name=f"microphone-{self.microphone_id}")

    async def shutdown(self) -> None:
        await self.abort()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._pipeline.shutdown()

    def _drain_queue(self) -> list[bytes]:
        chunks = []
        while not self._queue.empty():
            chunks.append(self._queue.get_nowait())
            self._queue.task_done()
        self._ready.clear()
        return chunks

    async def _run(self) -> None:
        await self._pipeline.start()
        while True:
            await self._ready.wait()
            async with self._state_lock:
                try:
                    await self._process_batch(self._drain_queue())
                except Exception:
                    logger.exception("stage=audio_processing_failed mic_id=%s", self.microphone_id)

    async def _process_batch(self, chunks: list[bytes], *, flush: bool = False) -> None:
        generation = self._generation
        if self._gap:
            self._gap = False
            self._remainder.clear()
            self._previous_frame = b""
            self._reset_utterance()
            self._suppress_until_silence = True
            await self._publish_events(await self._pipeline.discard_pending())
        if chunks:
            logger.debug(
                "stage=audio_input mic_id=%s samples=%s",
                self.microphone_id, sum(map(len, chunks)) // BYTES_PER_SAMPLE,
            )
        audio = bytes(self._remainder) + b"".join(chunks)
        complete = len(audio) if flush else len(audio) // self._frame_bytes * self._frame_bytes
        self._remainder[:] = audio[complete:]
        for offset in range(0, complete, self._frame_bytes):
            if generation != self._generation:
                return
            frame = audio[offset:min(offset + self._frame_bytes, complete)]
            boundary = self._record_frame(frame)
            if boundary:
                await self._finish(generation, boundary)
        if generation != self._generation:
            return
        if flush:
            await self._finish(generation, "flush")
            self._previous_frame = b""
            self._suppress_until_silence = False
        elif (
            not self._suppress_until_silence
            and self._speech_samples >= self._min_speech_samples
            and len(self._buffer) >= self._window_bytes
            and self._bytes_since_process >= self._step_bytes
        ):
            self._bytes_since_process = 0
            events = await self._pipeline.process(bytes(self._buffer))
            if generation == self._generation:
                await self._publish_events(events)

    async def _handle_chunk(self, chunk: bytes) -> None:
        await self._process_batch([chunk])

    def _is_speech(self, frame: bytes, samples: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(samples))))
        if rms <= self._speech_threshold:
            return False
        recent = np.frombuffer(self._previous_frame + frame, dtype="<f4")
        frame_start = len(self._previous_frame) // BYTES_PER_SAMPLE
        return any(
            span["end"] > frame_start
            for span in get_speech_timestamps(recent, VAD_OPTIONS, self._sample_rate)
        )

    def _record_frame(self, frame: bytes) -> str | None:
        samples = np.frombuffer(frame, dtype="<f4")
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1.0:
            self._previous_frame = b""
            self._suppress_until_silence = True
            return "invalid_pcm"
        speech = self._is_speech(frame, samples)
        if speech:
            if not self._speech_samples and not self._suppress_until_silence:
                self._buffer.extend(self._previous_frame)
            self._speech_samples += len(samples)
            self._silence_run = 0
        elif self._speech_samples or self._suppress_until_silence:
            self._silence_run += len(samples)
        if self._speech_samples and not self._suppress_until_silence:
            self._buffer.extend(frame)
            if speech:
                self._bytes_since_process += len(frame)
        self._previous_frame = frame

        if self._silence_run >= self._silence_samples:
            self._suppress_until_silence = False
            return "silence"
        if len(self._buffer) >= self._max_buffer_bytes:
            self._suppress_until_silence = True
            return "duration_limit"
        return None

    async def _finish(self, generation: int, boundary: str) -> None:
        eligible = (
            boundary in {"silence", "flush"}
            and not self._suppress_until_silence
            and self._speech_samples >= self._min_speech_samples
        )
        # Keep a little trailing context without feeding a long silence to Whisper.
        trim = max(0, self._silence_run - self._frame_bytes // BYTES_PER_SAMPLE)
        end = len(self._buffer) - trim * BYTES_PER_SAMPLE
        audio = bytes(self._buffer[:max(0, end)]) if eligible else b""
        speech_samples = self._speech_samples
        self._reset_utterance()
        if not audio:
            await self._publish_events(await self._pipeline.discard_pending())
            return
        try:
            events = await self._pipeline.process_final(audio)
        except Exception:
            logger.exception("stage=final_decode_failed mic_id=%s", self.microphone_id)
            events = await self._pipeline.discard_pending()
        if generation != self._generation:
            events = [
                event.model_copy(update={"type": "transcript.discarded", "text": ""})
                for event in events
                if event.type.startswith("transcript.")
            ]
        audio_trace = {
            "boundary": boundary,
            "vad": "silero",
            "audio_ms": round(1000 * len(audio) / BYTES_PER_SAMPLE / self._sample_rate),
            "speech_ms": round(1000 * speech_samples / self._sample_rate),
        }
        await self._publish_events([
            event.model_copy(update={"audio_trace": audio_trace})
            if event.type == "transcript.final" else event
            for event in events
        ])

    async def _publish_events(self, events: list[LiveEvent]) -> None:
        for event in events:
            if event.type == "transcript.final":
                logger.info(
                    "stage=transcript_final mic_id=%s utterance_id=%s chars=%s",
                    event.mic_id, event.event_id, len(event.text),
                )
            await self.on_event(event)
            if event.type == "transcript.final":
                await self._pipeline.on_final(event)

    def _reset_utterance(self) -> None:
        self._buffer.clear()
        self._bytes_since_process = 0
        self._silence_run = 0
        self._speech_samples = 0
