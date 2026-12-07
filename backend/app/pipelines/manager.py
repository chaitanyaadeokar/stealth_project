"""Coordinate microphone workers and distribute their live events."""

import asyncio
import logging
from collections import defaultdict

from backend.app.core.config import Settings
from backend.app.core.system_log import log_output
from backend.app.pipelines.whisper_pipeline import (
    WhisperModelResource,
    WhisperPipeline,
    configure_reasoning,
)
from backend.app.pipelines.worker import PipelineStatus, PipelineWorker
from backend.app.schemas.events import LiveEvent
from backend.app.services.transcripts import TranscriptService

logger = logging.getLogger(__name__)

MICROPHONE_IDS = (1, 2)
COMBINED_STREAM_ID = 0
EVENT_HISTORY_LIMIT = 200
SUBSCRIBER_QUEUE_SIZE = 100


class PipelineManager:
    """Own isolated workers and deliver their events to live clients."""

    def __init__(
        self,
        settings: Settings,
        transcript_service: TranscriptService,
        orchestration=None,
    ) -> None:
        self._transcript_service = transcript_service
        self._orchestration = orchestration
        self._event_history: list[LiveEvent] = []
        self._partial_events: dict[int, LiveEvent] = {}
        self._subscribers: dict[int, set[asyncio.Queue[LiveEvent]]] = defaultdict(set)
        self._audio_sources: set[int] = set()
        self._settings = settings
        self._pipelines: dict[int, WhisperPipeline] = {}
        self._workers = self._create_workers(settings)

    def _create_workers(self, settings: Settings) -> dict[int, PipelineWorker]:
        """Create one fresh pipeline and worker for each microphone."""
        workers = {}
        model = WhisperModelResource(settings)
        for microphone_id in MICROPHONE_IDS:
            pipeline = WhisperPipeline(microphone_id, settings, model)
            self._pipelines[microphone_id] = pipeline
            pipeline.set_event_publisher(self.publish)
            if self._orchestration is not None:
                pipeline.set_final_handler(self._orchestration.enqueue)
            workers[microphone_id] = PipelineWorker(
                microphone_id=microphone_id,
                pipeline=pipeline,
                on_event=self.publish,
                settings=settings,
            )
        return workers

    def start_workers(self) -> None:
        """Launch the long-running task for every worker."""
        configure_reasoning(self._settings)
        for worker in self._workers.values():
            worker.launch()

    async def shutdown_workers(self) -> None:
        """Stop every worker before application shutdown."""
        for worker in self._workers.values():
            await worker.shutdown()

    async def publish(self, event: LiveEvent) -> None:
        """Persist an event where appropriate and fan it out to clients."""
        self._remember(event)
        await self._persist_event(event)
        subscribers = self._queues_for(event.mic_id)
        delivered = 0
        for queue in subscribers:
            delivered += self._offer_event(queue, event)
        if event.type != "transcript.partial":
            log_output(
                logger, "live_event_published",
                event_type=event.type, event_id=event.event_id,
                utterance_id=event.source_event_id or event.event_id, mic_id=event.mic_id,
                subscribers=len(subscribers), queued_subscribers=delivered,
                output={
                    "text": event.text,
                    "audio_trace": event.audio_trace,
                    "ethical_evaluation": event.ethical_evaluation,
                    "decision_trail": event.decision_trail,
                },
            )

    async def _persist_event(self, event: LiveEvent) -> None:
        """Persist without allowing database errors to interrupt live delivery."""
        try:
            await self._transcript_service.save(event)
        except Exception:
            logger.exception("Could not persist event from microphone %s", event.mic_id)

    def _remember(self, event: LiveEvent) -> None:
        if event.type == "transcript.partial":
            self._partial_events[event.mic_id] = event
            return
        if event.type in {"transcript.final", "transcript.discarded"}:
            partial = self._partial_events.get(event.mic_id)
            if partial and partial.event_id == event.event_id:
                self._partial_events.pop(event.mic_id)
        self._event_history.append(event)
        del self._event_history[:-EVENT_HISTORY_LIMIT]

    def _queues_for(self, microphone_id: int) -> list[asyncio.Queue[LiveEvent]]:
        """Return subscribers for the mic plus subscribers of the combined feed."""
        return [
            *self._subscribers[microphone_id],
            *self._subscribers[COMBINED_STREAM_ID],
        ]

    @staticmethod
    def _offer_event(queue: asyncio.Queue[LiveEvent], event: LiveEvent) -> bool:
        if queue.full():
            logger.warning("Dropping live event because a client is too slow")
            return False
        queue.put_nowait(event)
        return True

    def subscribe(self, stream_id: int) -> asyncio.Queue[LiveEvent]:
        """Register one client for a microphone or the combined stream (zero)."""
        queue: asyncio.Queue[LiveEvent] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)
        self._subscribers[stream_id].add(queue)
        if stream_id == COMBINED_STREAM_ID:
            # Reserve space for both current partials and incoming live events.
            history = self._event_history[-(SUBSCRIBER_QUEUE_SIZE - 10) :]
            for event in [*history, *self._partial_events.values()]:
                self._offer_event(queue, event)
        return queue

    def live_snapshot(self) -> list[LiveEvent]:
        """Return recent events for initial load and reconnect recovery."""
        return [*self._event_history, *self._partial_events.values()]

    def unsubscribe(self, stream_id: int, queue: asyncio.Queue[LiveEvent]) -> None:
        """Remove a disconnected client from its stream."""
        self._subscribers[stream_id].discard(queue)

    def claim_audio_source(self, microphone_id: int) -> bool:
        if microphone_id in self._audio_sources:
            return False
        self._audio_sources.add(microphone_id)
        return True

    async def release_audio_source(self, microphone_id: int) -> None:
        try:
            await self._worker_for(microphone_id).abort()
        finally:
            self._audio_sources.discard(microphone_id)

    def start(self, microphone_id: int) -> PipelineStatus:
        """Start one microphone pipeline."""
        worker = self._worker_for(microphone_id)
        worker.start()
        log_output(logger, "microphone_started", mic_id=microphone_id, status=worker.status)
        return worker.status

    async def stop(self, microphone_id: int) -> PipelineStatus:
        """Pause one microphone pipeline."""
        worker = self._worker_for(microphone_id)
        await worker.stop()
        log_output(logger, "microphone_stopped", mic_id=microphone_id, status=worker.status)
        return worker.status

    async def start_with_language(self, microphone_id: int, language: str) -> PipelineStatus:
        worker = self._worker_for(microphone_id)
        pipeline = self._pipelines[microphone_id]

        def configure() -> None:
            pipeline.language = language

        await worker.start_configured(configure)
        log_output(logger, "microphone_started", mic_id=microphone_id, status=worker.status)
        return worker.status

    @property
    def groq_transcription_available(self) -> bool:
        return bool(self._settings.groq_api_key)

    def status(self, microphone_id: int) -> PipelineStatus:
        """Return one microphone pipeline's current status."""
        return self._worker_for(microphone_id).status

    async def submit_audio(self, microphone_id: int, audio: bytes) -> None:
        """Pass a PCM chunk to the worker that owns its microphone."""
        await self._worker_for(microphone_id).submit(audio)

    async def flush_audio(self, microphone_id: int) -> None:
        """Finalize audio received before the client's flush command."""
        await self._worker_for(microphone_id).flush()

    def _worker_for(self, microphone_id: int) -> PipelineWorker:
        try:
            return self._workers[microphone_id]
        except KeyError as error:
            raise ValueError("microphone_id must be 1 or 2") from error
