import asyncio
import os
from pathlib import Path
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from backend.app.core.config import Settings
from backend.app.pipelines.base import Pipeline
from backend.app.pipelines.whisper_pipeline import WhisperPipeline
from backend.app.pipelines.manager import PipelineManager
from backend.app.pipelines.worker import PipelineWorker
from backend.app.schemas.discussion import Intent
from backend.app.schemas.events import LiveEvent
from backend.app.services.orchestration import OrchestrationEngine


class FakeStreamingPipeline(Pipeline):
    def __init__(self) -> None:
        self.revision = 0
        self.partial = ""
        self.analyzed: list[str] = []
        self.fail_next = False

    async def process(self, chunk: bytes) -> list[LiveEvent]:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("temporary transcription failure")
        self.revision += 1
        self.partial = (
            "The person I am working"
            if self.revision == 1
            else "The person I am working with is stupid."
        )
        return [
            LiveEvent(type="transcript.partial", mic_id=1, text=self.partial)
        ]

    async def process_final(self, chunk: bytes) -> list[LiveEvent]:
        await self.process(chunk)
        if not self.partial:
            return []
        text, self.partial = self.partial, ""
        return [LiveEvent(type="transcript.final", mic_id=1, text=text)]

    async def discard_pending(self) -> list[LiveEvent]:
        self.partial = ""
        return []

    async def on_final(self, event: LiveEvent) -> None:
        self.analyzed.append(event.text)


class StreamingPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_decode_uses_accuracy_settings_and_vocabulary(self) -> None:
        pipeline = WhisperPipeline(1, Settings(
            _env_file=None,
            whisper_final_beam_size=5,
            whisper_initial_prompt="ExampleName, ExamplePlace",
        ))
        pipeline._model.model = object()
        audio = np.ones(16_000, dtype=np.float32).tobytes()
        with patch(
            "backend.app.pipelines.whisper_pipeline.live_whisper.transcribe_audio",
            return_value=(
                [SimpleNamespace(text="A complete sentence.", avg_logprob=-0.2,
                                 no_speech_prob=0.1, compression_ratio=1.0)],
                SimpleNamespace(duration_after_vad=1.0),
            ),
        ) as transcribe:
            await pipeline.process(audio)
            self.assertEqual(transcribe.call_args.kwargs["beam_size"], 1)
            await pipeline.process_final(audio)
            self.assertEqual(transcribe.call_args.kwargs["beam_size"], 5)
            self.assertEqual(
                transcribe.call_args.kwargs["initial_prompt"],
                "ExampleName, ExamplePlace",
            )

    async def test_whisper_revises_one_partial_and_finalizes_once(self) -> None:
        pipeline = WhisperPipeline(1, Settings(_env_file=None))
        revisions = iter(
            [
                [SimpleNamespace(text="The person I am working")],
                [SimpleNamespace(text="The person I am working with is stupid.")],
                [SimpleNamespace(text="The person I am working with is stupid.")],
            ]
        )
        pipeline._transcribe = lambda _audio, _beam_size: next(revisions)
        audio = np.ones(16_000, dtype=np.float32).tobytes()

        first = await pipeline.process(audio)
        second = await pipeline.process(audio)
        final = await pipeline.process_final(audio)
        self.assertEqual(await pipeline.discard_pending(), [])

        self.assertEqual([event.type for event in first + second], [
            "transcript.partial",
            "transcript.partial",
        ])
        self.assertEqual(second[0].text, "The person I am working with is stupid.")
        self.assertEqual(first[0].event_id, second[0].event_id)
        self.assertEqual(second[0].event_id, final[0].event_id)
        self.assertEqual([event.text for event in final], [
            "The person I am working with is stupid."
        ])
    async def test_punctuation_does_not_split_completed_utterance(self) -> None:
        pipeline = WhisperPipeline(1, Settings(_env_file=None))
        pipeline._transcribe = lambda *_: [SimpleNamespace(text="Dr. Smith is here.")]
        audio = np.ones(16_000, dtype=np.float32).tobytes()
        events = await pipeline.process_final(audio)
        self.assertEqual([event.text for event in events], ["Dr. Smith is here."])

    async def test_rejected_decode_clears_partial_without_final(self) -> None:
        pipeline = WhisperPipeline(1, Settings(_env_file=None))
        pipeline._model.model = object()
        audio = np.ones(16_000, dtype=np.float32).tobytes()
        valid = SimpleNamespace(text="A stale partial.", avg_logprob=-0.2,
                                no_speech_prob=0.1, compression_ratio=1.0)
        rejected = [
            SimpleNamespace(**(vars(valid) | override))
            for override in (
                {"avg_logprob": -1.4}, {"no_speech_prob": 0.9}, {"compression_ratio": 3.0}
            )
        ]
        for segments, duration in [(rejected, 1.0), ([valid], 0.0)]:
            with patch(
                "backend.app.pipelines.whisper_pipeline.live_whisper.transcribe_audio",
                side_effect=[
                    ([valid], SimpleNamespace(duration_after_vad=1.0)),
                    (segments, SimpleNamespace(duration_after_vad=duration)),
                ],
            ):
                partial = (await pipeline.process(audio))[0]
                discard = (await pipeline.process_final(audio))[0]
                self.assertEqual(discard.type, "transcript.discarded")
                self.assertEqual(discard.event_id, partial.event_id)

    async def test_silence_and_noise_skip_decode_and_evaluation(self) -> None:
        pipeline = WhisperPipeline(1, Settings(_env_file=None))
        pipeline._transcribe = Mock(side_effect=AssertionError("Unexpected decode"))
        handler = Mock()
        pipeline.set_final_handler(handler)
        publish = AsyncMock()
        worker = PipelineWorker(1, pipeline, publish, Settings(_env_file=None))
        silence = np.zeros(3200, dtype=np.float32).tobytes()
        noise = np.random.default_rng(42).normal(0, 0.025, 32_000).astype(np.float32)
        await worker._process_batch([silence] * 150)
        await worker._process_batch([noise.tobytes(), silence * 10], flush=True)
        pipeline._transcribe.assert_not_called()
        handler.assert_not_called()
        publish.assert_not_awaited()

    @unittest.skipUnless(os.getenv("TEST_WHISPER_MODEL_PATH"), "local Whisper model required")
    async def test_real_whisper_sentence_routes_once_with_matching_text_and_id(self) -> None:
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio

        settings = Settings(_env_file=None)
        pipeline = WhisperPipeline(1, settings)
        model_path = os.environ["TEST_WHISPER_MODEL_PATH"]
        pipeline._model.model = await asyncio.to_thread(
            WhisperModel, model_path, device="cpu", compute_type="int8"
        )
        classify = AsyncMock(return_value=SimpleNamespace(intent=Intent.FACT_CLAIM))
        reasoning = AsyncMock(return_value={"text": "Response"})
        ethics = AsyncMock(return_value=({"status": "completed"}, {"text": "Response"}, None))
        engine = OrchestrationEngine(
            SimpleNamespace(receive=Mock(return_value=([], True)), read=AsyncMock(return_value=[])),
            SimpleNamespace(classify=classify),
            {Intent.FACT_CLAIM: SimpleNamespace(run=reasoning)},
            SimpleNamespace(submit=Mock(return_value=True)),
            settings,
            ethics=SimpleNamespace(evaluate_live=ethics),
        )
        publish = AsyncMock()
        pipeline.set_event_publisher(publish)
        pipeline.set_final_handler(engine.enqueue)
        worker = PipelineWorker(1, pipeline, publish, settings)
        samples = decode_audio(str(Path(__file__).with_name("jfk.flac")))
        silence = np.zeros(3200, dtype=np.float32).tobytes()
        engine.start()
        try:
            await worker._process_batch([silence] * 150)
            publish.assert_not_awaited()
            classify.assert_not_awaited()
            ethics.assert_not_awaited()
            for i in range(0, len(samples), 3200):
                await worker._handle_chunk(samples[i:i + 3200].tobytes())
            self.assertTrue(publish.await_args_list)
            self.assertTrue(all(call.args[0].type == "transcript.partial" for call in publish.await_args_list))
            classify.assert_not_awaited()
            ethics.assert_not_awaited()
            await worker._process_batch([silence] * 15)
            await worker.flush()
            final, = [call.args[0] for call in publish.await_args_list if call.args[0].type == "transcript.final"]
            engine.enqueue(final, publish)
            await asyncio.wait_for(engine.queue.join(), 2)
            self.assertIn("ask not what your country can do for you", final.text.lower())
            reasoning.assert_not_awaited()
            for stage in (classify, ethics):
                stage.assert_awaited_once()
                turn = stage.await_args.args[0]
                self.assertEqual(turn.raw_text, final.text)
                self.assertEqual(turn.utterance_id.hex, final.event_id)
            response = publish.await_args.args[0]
            self.assertEqual(response.type, "reasoning")
            self.assertEqual(response.source_text, final.text)
            self.assertEqual(response.source_event_id, final.event_id)
        finally:
            await engine.close()

    async def test_two_microphones_share_one_whisper_model_and_own_separate_sources(self) -> None:
        manager = PipelineManager(Settings(_env_file=None), Mock())
        self.assertTrue(manager.claim_audio_source(1))
        self.assertFalse(manager.claim_audio_source(1))
        self.assertTrue(manager.claim_audio_source(2))
        mike1, mike2 = manager._workers.values()
        audio = np.ones(16_000, dtype=np.float32).tobytes()
        with patch(
            "backend.app.pipelines.whisper_pipeline.live_whisper.create_whisper_model",
        ) as create, patch(
            "backend.app.pipelines.whisper_pipeline.live_whisper.transcribe_audio",
            return_value=([], SimpleNamespace(duration_after_vad=0.0)),
        ):
            await asyncio.gather(mike1._pipeline.process(audio), mike2._pipeline.process(audio))
            create.assert_called_once()
        await manager.release_audio_source(1)
        self.assertTrue(manager.claim_audio_source(1))
        self.assertFalse(manager.claim_audio_source(2))

    async def test_reasoning_runs_after_final_without_blocking(self) -> None:
        settings = Settings(
            _env_file=None,
            groq_api_key="test-key",
            llm_timeout_sec=1,
        )
        pipeline = WhisperPipeline(1, settings)
        published: list[LiveEvent] = []

        async def publish(event: LiveEvent) -> None:
            published.append(event)

        pipeline.set_event_publisher(publish)

        def analyze(statement: str) -> str:
            time.sleep(0.05)
            return f"Analysis of {statement}"

        final = LiveEvent(
            type="transcript.final",
            mic_id=1,
            text="The sentence is complete.",
        )
        with patch(
            "backend.app.pipelines.whisper_pipeline.live_whisper.fact_check_statement",
            side_effect=analyze,
        ):
            started = time.monotonic()
            await pipeline.on_final(final)
            self.assertLess(time.monotonic() - started, 0.04)
            await asyncio.gather(*list(pipeline._analysis_tasks))

        self.assertEqual(len(published), 1)
        self.assertEqual(published[0].type, "reasoning")
        self.assertEqual(published[0].source_text, final.text)

    async def test_short_pause_revises_but_sustained_silence_finalizes_once(self) -> None:
        settings = Settings(
            _env_file=None,
            audio_sample_rate=16_000,
            streaming_window_sec=0.35,
            streaming_update_sec=0.2,
            sentence_silence_sec=0.8,
            speech_rms_threshold=0.01,
        )
        pipeline = FakeStreamingPipeline()
        published: list[LiveEvent] = []

        async def publish(event: LiveEvent) -> None:
            published.append(event)

        worker = PipelineWorker(1, pipeline, publish, settings)
        worker._is_speech = lambda _frame, samples: bool(samples.any())
        voice = np.full(int(16_000 * 0.4), 0.2, dtype=np.float32).tobytes()
        short_pause = np.zeros(int(16_000 * 0.4), dtype=np.float32).tobytes()
        sentence_pause = np.zeros(int(16_000 * 0.8), dtype=np.float32).tobytes()

        await worker._handle_chunk(voice)
        await worker._handle_chunk(short_pause)
        self.assertFalse(any(event.type == "transcript.final" for event in published))
        await worker._handle_chunk(voice)
        await worker._handle_chunk(sentence_pause)

        finals = [event for event in published if event.type == "transcript.final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0].text, "The person I am working with is stupid.")
        self.assertEqual(pipeline.analyzed, [finals[0].text])

    async def test_backlogged_audio_is_coalesced_into_one_latest_update(self) -> None:
        settings = Settings(
            _env_file=None,
            streaming_window_sec=0.35,
            streaming_update_sec=0.2,
            sentence_silence_sec=2.0,
            speech_rms_threshold=0.01,
        )
        pipeline = FakeStreamingPipeline()
        published: list[LiveEvent] = []

        async def publish(event: LiveEvent) -> None:
            published.append(event)

        worker = PipelineWorker(1, pipeline, publish, settings)
        worker._is_speech = lambda _frame, samples: bool(samples.any())
        chunk = np.full(int(16_000 * 0.1), 0.2, dtype=np.float32).tobytes()

        await worker._process_batch([chunk] * 20)

        self.assertEqual(pipeline.revision, 1)
        self.assertEqual(len(worker._buffer), len(chunk) * 20)
        self.assertEqual(
            [event.type for event in published], ["transcript.partial"]
        )

    async def test_final_update_failure_does_not_evaluate_stale_partial(self) -> None:
        settings = Settings(
            _env_file=None,
            streaming_window_sec=0.35,
            streaming_update_sec=0.2,
            sentence_silence_sec=0.8,
            speech_rms_threshold=0.01,
        )
        pipeline = FakeStreamingPipeline()
        published: list[LiveEvent] = []

        async def publish(event: LiveEvent) -> None:
            published.append(event)

        worker = PipelineWorker(1, pipeline, publish, settings)
        worker._is_speech = lambda _frame, samples: bool(samples.any())
        voice = np.full(int(16_000 * 0.4), 0.2, dtype=np.float32).tobytes()
        silence = np.zeros(int(16_000 * 0.8), dtype=np.float32).tobytes()
        await worker._handle_chunk(voice)
        pipeline.fail_next = True

        with self.assertLogs(
            "backend.app.pipelines.worker", level="ERROR"
        ):
            await worker._handle_chunk(silence)

        finals = [event for event in published if event.type == "transcript.final"]
        self.assertEqual(finals, [])
        self.assertEqual(pipeline.analyzed, [])
        self.assertEqual(worker._buffer, bytearray())

    async def test_disconnected_source_cannot_publish_in_flight_final(self) -> None:
        settings = Settings(_env_file=None, sentence_silence_sec=0.4)
        pipeline = WhisperPipeline(1, settings)
        pipeline._transcribe = lambda *_: [SimpleNamespace(text="Complete text.")]
        handler = Mock()
        pipeline.set_final_handler(handler)
        publish = AsyncMock()
        worker = PipelineWorker(1, pipeline, publish, settings)
        worker._is_speech = lambda _frame, samples: bool(samples.any())
        voice = np.full(3200, 0.2, dtype=np.float32).tobytes()
        silence = np.zeros(3200, dtype=np.float32).tobytes()

        decode_started = asyncio.Event()
        finish_decode = asyncio.Event()
        process_final = pipeline.process_final

        async def delayed_decode(audio):
            decode_started.set()
            await finish_decode.wait()
            return await process_final(audio)

        pipeline.process_final = delayed_decode
        worker.start()
        worker.launch()
        try:
            for chunk in [voice] * 6 + [silence] * 2:
                await worker.submit(chunk)
            await asyncio.wait_for(decode_started.wait(), 1)
            abort = asyncio.create_task(worker.abort())
            await asyncio.sleep(0)
            finish_decode.set()
            await asyncio.wait_for(abort, 1)
            self.assertEqual([call.args[0].type for call in publish.await_args_list],
                             ["transcript.discarded"])
            handler.assert_not_called()
        finally:
            finish_decode.set()
            await worker.shutdown()

    async def test_duration_limit_and_disconnect_discard_incomplete_speech(self) -> None:
        settings = Settings(_env_file=None, max_utterance_sec=0.8, streaming_window_sec=0.4)
        pipeline = FakeStreamingPipeline()
        publish = AsyncMock()
        worker = PipelineWorker(1, pipeline, publish, settings)
        worker._is_speech = lambda _frame, samples: bool(samples.any())
        voice = np.full(3200, 0.2, dtype=np.float32).tobytes()
        await worker._process_batch([voice] * 2)
        await worker._process_batch([voice] * 6)
        await worker.flush()
        await worker._process_batch([voice] * 2)
        await worker.abort()
        await worker.flush()
        self.assertEqual([call.args[0].type for call in publish.await_args_list],
                         ["transcript.partial", "transcript.partial"])
        self.assertEqual(pipeline.analyzed, [])



if __name__ == "__main__":
    unittest.main()
