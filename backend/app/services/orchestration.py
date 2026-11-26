"""Context -> classifier -> selected pipeline, outside audio capture tasks."""

import asyncio
import logging
import time
from collections import OrderedDict
from uuid import uuid4, UUID
from backend.app.core.system_log import log_output
from backend.app.schemas.discussion import ClassifyRequest, ClassifyResponse, utcnow
from backend.app.schemas.events import LiveEvent
from backend.app.services.panel_response import PanelistAgentIntegrator, retrieve_evidence

logger = logging.getLogger(__name__)


class OrchestrationEngine:
    def __init__(
        self, context, classifier, pipelines, persistence, settings, ethics=None,
        long_term=None, response_generator=None, integrator=None,
    ):
        self.ethics = ethics
        self.long_term = long_term
        self.response_generator = response_generator
        self.integrator = integrator or PanelistAgentIntegrator()
        self.context = context
        self.classifier = classifier
        self.pipelines = pipelines
        self.persistence = persistence
        self.settings = settings
        self.session_id = uuid4()
        self.queue = asyncio.Queue(maxsize=settings.orchestration_queue_size)
        self.task = None
        self._recent_utterances = OrderedDict()

    def start(self):
        self.task = asyncio.create_task(self._run(), name="discussion-orchestration")

    async def classify(self, turn):
        context, queued = self.context.receive(turn)
        context = await self.context.read(turn, context)
        classification = await self.classifier.classify(turn, context)
        queued = (
            self.persistence.submit(turn=turn, classification=classification) and queued
        )
        return (
            ClassifyResponse(
                session_id=turn.session_id,
                utterance_id=turn.utterance_id,
                classification=classification,
                persistence="queued" if queued else "unavailable",
            ),
            context,
        )

    def enqueue(self, event, publish):
        if event.type != "transcript.final":
            return
        utterance_id = UUID(event.event_id)
        if utterance_id in self._recent_utterances:
            return
        turn = ClassifyRequest(
            session_id=self.session_id,
            utterance_id=utterance_id,
            mic_id=event.mic_id,
            display_name=event.speaker,
            raw_text=event.text,
            started_at=event.timestamp,
            ended_at=utcnow(),
            stt_model=self.settings.whisper_model,
        )
        self._recent_utterances[utterance_id] = None
        if len(self._recent_utterances) > max(1024, self.queue.maxsize + 1):
            self._recent_utterances.popitem(last=False)
        logger.info("stage=analysis_queued mic_id=%s utterance_id=%s", turn.mic_id, utterance_id)
        # Save on context reception even if the agent queue is overloaded.
        context, _ = self.context.receive(turn)
        try:
            self.queue.put_nowait((turn, context, event, publish))
        except asyncio.QueueFull:
            logger.error(
                "Orchestration queue full; analysis skipped for %s", turn.utterance_id
            )

    async def _run(self):
        while True:
            turn, context, event, publish = await self.queue.get()
            try:
                short_term = {}
                context = await self.context.read(turn, context, trace=short_term)
                log_output(
                    logger, "short_term_memory_output", utterance_id=turn.utterance_id,
                    output={"count": len(context), **short_term},
                )
                started = time.perf_counter()
                classification = None
                intent_trace = {"status": "unavailable"}
                try:
                    classification = await self.classifier.classify(turn, context)
                except Exception as error:
                    if self.ethics is None:
                        raise
                    intent_trace["error"] = type(error).__name__
                    logger.warning(
                        "stage=intent_unavailable utterance_id=%s error_type=%s",
                        turn.utterance_id, type(error).__name__,
                    )
                if classification is not None:
                    intent_trace = {
                        "status": "classified",
                        "intent": classification.intent.value,
                        "confidence": getattr(classification, "confidence", None),
                        "model": getattr(classification, "model_version", None),
                        "latency_ms": getattr(classification, "latency_ms", None),
                    }
                    logger.info(
                        "stage=intent_classified mic_id=%s utterance_id=%s intent=%s",
                        turn.mic_id, turn.utterance_id, classification.intent.value,
                    )
                    self.persistence.submit(turn=turn, classification=classification)
                if self.ethics is not None:
                    await self._assess_live(
                        turn, context, intent_trace, short_term, event, publish, started
                    )
                    continue
                result = {
                    "id": uuid4(),
                    "pipeline": classification.intent.value,
                    "output": {},
                    "status": "completed",
                    "latency_ms": 0.0,
                }
                logger.info(
                    "stage=evaluation_started mic_id=%s utterance_id=%s intent=%s",
                    turn.mic_id, turn.utterance_id, classification.intent.value,
                )
                try:
                    result["output"] = await asyncio.wait_for(
                        self.pipelines[classification.intent].run(turn, context),
                        timeout=self.settings.llm_timeout_sec,
                    )
                except Exception as error:
                    result.update(
                        status="failed", output={"error": type(error).__name__}
                    )
                    logger.exception(
                        "Discussion pipeline failed for %s", turn.utterance_id
                    )
                result["latency_ms"] = (time.perf_counter() - started) * 1000
                self.persistence.submit(turn=turn, result=result)
                await publish(
                    LiveEvent(
                        type=(
                            "reasoning" if result["status"] == "completed" else "error"
                        ),
                        mic_id=turn.mic_id,
                        speaker=event.speaker,
                        text=result["output"].get("text", "Analysis unavailable"),
                        source_text=turn.raw_text,
                        source_event_id=event.event_id,
                    )
                )
                logger.info(
                    "stage=response_published mic_id=%s utterance_id=%s status=%s",
                    turn.mic_id, turn.utterance_id, result["status"],
                )
            except Exception:
                logger.exception(
                    "Live turn analysis failed for %s", turn.utterance_id
                )
                await publish(
                    LiveEvent(
                        type="error",
                        mic_id=turn.mic_id,
                        speaker=event.speaker,
                        text="Turn analysis unavailable. Transcription continues.",
                        source_text=turn.raw_text,
                        source_event_id=event.event_id,
                    )
                )
            finally:
                self.queue.task_done()

    async def _assess_live(self, turn, context, intent_trace, short_term, event, publish, started):
        long_term = []
        long_term_status = "not_configured"
        if self.long_term is not None:
            try:
                long_term = await asyncio.wait_for(
                    self.long_term.discussion_context(turn),
                    self.settings.memory_db_timeout_sec,
                )
                long_term_status = "loaded"
            except Exception as error:
                long_term_status = "unavailable"
                logger.warning(
                    "stage=long_term_unavailable utterance_id=%s error_type=%s",
                    turn.utterance_id, type(error).__name__,
                )
        log_output(
            logger, "long_term_memory_output", utterance_id=turn.utterance_id,
            status=long_term_status, output=long_term,
        )
        intent = intent_trace.get("intent")
        ethics_started = time.perf_counter()
        logger.info("stage=ethics_started mic_id=%s utterance_id=%s", turn.mic_id, turn.utterance_id)
        ethics_context = [
            {key: value for key, value in record.items() if key != "sources"} for record in long_term
        ]
        assessment, comment, commitment = await self.ethics.evaluate_live(turn, context, intent, ethics_context)
        ethics_latency = round((time.perf_counter() - ethics_started) * 1000, 2)
        routed = {}
        integrated = None
        participation = {}
        if self.response_generator is not None:
            comment, routed, integrated, participation = await self._generate_comment(
                turn, context, intent, long_term, assessment, comment
            )
        comment_status = (
            "published" if comment else "assessment_unavailable"
            if assessment["status"] == "unavailable" else assessment.get("comment_status", "skipped")
        )
        if participation:
            comment_status = participation["status"]
        trail = {
            "version": 1,
            "utterance_id": event.event_id,
            "session_id": str(turn.session_id),
            "transcription": {
                "status": "finalized",
                "mic_id": turn.mic_id,
                "model": turn.stt_model,
                "finalized_at": turn.ended_at.isoformat(),
                **(event.audio_trace or {}),
            },
            "short_term_memory": {"count": len(context), **short_term},
            "long_term_memory": {
                "status": long_term_status,
                "count": len(long_term),
                "records": [
                    {key: record[key] for key in ("kind", "utterance_id", "verification") if key in record}
                    for record in long_term
                ],
            },
            "intent_classifier": intent_trace,
            "ethical_evaluation": {
                "status": assessment["status"],
                "model": assessment.get("model"),
                "rubric_version": assessment.get("rubric_version"),
                "failure_reason": assessment.get("failure_reason"),
                "latency_ms": ethics_latency,
            },
            "comment": {
                "status": comment_status,
                "reason": participation.get("reason") or assessment.get("comment_reason"),
                "quote": comment.get("quote") if comment else None,
            },
            **({"response_generation": participation} if participation else {}),
            **({"panelist_reports": routed["findings"]} if routed.get("findings") else {}),
            "memory_promotion": {"speaker_commitment_detected": bool(commitment)},
        }
        if intent is not None:
            output = {"ethical_evaluation": assessment, "decision_trail": trail}
            if "evidence" in routed:
                output["evidence"] = routed["evidence"]
            if integrated and integrated["references"]:
                output["references"] = integrated["references"]
            if comment:
                output["text"] = comment["text"]
                output["important"] = True
            if commitment:
                output["speaker_commitment"] = commitment
            self.persistence.submit(turn=turn, result={
                "id": uuid4(),
                "pipeline": intent,
                "output": output,
                "status": "completed",
                "latency_ms": (time.perf_counter() - started) * 1000,
            })
        else:
            self.persistence.submit_assessment(turn, assessment, decision_trail=trail)
        await publish(
            LiveEvent(
                type="reasoning" if comment else "ethics.assessed",
                mic_id=turn.mic_id,
                speaker=event.speaker,
                text=comment["text"] if comment else "",
                ethical_evaluation=assessment,
                decision_trail=trail,
                source_text=turn.raw_text,
                source_event_id=event.event_id,
            )
        )
        logger.info(
            "stage=assessment_published mic_id=%s utterance_id=%s status=%s commented=%s",
            turn.mic_id, turn.utterance_id, assessment["status"], bool(comment),
        )

    async def _generate_comment(self, turn, context, intent, memory, assessment, intervention):
        routed = {}
        findings = None
        trace = {"status": "skipped", "route": intent, "findings": 0, "references": 0}
        question = intent == "question_query"
        fact = intent == "fact_claim"
        if not (question or fact or intervention):
            trace["status"] = (
                "assessment_unavailable" if assessment["status"] == "unavailable"
                else assessment.get("comment_status", "skipped")
            )
            return None, routed, findings, trace

        retrieved = retrieve_evidence(turn.raw_text, context, memory)
        pipeline = self.pipelines.get(intent)
        try:
            if pipeline is not None:
                args = (turn, context, retrieved) if question else (turn, context)
                routed = await asyncio.wait_for(pipeline.run(*args), self.settings.llm_timeout_sec)
        except Exception as error:
            trace["route_error"] = type(error).__name__
            logger.warning("stage=routed_findings_unavailable utterance_id=%s error_type=%s",
                           turn.utterance_id, type(error).__name__)

        findings = self.integrator.integrate(
            turn, context, intent, routed, assessment, intervention, memory, retrieved
        )
        trace["findings"] = len(findings["perspectives"]) + len(findings["ethical_findings"])
        trace["references"] = len(findings["references"])
        log_output(logger, "panel_findings_integrated", utterance_id=turn.utterance_id, output=trace.copy())
        verified_correction = fact and findings["fact_status"] == "false"
        if not (question or intervention or verified_correction):
            return None, routed, findings, trace
        trace["reason"] = assessment.get("comment_reason") or (
            "direct_question" if question else "verified_correction" if verified_correction else "ethical_intervention"
        )
        if not (findings["perspectives"] or findings["ethical_findings"] or findings["evidence"] or intervention):
            trace["status"] = "findings_unavailable"
            return None, routed, findings, trace
        if self.integrator.client is not None and len(findings["perspectives"]) > 1:
            try:
                findings["synthesis"] = await asyncio.wait_for(
                    self.integrator.synthesize(findings), self.settings.llm_timeout_sec
                )
                trace["synthesis"] = "completed" if findings["synthesis"] else "empty"
            except Exception as error:
                trace["synthesis"] = "unavailable"
                logger.warning("stage=panel_synthesis_unavailable utterance_id=%s error_type=%s",
                               turn.utterance_id, type(error).__name__)
        try:
            text = await asyncio.wait_for(
                self.response_generator.generate(findings), self.settings.llm_timeout_sec
            )
            if text:
                trace["status"] = "published"
                return {"text": text, "quote": (intervention or {}).get("quote")}, routed, findings, trace
            trace["status"] = "empty_response"
        except Exception as error:
            trace["status"] = "response_unavailable"
            trace["response_error"] = type(error).__name__
            logger.warning("stage=response_unavailable utterance_id=%s error_type=%s",
                           turn.utterance_id, type(error).__name__)
        text = self.response_generator.fallback(findings)
        if text:
            trace["status"] = "published"
            trace["fallback"] = True
            return {"text": text, "quote": (intervention or {}).get("quote")}, routed, findings, trace
        return None, routed, findings, trace

    async def close(self):
        if self.task:
            try:
                await asyncio.wait_for(
                    self.queue.join(), self.settings.persistence_shutdown_sec
                )
            except TimeoutError:
                logger.error(
                    "Orchestration shutdown timed out; %s turns remain",
                    self.queue.qsize(),
                )
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
