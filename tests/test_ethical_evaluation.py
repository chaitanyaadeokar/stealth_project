import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, BadRequestError, RateLimitError
from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.models import AuditLog, LongTermEthics, PipelineResult
from backend.app.pipelines.discussion import build_pipelines
from backend.app.repositories.long_term import LongTermMemoryRepository
from backend.app.schemas.discussion import ClassifyRequest, Intent
from backend.app.schemas.events import LiveEvent
from backend.app.services.ethical_evaluation import RUBRIC, EthicalEvaluationService, EvaluationOutput
from backend.app.services.ethical_scoring import SCORING, score_assessment
from backend.app.services.orchestration import OrchestrationEngine
from backend.app.services.panel_response import PanelistAgentIntegrator, ResponseGenerator, live_comment, response_payload
from backend.app.services.groq_client import GroqClient
from backend.app.services.context import ConversationContextManager
from backend.app.services.promotion import MemoryPromotionService
from tests.test_phase1 import prediction, storage


EVIDENCE = "There was no deception. There was no hoarding."


def test_integrator_retains_conflicting_verified_evidence_and_deduplicates_panel_findings():
    turn = ClassifyRequest(mic_id=1, raw_text="Grant appeals are prohibited.")
    sources = [
        {"kind": "claim", "text": turn.raw_text, "verification": status, "sources": [
            {"url": f"https://example.org/{status}", "verified": True},
        ]}
        for status in ("true", "false")
    ]
    integrated = PanelistAgentIntegrator().integrate(
        turn, [], Intent.FACT_CLAIM,
        {"findings": {"technical": "Check the policy.", "economic": "Check the policy."}},
        {}, None, sources, sources,
    )
    assert integrated["fact_status"] == "uncertain"
    assert integrated["conflicting_claims"] == ["grant appeals are prohibited"]
    assert [record["verification"] for record in integrated["evidence"]] == ["true", "false"]
    assert [source["id"] for source in integrated["references"]] == [1, 2]
    assert integrated["perspectives"] == [
        {"agents": ["technical", "economic"], "finding": "Check the policy."},
    ]


def test_provider_payload_bounds_large_multilingual_context_and_findings():
    large = "公共政策" * 5000
    turn = ClassifyRequest(mic_id=1, raw_text=large[:2000])
    findings = PanelistAgentIntegrator().integrate(
        turn, [{"text": large}] * 16, Intent.OPINION_DEBATE,
        {"findings": {"technical": large, "economic": large + " economics"}},
        {}, None, [], [],
    )
    payload = response_payload(findings)
    assert len(payload.encode("utf-8")) <= 6500
    assert [item["agents"] for item in json.loads(payload)["perspectives"]] == [["technical"], ["economic"]]
    assert findings["perspectives"][0]["finding"] == large


def test_live_comment_removes_report_headings_and_caps_complete_prose():
    main = "The panel should retain a meaningful way to appeal."
    block = " ".join(f"Trade-off {index} changes the review process." for index in range(60))
    result = live_comment(f"## Executive Summary\n{main}\n\n{main}\n\n{block}")
    assert result.count(main) == 1
    assert "Executive Summary" not in result
    assert len(result.split()) <= 250
    assert result.endswith(".")


@pytest.mark.asyncio
async def test_live_ethics_retries_invalid_output_once_before_scoring():
    valid = model_client(live_findings())
    response = valid.chat.completions.create.return_value
    invalid = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    valid.chat.completions.create.side_effect = [invalid, response]
    service = EthicalEvaluationService(valid, Settings(_env_file=None))
    turn = ClassifyRequest(mic_id=1, raw_text=EVIDENCE)
    assessment, _, _ = await service.evaluate_live(turn, [], Intent.FACT_CLAIM, [])
    assert assessment["status"] == "completed"
    assert assessment["score_status"] != "evaluation_unavailable"
    assert valid.chat.completions.create.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("intent, approved, expected_type, response_error", [
    (Intent.QUESTION_QUERY, False, "reasoning", None),
    (Intent.FACT_CLAIM, False, "reasoning", None),
    (Intent.OPINION_DEBATE, True, "reasoning", None),
    (Intent.OPINION_DEBATE, False, "ethics.assessed", None),
    (Intent.QUESTION_QUERY, False, "reasoning", 429),
    (Intent.FACT_CLAIM, False, "reasoning", 429),
    (Intent.OPINION_DEBATE, True, "reasoning", 413),
])
async def test_live_panel_findings_reach_the_comment_for_the_final_turn(intent, approved, expected_type, response_error):
    context = [{"text": "We agreed that rejected grant applications could be appealed."}]
    utterance = {
        Intent.QUESTION_QUERY: "How would grant appeals work?",
        Intent.FACT_CLAIM: "Grant appeals are prohibited.",
        Intent.OPINION_DEBATE: "We should remove grant appeals.",
    }[intent]
    source_url = "https://example.org/grant-policy"
    upstream = []

    async def complete(**request):
        system, message = request["messages"]
        payload = json.loads(message["content"])
        upstream.append(payload)
        if "Integrate upstream" in system["content"]:
            assert payload["perspectives"]
            assert payload["context"] == context
            if intent == Intent.OPINION_DEBATE:
                assert [entry["agents"] for entry in payload["perspectives"]] == [["technical"], ["economic"]]
                assert payload["ethical_findings"][0]["supporting_quotes"] == [utterance]
            text = "Separate appeal access from expected administrative cost."
        elif "final comment" in system["content"]:
            if intent == Intent.OPINION_DEBATE:
                assert payload["synthesis"] == "Separate appeal access from expected administrative cost."
            else:
                assert "synthesis" not in payload
            assert payload["references"] == [{"id": 1}]
            assert payload["intent"] == intent
            if intent == Intent.FACT_CLAIM:
                assert payload["fact_status"] == "false"
            if response_error:
                error = RateLimitError if response_error == 429 else APIStatusError
                raise error("provider refused response", response=httpx.Response(
                    response_error, request=httpx.Request("POST", "https://example.org/chat")
                ), body=None)
            text = (
                "### Grant appeals\n\nAn independent reviewer can reconsider a rejected grant. "
                "[[source:1]]\n\n- Keep the original review separate from the appeal. "
                "[[source:999]] [fake](https://example.org/fake)"
            )
        else:
            if intent == Intent.QUESTION_QUERY:
                assert payload["retrieved_evidence"][0]["sources"][0]["url"] == source_url
            text = system["content"].split(".")[0] + ". Independent review can reduce bias."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    settings = Settings(_env_file=None)
    pipelines = build_pipelines(client, settings)
    fact = AsyncMock(return_value={"text": "Model-only fact-check", "evidence": {
        "claim": utterance, "fact_status": "uncertain", "sources": [], "verification": "model_only",
    }})
    pipelines[Intent.FACT_CLAIM].run = fact
    assessment = {
        "status": "completed", "summary": "Ethical evidence considered.", "ethical_score": None,
        "comment_status": "approved" if approved else "skipped",
        "dimensions": {"soul": {"positive": {
            "status": "mixed", "rationale": "Removing review affects procedural fairness.",
            "supporting_quotes": [utterance],
        }}},
    }
    memory = [{
        "kind": "claim", "text": "Grant appeals are prohibited.", "verification": "false",
        "utterance_id": str(uuid4()), "sources": [
            {"url": source_url, "verified": True},
            {"url": "https://example.org/unverified", "verified": False},
        ],
    }]
    persistence = SimpleNamespace(submit=Mock(return_value=True))
    engine = OrchestrationEngine(
        SimpleNamespace(receive=Mock(return_value=(context, True)), read=AsyncMock(return_value=context)),
        SimpleNamespace(classify=AsyncMock(return_value=SimpleNamespace(intent=intent))),
        pipelines, persistence, settings,
        ethics=SimpleNamespace(evaluate_live=AsyncMock(return_value=(
            assessment, {"text": "This changes procedural fairness.", "quote": utterance} if approved else None, None,
        ))),
        long_term=SimpleNamespace(discussion_context=AsyncMock(return_value=memory)),
        integrator=PanelistAgentIntegrator(client, settings.groq_model),
        response_generator=ResponseGenerator(client, settings),
    )
    event = LiveEvent(type="transcript.final", mic_id=1, text=utterance)
    publish = AsyncMock()
    engine.start()
    try:
        engine.enqueue(event, publish)
        engine.enqueue(event, publish)
        await asyncio.wait_for(engine.queue.join(), 2)
    finally:
        await engine.close()

    publish.assert_awaited_once()
    comment = publish.await_args.args[0]
    assert comment.type == expected_type
    assert comment.source_event_id == event.event_id == comment.decision_trail["utterance_id"]
    assert comment.ethical_evaluation == assessment
    output = persistence.submit.call_args.kwargs["result"]["output"]
    if expected_type == "reasoning":
        if response_error:
            assert comment.decision_trail["response_generation"]["fallback"] is True
            expected = {
                Intent.FACT_CLAIM: "verified evidence contradicts",
                Intent.QUESTION_QUERY: "Independent review can reduce bias",
                Intent.OPINION_DEBATE: "This changes procedural fairness.",
            }[intent]
            assert expected in comment.text
            if intent == Intent.FACT_CLAIM:
                assert source_url in comment.text
        else:
            assert comment.text.startswith("An independent reviewer can reconsider a rejected grant.")
            assert source_url in comment.text
        assert "999" not in comment.text
        assert "example.org/fake" not in comment.text
        assert output["references"] == [{"id": 1, "url": source_url}]
        assert output["text"] == comment.text
        if intent == Intent.OPINION_DEBATE:
            assert set(comment.decision_trail["panelist_reports"]) == {"technical", "economic"}
            for report in comment.decision_trail["panelist_reports"].values():
                assert report not in comment.text
    else:
        assert comment.text == ""
        assert not upstream
    assert fact.await_count == (1 if intent == Intent.FACT_CLAIM else 0)


def mock_findings():
    return {
        "status": "completed",
        "summary": "Assessment ready.",
        "dimensions": {
            group: {
                criterion: {
                    "status": {"positive": "signal_present", "negative": "no_signal"}.get(
                        criterion, "alignment"
                    ),
                    "rationale": "Mock finding for this lens.",
                    "supporting_quotes": {
                        "soul": ["There was no deception."],
                        "materialism": ["There was no hoarding."],
                    }.get(group, []) if criterion == "negative" else ["There was no deception.", "Public park"],
                }
                for criterion in criteria
            }
            for group, criteria in RUBRIC.items()
        },
    }


def score(payload):
    return score_assessment(EvaluationOutput.model_validate(payload), RUBRIC)


def test_full_alignment():
    result = score(mock_findings())
    assert result["ethical_score"] == result["evidence_coverage"] == 100
    assert result["score_status"] == "calculated"
    assert result["partial_score"] is None
    assert result["score_version"] == "2.0"
    assert {group: row["weight"] for group, row in result["score_breakdown"].items()} == SCORING["weights"]


def test_present_negative_signals_reduce_score():
    payload = mock_findings()
    for group in ("soul", "materialism"):
        payload["dimensions"][group]["negative"]["status"] = "signal_present"
    result = score(payload)
    assert result["ethical_score"] == 80
    assert result["score_breakdown"]["soul"]["criteria"]["negative"]["normalized_value"] == 0


def test_mixed_findings_and_weighted_score(monkeypatch):
    payload = mock_findings()
    payload["dimensions"]["soul"]["negative"]["status"] = "mixed"
    payload["dimensions"]["materialism"]["positive"]["status"] = "conflict"
    payload["dimensions"]["passionit"]["asset_accountability"]["status"] = "mixed"
    payload["dimensions"]["frameworks"]["Sanatan"]["status"] = "conflict"
    payload["dimensions"]["frameworks"]["Islam"]["status"] = "not_applicable"
    result = score(payload)
    assert result["ethical_score"] == 76.63
    groups = result["score_breakdown"]
    assert [row["score"] for row in groups.values()] == pytest.approx([75, 50, 87.5, 1100 / 13])
    assert groups["frameworks"]["criteria"]["Islam"]["exclusion_reason"] == "not_applicable"
    assert groups["frameworks"]["criteria"]["Sanatan"]["normalized_value"] == 0
    assert result["evidence_coverage"] == pytest.approx(100 * (0.70 + 0.30 * 12 / 13))
    monkeypatch.setitem(SCORING, "weights", dict.fromkeys(RUBRIC, 0.25))
    assert score(payload)["ethical_score"] == 74.28


@pytest.mark.parametrize("quotes", [[], ["Public park"], ["There was deception."]])
def test_negative_absence_requires_explicit_evidence(quotes):
    payload = mock_findings()
    finding = payload["dimensions"]["soul"]["negative"]
    finding["supporting_quotes"] = quotes
    result = score(payload)
    assert result["score_breakdown"]["soul"]["criteria"]["negative"] == {
        "normalized_value": None, "exclusion_reason": "signal_absence_not_evidenced"
    }
    finding["status"] = "alignment"
    assert score(payload)["score_breakdown"]["soul"]["criteria"]["negative"]["normalized_value"] is None


def test_coverage_gates_are_independent(monkeypatch):
    payload = mock_findings()
    for finding in payload["dimensions"]["soul"].values():
        finding["status"] = "insufficient_information"
    result = score(payload)
    assert result["scoring_notes"] == ["soul_below_minimum_coverage"]
    assert result["score_status"] == "insufficient_evidence_coverage"
    assert result["ethical_score"] is result["score_breakdown"]["soul"]["score"] is None

    payload = mock_findings()
    for criteria in payload["dimensions"].values():
        for finding in list(criteria.values())[:len(criteria) // 2]:
            finding["status"] = "insufficient_information"
    result = score(payload)
    assert result["scoring_notes"] == ["overall_below_minimum_coverage"]
    assert result["ethical_score"] is None
    monkeypatch.setitem(SCORING, "minimum_overall_coverage", 0.50)
    assert score(payload)["ethical_score"] == 51.15


def test_low_coverage_has_separate_weighted_partial_score_for_quote_backed_findings():
    payload = mock_findings()
    for group in payload["dimensions"].values():
        for finding in group.values():
            finding.update(status="insufficient_information", supporting_quotes=[])
    payload["dimensions"]["soul"]["positive"].update(
        status="signal_present", supporting_quotes=["We told the truth."]
    )
    payload["dimensions"]["passionit"]["asset_accountability"].update(
        status="conflict", supporting_quotes=["No one was assigned custody."]
    )
    payload["dimensions"]["frameworks"]["Sanatan"]["status"] = "alignment"
    result = score(payload)
    assert result["ethical_score"] is None
    assert result["score_status"] == "insufficient_evidence_coverage"
    assert result["partial_score"] == {
        "value": 10.0,
        "evidence_coverage": 17.5,
        "assessed_criteria": 2,
    }


@pytest.mark.asyncio
async def test_invented_quotes_cannot_create_a_partial_score():
    payload = mock_findings()
    payload["status"] = "insufficient_information"
    for group in payload["dimensions"].values():
        for finding in group.values():
            finding["supporting_quotes"] = ["Invented evidence."]
    service = EthicalEvaluationService(model_client(payload), Settings(_env_file=None))
    turn = SimpleNamespace(raw_text="The meeting starts at three.", utterance_id="turn")
    result = await service.evaluate(turn, [], Intent.FACT_CLAIM, {})
    assert result["ethical_score"] is None
    assert result["partial_score"] is None


def live_findings(payload=None, *, comment=None, commitment=None):
    payload = mock_findings() if payload is None else payload
    empty = {"text": "", "quote": ""}
    return {
        **payload,
        "comment": comment or empty,
        "commitment": commitment or empty,
    }


def model_client(payload):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", list(Intent))
async def test_live_assessment_is_saved_and_delivered_for_all_intents(intent):
    findings = {
        group: {
            key: {
                "status": "insufficient_information",
                "rationale": "More context needed.",
                "supporting_quotes": ["Public park", "Invented quote"],
            }
            for key in criteria
        }
        for group, criteria in RUBRIC.items()
    }
    client = model_client(
        live_findings({"status": "completed", "summary": "Assessment ready.", "dimensions": findings})
    )
    settings = Settings(_env_file=None)
    context = SimpleNamespace(receive=Mock(return_value=([], True)), read=AsyncMock(return_value=[]))
    persistence = SimpleNamespace(submit=Mock(return_value=True))
    engine = OrchestrationEngine(
        context,
        SimpleNamespace(classify=AsyncMock(return_value=SimpleNamespace(intent=intent))),
        {intent: SimpleNamespace(run=AsyncMock(return_value={"text": "Discussion response"}))},
        persistence,
        settings,
        ethics=EthicalEvaluationService(client, settings),
    )
    publish = AsyncMock()
    event = LiveEvent(type="transcript.final", mic_id=1, text="Public park")
    engine.start()
    try:
        engine.enqueue(event, publish)
        await asyncio.wait_for(engine.queue.join(), 1)
    finally:
        await engine.close()

    published = publish.await_args.args[0]
    stored = persistence.submit.call_args.kwargs["result"]["output"]["ethical_evaluation"]
    assert published.source_event_id == event.event_id
    assert published.type == "ethics.assessed"
    assert published.text == ""
    engine.pipelines[intent].run.assert_not_called()
    assert published.ethical_evaluation == stored
    trail = published.decision_trail
    assert trail["utterance_id"] == event.event_id
    assert trail["intent_classifier"]["intent"] == intent.value
    assert trail["comment"]["status"] == "skipped"
    assert persistence.submit.call_args.kwargs["result"]["output"]["decision_trail"] == trail
    assert stored["dimensions"].keys() == RUBRIC.keys()
    assert stored["dimensions"]["soul"]["positive"]["supporting_quotes"] == ["Public park"]
    assert stored["ethical_score"] is None
    assert stored["score_status"] == "insufficient_evidence_coverage"


@pytest.mark.asyncio
async def test_live_comment_uses_both_memories_and_requires_a_real_quote():
    turn = SimpleNamespace(raw_text="Cancel the audit.", utterance_id="turn")
    recent = [{"mic_id": 2, "text": "We need to protect the public budget."}]
    long_term = [{"kind": "speaker_commitment", "text": "Publish an independent audit."}]
    grounded = {"text": "This reverses the earlier oversight commitment.", "quote": "Cancel the audit."}
    client = model_client(live_findings(comment=grounded))
    service = EthicalEvaluationService(client, Settings(_env_file=None))

    score, comment, commitment = await service.evaluate_live(turn, recent, "opinion_debate", long_term)
    assert score["status"] == "completed"
    assert comment == grounded
    assert commitment is None
    options = client.chat.completions.create.await_args.kwargs
    prompt_data = json.loads(options["messages"][1]["content"])
    assert prompt_data["context"] == recent
    assert prompt_data["long_term_memory"] == long_term
    assert prompt_data["utterance"] == turn.raw_text

    bad = {"text": "Unfounded response.", "quote": "A phrase never spoken."}
    client = model_client(live_findings(comment=bad, commitment=bad))
    score, comment, commitment = await EthicalEvaluationService(
        client, Settings(_env_file=None)
    ).evaluate_live(turn, recent, None, long_term)
    assert score["status"] == "completed"
    assert comment is commitment is None


@pytest.mark.asyncio
async def test_missing_intent_does_not_block_scoring_or_publish_comment_placeholder():
    settings = Settings(_env_file=None)
    client = model_client(live_findings())
    engine = OrchestrationEngine(
        SimpleNamespace(receive=Mock(return_value=([], True)), read=AsyncMock(return_value=[])),
        SimpleNamespace(classify=AsyncMock(side_effect=TimeoutError)),
        {},
        SimpleNamespace(submit=Mock(), submit_assessment=Mock()),
        settings,
        ethics=EthicalEvaluationService(client, settings),
        long_term=SimpleNamespace(discussion_context=AsyncMock(side_effect=TimeoutError)),
    )
    publish = AsyncMock()
    event = LiveEvent(type="transcript.final", mic_id=1, text=EVIDENCE)
    engine.start()
    try:
        engine.enqueue(event, publish)
        await asyncio.wait_for(engine.queue.join(), 1)
    finally:
        await engine.close()
    published = publish.await_args.args[0]
    assert published.type == "ethics.assessed"
    assert published.ethical_evaluation["status"] == "completed"
    assert published.source_event_id == event.event_id
    engine.persistence.submit_assessment.assert_called_once()
    assert engine.persistence.submit_assessment.call_args.args[1] == published.ethical_evaluation


@pytest.mark.asyncio
async def test_incomplete_model_output_returns_unavailable():
    payload = mock_findings()
    del payload["dimensions"]["soul"]["negative"]
    service = EthicalEvaluationService(
        model_client(payload),
        Settings(_env_file=None),
    )
    turn = SimpleNamespace(raw_text="Public park", utterance_id="turn")
    assessment = await service.evaluate(turn, [], Intent.QUESTION_QUERY, {})
    assert assessment["status"] == "unavailable"
    assert assessment["failure_reason"] == "invalid_output"
    assert assessment["dimensions"] == {}
    assert assessment["ethical_score"] is None


@pytest.mark.asyncio
async def test_timeout_returns_unavailable():
    client = model_client(mock_findings())
    client.chat.completions.create.side_effect = TimeoutError
    turn = SimpleNamespace(raw_text=EVIDENCE, utterance_id="turn")
    result = await EthicalEvaluationService(client, Settings(_env_file=None)).evaluate(
        turn, [], Intent.QUESTION_QUERY, {}
    )
    assert result["score_status"] == "evaluation_unavailable"
    assert result["failure_reason"] == "timeout"
    assert result["ethical_score"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "custom-model"])
async def test_evaluation_requests_supported_response_format(model):
    client = model_client(mock_findings())
    settings = Settings(_env_file=None, ethics_model=model)
    turn = SimpleNamespace(raw_text=EVIDENCE, utterance_id="turn")
    result = await EthicalEvaluationService(client, settings).evaluate(
        turn, [], Intent.QUESTION_QUERY, {}
    )
    assert result["status"] == "completed"
    response_format = client.chat.completions.create.await_args.kwargs["response_format"]
    if model == "custom-model":
        assert response_format == {"type": "json_object"}
        return
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["required"] == ["status", "summary", "dimensions"]
    dimensions = schema["properties"]["dimensions"]
    assert dimensions["required"] == list(RUBRIC)
    for group, definition in dimensions["properties"].items():
        assert definition["required"] == list(RUBRIC[group])
        assert definition["additionalProperties"] is False
        for finding in definition["properties"].values():
            assert finding["required"] == ["status", "rationale", "supporting_quotes"]
            assert finding["additionalProperties"] is False


@pytest.mark.asyncio
async def test_provider_failures_are_distinct_and_do_not_log_sensitive_payload(caplog):
    request = httpx.Request("POST", "https://example.invalid")
    client = model_client(mock_findings())
    client.chat.completions.create.side_effect = [
        APIConnectionError(request=request),
        RateLimitError("private provider body", response=httpx.Response(429, request=request), body=None),
    ]
    service = EthicalEvaluationService(client, Settings(_env_file=None))
    turn = SimpleNamespace(raw_text="private transcript", utterance_id="turn")
    for reason in ("connection_error", "rate_limit"):
        result = await service.evaluate(turn, [], Intent.QUESTION_QUERY, {})
        assert result["status"] == "unavailable"
        assert result["failure_reason"] == reason
        assert result["ethical_score"] is None
        assert f"reason={reason}" in caplog.text
    assert "private provider body" not in caplog.text
    assert "private transcript" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 429])
async def test_recoverable_provider_error_retries_once_and_returns_grounded_comment(status):
    request = httpx.Request("POST", "https://example.invalid")
    turn = SimpleNamespace(raw_text="Cancel the audit.", utterance_id="turn")
    comment = {"text": "This reverses the oversight commitment.", "quote": turn.raw_text}
    client = model_client(live_findings(comment=comment))
    create = client.chat.completions.create
    if status == 400:
        error = BadRequestError("schema error", response=httpx.Response(400, request=request),
                                body={"code": "json_validate_failed"})
    else:
        error = RateLimitError("rate limit", response=httpx.Response(
            429, request=request, headers={"retry-after": "0"}
        ), body=None)
    create.side_effect = [error, create.return_value]

    assessment, published, _ = await EthicalEvaluationService(client, Settings(_env_file=None)).evaluate_live(
        turn, [], None, []
    )
    assert assessment["status"] == "completed"
    assert published == comment
    assert create.await_count == 2
    formats = [call.kwargs["response_format"]["type"] for call in create.await_args_list]
    assert formats == ["json_schema", "json_object" if status == 400 else "json_schema"]


@pytest.mark.asyncio
async def test_retry_does_not_block_queue_for_long_rate_limit():
    client = model_client(live_findings())
    request = httpx.Request("POST", "https://example.invalid")
    client.chat.completions.create.side_effect = RateLimitError(
        "rate limit", response=httpx.Response(429, request=request, headers={"retry-after": "30"}), body=None
    )
    turn = SimpleNamespace(raw_text="Cancel the audit.", utterance_id="turn")
    assessment, comment, _ = await EthicalEvaluationService(client, Settings(_env_file=None)).evaluate_live(
        turn, [], None, []
    )
    assert assessment["failure_reason"] == "rate_limit"
    assert comment is None
    client.chat.completions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_invented_absence_quote_does_not_count_as_evidence():
    client = model_client(mock_findings())
    turn = SimpleNamespace(raw_text="Public park", utterance_id="turn")
    result = await EthicalEvaluationService(client, Settings(_env_file=None)).evaluate(
        turn, [], Intent.QUESTION_QUERY, {}
    )
    assert result["evidence_coverage"] == 80
    assert result["score_breakdown"]["soul"]["assessed_criteria"] == 1
    assert result["dimensions"]["soul"]["negative"]["supporting_quotes"] == []
    client.chat.completions.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_memory_writes_score_and_assessment_together():
    payload = mock_findings()
    payload["dimensions"]["frameworks"]["Sanatan"]["status"] = "mixed"
    assessment = {**payload, **score(payload)}
    db = SimpleNamespace(execute=AsyncMock())
    await LongTermMemoryRepository(None).add_ethics(db, uuid4(), assessment)
    assert db.execute.await_count == 2
    for call in db.execute.await_args_list:
        values = call.args[0].compile().params
        assert values["ethical_score"] == Decimal("98.85")
        assert values["dimensions"] == assessment


@pytest.mark.asyncio
async def test_score_matches_live_event_pipeline_result_audit_and_memory(storage):
    classification = prediction()
    intent = classification.intent
    engine = OrchestrationEngine(
        SimpleNamespace(receive=Mock(return_value=([], True)), read=AsyncMock(return_value=[])),
        SimpleNamespace(classify=AsyncMock(return_value=classification)),
        {intent: SimpleNamespace(run=AsyncMock(return_value={"text": "Response", "important": True}))},
        persistence := SimpleNamespace(submit=Mock(return_value=True)),
        storage.settings,
        ethics=EthicalEvaluationService(model_client(live_findings()), storage.settings),
    )
    publish = AsyncMock()
    engine.start()
    try:
        engine.enqueue(LiveEvent(type="transcript.final", mic_id=1, text=EVIDENCE), publish)
        await asyncio.wait_for(engine.queue.join(), 1)
    finally:
        await engine.close()

    submitted = next(call.kwargs for call in persistence.submit.call_args_list if "result" in call.kwargs)
    turn, result = submitted["turn"], submitted["result"]
    live = publish.await_args.args[0].model_dump(mode="json")["ethical_evaluation"]
    assert live["ethical_score"] == 100
    await storage._write((turn, classification, result, None))
    repository = LongTermMemoryRepository(storage.repository.database)
    await MemoryPromotionService(repository, storage.settings).promote_result(result["id"])
    async with repository.database.session_factory() as db:
        saved = await db.get(PipelineResult, result["id"])
        audit = await db.scalar(select(AuditLog).where(
            AuditLog.session_id == turn.session_id, AuditLog.event_type == "ethics_evaluated"
        ))
        assert saved.output["ethical_evaluation"] == audit.payload["assessment"] == live
        assert saved.output["decision_trail"] == audit.payload["decision_trail"] == publish.await_args.args[0].decision_trail
        assert audit.payload["decision_trail"]["intent_classifier"]["confidence"] == classification.confidence
    _, _, ethics = await repository.by_session(turn.session_id)
    assert ethics[0].ethical_score == live["ethical_score"]
    assert ethics[0].dimensions == live


@pytest.mark.asyncio
async def test_recent_context_retains_previous_turn_while_cache_lags():
    settings = Settings(_env_file=None)
    memory = SimpleNamespace(window=AsyncMock(return_value=[]))
    context = ConversationContextManager(SimpleNamespace(submit=Mock(return_value=True)), settings, memory)
    first = ClassifyRequest(mic_id=2, raw_text="Prior turn still queued.")
    second = ClassifyRequest(session_id=first.session_id, mic_id=1, raw_text="Current turn.")
    context.receive(first)
    snapshot, _ = context.receive(second)
    assert await context.read(second, snapshot) == [{"mic_id": 2, "text": first.raw_text}]


@pytest.mark.asyncio
async def test_quiet_commitment_is_promoted_and_only_earlier_session_memory_is_loaded(storage):
    service = MemoryPromotionService(
        LongTermMemoryRepository(storage.repository.database), storage.settings
    )
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    first = ClassifyRequest(mic_id=1, raw_text="We will audit it.", started_at=start)
    current = ClassifyRequest(
        session_id=first.session_id, mic_id=2, raw_text="Cancel the audit.",
        started_at=start + timedelta(seconds=1),
    )
    future = ClassifyRequest(
        session_id=first.session_id, mic_id=2, raw_text="Decide tomorrow.",
        started_at=start + timedelta(seconds=2),
    )
    foreign = ClassifyRequest(mic_id=1, raw_text="Other session.", started_at=start)

    for turn in (first, future, foreign, current):
        result = {
            "id": uuid4(),
            "pipeline": "opinion_debate",
            "output": {"speaker_commitment": {"text": turn.raw_text, "quote": turn.raw_text}},
            "status": "completed",
            "latency_ms": 1,
        }
        await storage._write((turn, None, result, None))
        await service.promote_result(result["id"])

    assert await service.discussion_context(current) == [
        {"kind": "speaker_commitment", "text": first.raw_text, "utterance_id": str(first.utterance_id)}
    ]


@pytest.mark.asyncio
async def test_unclassified_assessment_is_persisted_and_audited_once(storage):
    turn = ClassifyRequest(mic_id=2, raw_text="Assessment with no intent label.")
    assessment = {"status": "completed", "ethical_score": 64.2}
    trail = {"intent_classifier": {"status": "unavailable"}}
    storage.submit_assessment(turn, assessment, decision_trail=trail)
    storage.submit_assessment(turn, assessment, decision_trail=trail)
    await asyncio.wait_for(storage.queue.join(), 10)
    assert storage.failed_jobs == 0
    async with storage.repository.database.session_factory() as db:
        row = await db.scalar(select(LongTermEthics).where(LongTermEthics.utterance_id == turn.utterance_id))
        events = (await db.scalars(select(AuditLog).where(AuditLog.session_id == turn.session_id))).all()
    assert row.dimensions == assessment
    assert row.ethical_score == Decimal("64.2")
    assert len(events) == 1 and events[0].event_type == "ethics_evaluated"
    assert events[0].payload["decision_trail"] == trail


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_status", [200, 400, 429])
async def test_shared_groq_client_uses_secondary_key_only_after_rate_limit(primary_status):
    request = httpx.Request("POST", "https://example.invalid")
    primary = model_client(live_findings())
    fallback = model_client(live_findings())
    primary.close = AsyncMock()
    fallback.close = AsyncMock()
    if primary_status != 200:
        error_type = RateLimitError if primary_status == 429 else BadRequestError
        primary.chat.completions.create.side_effect = error_type(
            "provider error", response=httpx.Response(primary_status, request=request), body=None
        )
    settings = Settings(_env_file=None, groq_api_key="test-primary", groq_fallback_api_key="test-secondary")
    with patch("backend.app.services.groq_client.AsyncOpenAI", side_effect=[primary, fallback]) as create:
        client = GroqClient(settings)
    assert [call.kwargs["api_key"] for call in create.call_args_list] == ["test-primary", "test-secondary"]
    call = {"model": "model", "messages": [{"role": "user", "content": "Synthetic input"}]}
    if primary_status == 400:
        with pytest.raises(BadRequestError):
            await client.chat.completions.create(**call)
    else:
        expected = fallback if primary_status == 429 else primary
        assert await client.chat.completions.create(**call) is expected.chat.completions.create.return_value
    primary.chat.completions.create.assert_awaited_once_with(**call)
    if primary_status == 429:
        fallback.chat.completions.create.assert_awaited_once_with(**call)
    else:
        fallback.chat.completions.create.assert_not_awaited()
    await client.close()
    primary.close.assert_awaited_once()
    fallback.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_hugging_face_handles_groq_rate_limit_and_preserves_schema():
    clients = [model_client(live_findings()) for _ in range(3)]
    for provider in clients[:2]:
        provider.chat.completions.create.side_effect = RateLimitError(
            "Groq rate limit", response=httpx.Response(
                429, request=httpx.Request("POST", "https://example.invalid")
            ), body=None,
        )
    settings = Settings(_env_file=None, groq_api_key="primary", groq_fallback_api_key="secondary",
                        hf_token="test-token", hf_fallback_model="test/model")
    with patch("backend.app.services.groq_client.AsyncOpenAI", side_effect=clients) as factory:
        client = GroqClient(settings)
    client.minimum_request_interval = 0
    schema = {"type": "json_schema", "json_schema": {"name": "ethics", "schema": {"type": "object"}}}
    result = await client.chat.completions.create(
        model="groq-model", max_completion_tokens=800, response_format=schema, messages=[]
    )
    assert result is clients[2].chat.completions.create.return_value
    assert factory.call_args.kwargs["base_url"] == "https://router.huggingface.co/v1"
    clients[2].chat.completions.create.assert_awaited_once_with(
        model="test/model", max_tokens=800, response_format=schema, messages=[]
    )


@pytest.mark.asyncio
async def test_shared_groq_scheduler_serializes_calls_and_respects_long_cooldown():
    provider = model_client(live_findings())
    response = provider.chat.completions.create.return_value
    active = 0
    maximum = 0

    async def completion(**request):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        if request["model"] == "limited":
            raise RateLimitError("quota exhausted", response=httpx.Response(
                429, request=httpx.Request("POST", "https://example.invalid"),
                headers={"retry-after": "45"},
            ), body=None)
        return response

    provider.chat.completions.create.side_effect = completion
    with patch("backend.app.services.groq_client.AsyncOpenAI", return_value=provider):
        client = GroqClient(Settings(_env_file=None, groq_api_key="test", groq_fallback_api_key=None))
    client.minimum_request_interval = 0
    await asyncio.gather(*(client.chat.completions.create(model="available") for _ in range(3)))
    assert maximum == 1
    for _ in range(2):
        with pytest.raises(RateLimitError):
            await asyncio.wait_for(client.chat.completions.create(model="limited"), 0.2)
    assert provider.chat.completions.create.await_count == 4


@pytest.mark.asyncio
async def test_shared_groq_scheduler_retries_a_short_rate_limit():
    provider = model_client(live_findings())
    response = provider.chat.completions.create.return_value
    provider.chat.completions.create.side_effect = [
        RateLimitError("short quota pause", response=httpx.Response(
            429, request=httpx.Request("POST", "https://example.invalid"),
            headers={"retry-after": "0.01"},
        ), body=None),
        response,
    ]
    with patch("backend.app.services.groq_client.AsyncOpenAI", return_value=provider):
        client = GroqClient(Settings(_env_file=None, groq_api_key="test", groq_fallback_api_key=None))
    assert await client.chat.completions.create(model="model") is response
    assert provider.chat.completions.create.await_count == 2
