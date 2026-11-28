import { renderCommentMarkdown } from './comment-markdown.js';

function renderEthics(assessment) {
  const details = document.createElement('details');
  const heading = document.createElement('summary');
  heading.textContent = 'Ethical Evaluation';
  if (assessment.status === 'unavailable') {
    heading.textContent += ' \u00b7 Unavailable';
    details.open = true;
  } else if (typeof assessment.ethical_score === 'number') {
    heading.textContent += ` · ${assessment.ethical_score.toFixed(2)} / 100`;
  } else if (typeof assessment.partial_score?.value === 'number') {
    heading.textContent += ` \u00b7 ${assessment.score_version === '2.0' ? 'Points earned' : 'Partial score'} ${assessment.partial_score.value.toFixed(2)} / 100`;
    details.open = true;
  } else if (assessment.score_status === 'insufficient_evidence_coverage') {
    heading.textContent += ' · Score unavailable – insufficient evidence';
  }
  const summary = document.createElement('p');
  summary.textContent = assessment.summary;
  details.append(heading, summary);
  if (assessment.partial_score) {
    const partial = document.createElement('p');
    const { assessed_criteria, evidence_coverage } = assessment.partial_score;
    partial.textContent = assessment.score_version === '2.0'
      ? `${assessed_criteria} quote-backed criteria (${evidence_coverage.toFixed(2)}% weighted coverage). Unassessed criteria earn no points.`
      : `Partial score uses ${assessed_criteria} quote-backed criteria (${evidence_coverage.toFixed(2)}% weighted coverage).`;
    details.append(partial);
  }
  if (assessment.score_status === 'insufficient_evidence_coverage' && assessment.scoring_thresholds) {
    const thresholds = document.createElement('p');
    const { minimum_overall_coverage, minimum_group_coverage } = assessment.scoring_thresholds;
    thresholds.textContent = `A full score requires ${minimum_overall_coverage * 100}% weighted coverage and ${minimum_group_coverage * 100}% in each rubric group.`;
    details.append(thresholds);
  }
  const labels = {
    soul: 'Soul',
    materialism: 'Materialism',
    passionit: 'PASSIONIT',
    frameworks: 'Civilizational, Religious and Secular Frameworks',
  };
  if (assessment.score_breakdown) {
    const coverage = document.createElement('p');
    coverage.textContent = `Weighted evidence coverage ${assessment.evidence_coverage.toFixed(2)}%`;
    const scores = document.createElement('ul');
    for (const [group, breakdown] of Object.entries(assessment.score_breakdown)) {
      const item = document.createElement('li');
      const score = breakdown.score === null ? 'Unassessed' : `${breakdown.score.toFixed(2)} / 100`;
      item.textContent = `${labels[group]} · ${score} (${breakdown.assessed_criteria}/${breakdown.total_criteria} assessed)`;
      scores.append(item);
    }
    details.append(coverage, scores);
  }
  if (assessment.score_version) {
    const version = document.createElement('p');
    version.textContent = `Scoring version ${assessment.score_version}`;
    details.append(version);
  }
  const groups = Object.entries(assessment.dimensions || {}).filter(([, findings]) => Object.keys(findings).length);
  if (!groups.length) return details;
  const criteria = document.createElement('details');
  const criteriaHeading = document.createElement('summary');
  criteriaHeading.textContent = 'Criterion details';
  criteria.append(criteriaHeading);
  for (const [group, findings] of groups) {
    const title = document.createElement('h4');
    title.textContent = labels[group];
    const list = document.createElement('ul');
    for (const [criterion, finding] of Object.entries(findings)) {
      const breakdown = assessment.score_breakdown?.[group];
      const scored = breakdown?.criteria?.[criterion];
      let scoreDetail = '';
      if (typeof scored?.normalized_value === 'number') {
        const maximum = 100 * breakdown.weight / breakdown.total_criteria;
        scoreDetail = assessment.score_version === '2.0'
          ? `${(scored.normalized_value * maximum).toFixed(2)} / ${maximum.toFixed(2)} points`
          : `Score ${(scored.normalized_value * 100).toFixed(2)} / 100`;
      } else if (scored?.exclusion_reason && scored.exclusion_reason !== finding.status) {
        scoreDetail = `Excluded: ${scored.exclusion_reason.replaceAll('_', ' ')}`;
      }
      const item = document.createElement('li');
      item.textContent = [
        criterion.replaceAll('_', ' '),
        finding.status.replaceAll('_', ' '),
        scoreDetail,
        finding.rationale,
        ...finding.supporting_quotes.map(quote => '\u201c' + quote + '\u201d'),
      ].filter(Boolean).join(' \u00b7 ');
      list.append(item);
    }
    criteria.append(title, list);
  }
  details.append(criteria);
  return details;
}

function renderDecisionTrail(trail, assessment, state = {}) {
  const details = document.createElement('details');
  details.className = 'decision-trail';
  details.open = Boolean(state.open);
  details.ontoggle = () => { state.open = details.open; };
  const heading = document.createElement('summary');
  heading.textContent = 'Decision Trail';
  if (typeof assessment?.ethical_score === 'number') {
    heading.textContent += ` \u00b7 Ethical score ${assessment.ethical_score.toFixed(2)} / 100`;
  } else if (typeof assessment?.partial_score?.value === 'number') {
    heading.textContent += ` \u00b7 ${assessment.score_version === '2.0' ? 'Points earned' : 'Partial score'} ${assessment.partial_score.value.toFixed(2)} / 100`;
  } else if (assessment?.score_status === 'insufficient_evidence_coverage') {
    heading.textContent += ' \u00b7 Insufficient evidence';
  } else if (assessment) {
    heading.textContent += ' \u00b7 Score unavailable';
  }
  details.append(heading);

  const fields = document.createElement('dl');
  const add = (label, value) => {
    if (value == null || value === '') return;
    const term = document.createElement('dt');
    const description = document.createElement('dd');
    term.textContent = label;
    description.textContent = value;
    fields.append(term, description);
  };
  const label = value => typeof value === 'string' ? value.replaceAll('_', ' ') : value;
  add('Utterance ID', trail.utterance_id);
  add('Session ID', trail.session_id);
  const speech = trail.transcription;
  if (speech) {
    add('Transcription', [speech.status, speech.model, `Mic ${speech.mic_id}`].filter(Boolean).join(' \u00b7 '));
    add('Finalized at', speech.finalized_at);
    add('Audio segmentation', speech.boundary && [
      speech.boundary === 'flush' ? 'Capture ended' : label(speech.boundary),
      `${speech.vad} VAD`, `${speech.audio_ms} ms decoded`, `${speech.speech_ms} ms detected speech`,
    ].join(' \u00b7 '));
  }
  const shortTerm = trail.short_term_memory;
  if (shortTerm) {
    add('Short-term memory', [
      `${shortTerm.count} prior turns`, label(shortTerm.source),
      shortTerm.local_only_count ? `${shortTerm.local_only_count} from the local buffer` : null,
      shortTerm.fallback ? 'Fallback used' : null,
    ].filter(Boolean).join(' \u00b7 '));
    add('Short-term turn IDs', shortTerm.turn_ids?.join(', '));
  }
  const longTerm = trail.long_term_memory;
  if (longTerm) {
    add('Long-term memory', `${label(longTerm.status)} \u00b7 ${longTerm.count} records`);
    for (const record of longTerm.records || []) {
      add(label(record.kind), [record.utterance_id, record.verification].filter(Boolean).join(' \u00b7 '));
    }
  }
  const intent = trail.intent_classifier;
  if (intent) {
    const confidence = typeof intent.confidence === 'number' ? `${(intent.confidence * 100).toFixed(1)}% confidence` : null;
    add('Intent classifier', [label(intent.intent || intent.status), confidence, intent.model,
      typeof intent.latency_ms === 'number' ? `${intent.latency_ms.toFixed(0)} ms` : null, intent.error,
    ].filter(Boolean).join(' \u00b7 '));
  }
  const evaluation = trail.ethical_evaluation;
  if (evaluation) {
    add('Ethical evaluator', [label(evaluation.status), evaluation.model, evaluation.rubric_version,
      typeof evaluation.latency_ms === 'number' ? `${evaluation.latency_ms.toFixed(0)} ms` : null,
      label(evaluation.failure_reason),
    ].filter(Boolean).join(' \u00b7 '));
  }
  const commentStatus = {
    published: 'Comment approved for display',
    skipped: 'No comment selected',
    assessment_unavailable: 'Assessment unavailable',
    rejected_grounding_or_length: 'Comment failed the evidence or length check',
  };
  add('Comment decision', commentStatus[trail.comment?.status] || label(trail.comment?.status));
  add('Reason to comment', label(trail.comment?.reason));
  add('Supporting quote', trail.comment?.quote);
  const response = trail.response_generation;
  if (response?.findings || response?.route_error) {
    add('Response generation', [
      label(response.route), `${response.findings} findings`, `${response.references} verified sources`,
      response.route_error, label(response.synthesis),
      response.fallback ? "Used available agent findings" : null,
    ].filter(Boolean).join(' \u00b7 '));
  }
  if (trail.memory_promotion?.speaker_commitment_detected) add('Memory promotion', 'Speaker commitment detected');
  details.append(fields);
  if (trail.panelist_reports) {
    const openReports = state.openReports || (state.openReports = {});
    for (const [agent, report] of Object.entries(trail.panelist_reports)) {
      const panel = document.createElement('details');
      panel.open = Boolean(openReports[agent]);
      panel.ontoggle = () => { openReports[agent] = panel.open; };
      const summary = document.createElement('summary');
      summary.textContent = `${agent[0].toUpperCase()}${agent.slice(1)} panelist findings`;
      panel.append(summary, renderCommentMarkdown(report, false));
      details.append(panel);
    }
  }
  if (assessment) {
    const scores = renderEthics(assessment);
    if (state.scoresOpen != null) scores.open = state.scoresOpen;
    scores.ontoggle = () => { state.scoresOpen = scores.open; };
    details.append(scores);
  }
  return details;
}

export { renderDecisionTrail, renderEthics };
