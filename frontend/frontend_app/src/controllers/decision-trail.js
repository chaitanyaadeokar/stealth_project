import { renderCommentMarkdown } from './comment-markdown.js';

function renderEthicsTable(label, columns, rows, className = '') {
  const container = document.createElement('div');
  container.className = `ethics-table-scroll ${className}`;
  container.tabIndex = 0;
  container.role = 'region';
  container.ariaLabel = label;
  const table = document.createElement('table');
  const caption = document.createElement('caption');
  caption.textContent = label;
  const head = document.createElement('thead');
  const heading = document.createElement('tr');
  for (const column of columns) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = column;
    heading.append(cell);
  }
  head.append(heading);
  const body = document.createElement('tbody');
  for (const [name, ...values] of rows) {
    const row = document.createElement('tr');
    const nameCell = document.createElement('th');
    nameCell.scope = 'row';
    nameCell.textContent = name;
    row.append(nameCell);
    for (const value of values) {
      const cell = document.createElement('td');
      cell.textContent = value || '\u2014';
      row.append(cell);
    }
    body.append(row);
  }
  table.append(caption, head, body);
  container.append(table);
  return container;
}

function preserveDisclosure(details, state, key) {
  // Read the current DOM state before replacement, even if its toggle event is pending.
  if (state[key]) details.open = state[key].open;
  state[key] = details;
}

function renderEthics(assessment, state = {}) {
  const details = document.createElement('details');
  details.className = 'ethics-evaluation';
  const heading = document.createElement('summary');
  heading.textContent = 'Ethical Evaluation';
  let score = 'Unavailable';
  if (assessment.status === 'unavailable') {
    heading.textContent += ' \u00b7 Unavailable';
    details.open = true;
  } else if (typeof assessment.ethical_score === 'number') {
    score = `${assessment.ethical_score.toFixed(2)} / 100`;
    heading.textContent += ` \u00b7 ${score}`;
  } else if (typeof assessment.partial_score?.value === 'number') {
    score = `${assessment.score_version === '2.0' ? 'Points earned' : 'Partial score'} ${assessment.partial_score.value.toFixed(2)} / 100`;
    heading.textContent += ` \u00b7 ${score}`;
    details.open = true;
  } else if (assessment.score_status === 'insufficient_evidence_coverage') {
    score = 'Unavailable due to insufficient evidence';
    heading.textContent += ' \u00b7 Score unavailable \u2013 insufficient evidence';
  }
  preserveDisclosure(details, state, 'evaluation');
  const overview = [['Score', score], ['Summary', assessment.summary]];
  if (assessment.partial_score) {
    const { assessed_criteria, evidence_coverage } = assessment.partial_score;
    const partial = assessment.score_version === '2.0'
      ? `${assessed_criteria} quote-backed criteria (${evidence_coverage.toFixed(2)}% weighted coverage). Unassessed criteria earn no points.`
      : `Partial score uses ${assessed_criteria} quote-backed criteria (${evidence_coverage.toFixed(2)}% weighted coverage).`;
    overview.push(['Partial scoring', partial]);
  }
  if (assessment.score_status === 'insufficient_evidence_coverage' && assessment.scoring_thresholds) {
    const { minimum_overall_coverage, minimum_group_coverage } = assessment.scoring_thresholds;
    overview.push(['Full score requirements', `${minimum_overall_coverage * 100}% weighted coverage and ${minimum_group_coverage * 100}% in each rubric group.`]);
  }
  const labels = {
    soul: 'Soul',
    materialism: 'Materialism',
    passionit: 'PASSIONIT',
    frameworks: 'Civilizational, Religious and Secular Frameworks',
  };
  if (typeof assessment.evidence_coverage === 'number') {
    overview.push(['Weighted evidence coverage', `${assessment.evidence_coverage.toFixed(2)}%`]);
  }
  if (assessment.score_version) {
    overview.push(['Scoring version', assessment.score_version]);
  }
  details.append(heading, renderEthicsTable('Assessment summary', ['Measure', 'Result'], overview));
  if (assessment.score_breakdown) {
    const rows = Object.entries(assessment.score_breakdown).map(([group, breakdown]) => [
      labels[group] || group,
      typeof breakdown.score === 'number' ? `${breakdown.score.toFixed(2)} / 100` : 'Unassessed',
      `${breakdown.assessed_criteria} / ${breakdown.total_criteria}`,
    ]);
    details.append(renderEthicsTable('Rubric group scores', ['Rubric group', 'Score', 'Criteria assessed'], rows));
  }
  const groups = Object.entries(assessment.dimensions || {}).filter(([, findings]) => Object.keys(findings).length);
  if (!groups.length) return details;
  const criteria = document.createElement('details');
  criteria.className = 'ethics-criteria';
  preserveDisclosure(criteria, state, 'criteria');
  const criteriaHeading = document.createElement('summary');
  criteriaHeading.textContent = 'Criterion details';
  criteria.append(criteriaHeading);
  for (const [group, findings] of groups) {
    const rows = [];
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
      rows.push([
        criterion.replaceAll('_', ' '),
        finding.status.replaceAll('_', ' '),
        scoreDetail,
        finding.rationale,
        (finding.supporting_quotes || []).map(quote => '\u201c' + quote + '\u201d').join('\n'),
      ]);
    }
    criteria.append(renderEthicsTable(labels[group] || group,
      ['Criterion', 'Status', 'Score', 'Rationale', 'Supporting quotes'], rows, 'ethics-criterion-table'));
  }
  details.append(criteria);
  return details;
}

function renderDecisionTrail(trail, assessment, state = {}) {
  const details = document.createElement('details');
  details.className = 'decision-trail';
  preserveDisclosure(details, state, 'trail');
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
    details.append(renderEthics(assessment, state));
  }
  return details;
}

export { renderDecisionTrail, renderEthics };
