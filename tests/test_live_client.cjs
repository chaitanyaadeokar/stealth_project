const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = require('./frontend_source.cjs');
const shared = source('decision-trail');
const markdown = source('comment-markdown');
const code = [shared, markdown, source('live-client'), 'globalThis.disposeFrontend = mountLive(document);'].join('\n');

test('timeline sorts microphones by timestamp and attaches delayed reasoning without duplicates', async () => {
  const elements = {};
  const make = () => ({ children: [], append(...rows) { this.children.push(...rows); }, replaceChildren(...rows) { this.children = rows; } });
  const element = key => elements[key] ||= make();
  let ws;
  let poll;
  const earlier = { event_id: 'one', mic_id: 1, type: 'transcript.partial', revision: 1, timestamp: '2026-11-21T10:00:00Z', text: 'First draft' };
  const later = { event_id: 'two', mic_id: 2, type: 'transcript.final', timestamp: '2026-11-21T10:00:02Z', text: 'Second speaker' };
  vm.runInNewContext(code, {
    document: { querySelector: element, createElement: make },
    location: { protocol: 'https:', host: 'example.ngrok-free.app' },
    WebSocket: class {
      static OPEN = 1;
      constructor() { ws = this; this.readyState = 1; }
    },
    fetch: async () => ({ ok: true, json: async () => [later, earlier] }),
    setInterval: callback => { poll = callback; return 1; },
    clearInterval() {}, setTimeout() {}, clearTimeout() {}, window: { addEventListener() {}, removeEventListener() {} },
  });
  await new Promise(resolve => setImmediate(resolve));
  const rows = () => element('#conversation').children;
  assert.equal(rows().length, 2);
  assert.match(rows()[0].children[0].textContent, /Microphone 1/);
  assert.match(rows()[1].children[0].textContent, /Microphone 2/);
  const send = event => ws.onmessage({ data: JSON.stringify(event) });
  send({ ...earlier, revision: 2, text: 'Newer draft' });
  await poll();
  assert.equal(rows()[0].children[1].textContent, 'Newer draft');
  send({ ...earlier, type: 'transcript.final', text: 'First sentence.' });
  send({ event_id: 'reason', mic_id: 1, type: 'reasoning', source_event_id: 'one', timestamp: '2026-11-21T10:00:10Z', text: 'First speaker analysis' });
  assert.equal(rows().length, 2);
  assert.match(rows()[0].children.at(-1).children[0].textContent, /First speaker analysis/);
  assert.equal(rows()[0].children[1].textContent, 'First sentence.');
  await poll();
  assert.equal(rows().length, 2);
  assert.equal(rows()[0].children[1].textContent, 'First sentence.');
  const rejected = { ...earlier, event_id: 'rejected', text: 'Noise draft' };
  send(rejected);
  assert.equal(rows().length, 3);
  send({ ...rejected, type: 'transcript.discarded', text: '' });
  send(rejected);
  assert.equal(rows().length, 2);
  send({
    event_id: 'reason-two', mic_id: 2, type: 'reasoning', source_event_id: 'two',
    timestamp: later.timestamp, text: 'Second speaker analysis',
    ethical_evaluation: { status: 'unavailable', summary: 'Ethical evaluation timed out.', dimensions: {} },
  });
  const assessment = rows()[1].children.at(-1);
  const overviewValue = (details, label) => details.children[1].children[0].children[2].children
    .find(row => row.children[0].textContent === label)?.children[1].textContent;
  assert.equal(assessment.open, true);
  assert.match(assessment.children[0].textContent, /Unavailable/);
  assert.equal(overviewValue(assessment, 'Summary'), 'Ethical evaluation timed out.');
  send({
    event_id: 'reason-two', mic_id: 2, type: 'ethics.assessed', source_event_id: 'two',
    timestamp: later.timestamp, text: '',
    ethical_evaluation: {
      status: 'completed', score_status: 'insufficient_evidence_coverage', ethical_score: null,
      summary: 'Some evidence is available.', dimensions: {},
      partial_score: { value: 57.14, evidence_coverage: 17.5, assessed_criteria: 2 },
      scoring_thresholds: { minimum_overall_coverage: 0.6, minimum_group_coverage: 0.5 },
    },
  });
  const partial = rows()[1].children.at(-1);
  assert.match(partial.children[0].textContent, /Partial score 57.14/);
  assert.match(overviewValue(partial, 'Partial scoring'), /2 quote-backed criteria/);
  assert.match(overviewValue(partial, 'Full score requirements'), /60% weighted coverage and 50%/);
  assert.equal(rows()[1].children.some(child => child.textContent === 'AI Comment'), false);
  assert.equal(rows()[1].children.some(child => /chose to stay silent/.test(child.textContent)), false);
  send({
    event_id: 'reason-two', mic_id: 2, type: 'ethics.assessed', source_event_id: 'two',
    timestamp: later.timestamp, text: '',
    ethical_evaluation: {
      status: 'completed', score_version: '2.0', score_status: 'insufficient_evidence_coverage',
      dimensions: {}, partial_score: { value: 10, evidence_coverage: 10, assessed_criteria: 1 },
    },
  });
  assert.match(rows()[1].children.at(-1).children[0].textContent, /Points earned 10.00 \/ 100/);
  const dimensions = { soul: { positive: {
    status: 'insufficient_information', rationale: 'No evidence.', supporting_quotes: [],
  } } };
  send({
    event_id: 'reason-two', mic_id: 2, type: 'ethics.assessed', source_event_id: 'two',
    timestamp: later.timestamp, text: '',
    ethical_evaluation: { status: 'completed', ethical_score: 50, dimensions },
  });
  const standaloneCriteria = () => rows()[1].children.at(-1).children.at(-1);
  standaloneCriteria().open = true;
  await poll();
  assert.equal(standaloneCriteria().open, true);
  send({
    event_id: 'trail-comment', mic_id: 1, type: 'reasoning', source_event_id: 'one',
    timestamp: earlier.timestamp, text: 'This changes the prior commitment.',
    decision_trail: {
      utterance_id: 'one',
      intent_classifier: { status: 'classified', intent: 'fact_claim', confidence: 0.91 },
      comment: { status: 'published', reason: 'commitment_conflict' },
      panelist_reports: { technical: 'Raw report stays in the Decision Trail.' },
    },
    ethical_evaluation: { ethical_score: 72, dimensions },
  });
  const children = rows()[0].children;
  const trail = children.find(child => child.className === 'decision-trail');
  assert.ok(children.indexOf(trail) < children.findLastIndex(child => child.className === 'ai-comment-body'));
  assert.match(trail.children[0].textContent, /Decision Trail.*72.00/);
  assert.ok(trail.children[1].children.some(child => /fact claim.*91.0% confidence/.test(child.textContent)));
  const report = trail.children[2];
  assert.equal(report.open, false);
  assert.equal(report.children[1].children[0].textContent, 'Raw report stays in the Decision Trail.');
  report.open = true;
  report.ontoggle();
  trail.open = true;
  const nestedCriteria = () => rows()[0].children.find(child => child.className === 'decision-trail')
    .children.at(-1).children.at(-1);
  nestedCriteria().open = true;
  assert.equal(standaloneCriteria().open, true);
  await poll();
  assert.equal(rows()[0].children.find(child => child.className === 'decision-trail').open, true);
  assert.equal(rows()[0].children.find(child => child.className === 'decision-trail').children[2].open, true);
  assert.equal(nestedCriteria().open, true);
  nestedCriteria().open = false;
  ws.readyState = 3;
  await poll();
  assert.equal(nestedCriteria().open, false);
  assert.equal(standaloneCriteria().open, true);
  assert.match(element('#live-connection').textContent, /refreshing conversation/);
  assert.equal(element('#live-empty').hidden, true);
});

test('comment Markdown renders structured text and safe citation links', () => {
  const document = { createElement: tag => ({
    tag, children: [], append(...children) { this.children.push(...children); },
  }) };
  const context = { document };
  vm.runInNewContext(markdown, context);
  const rendered = context.renderCommentMarkdown(
    '## Answer\n\nKeep the **audit log**.\n\n- Record overrides.\n- [1](<https://example.org/evidence>)\n\n<img src=x>'
  );
  assert.deepEqual(rendered.children.map(child => child.tag), ['h5', 'p', 'ul', 'p']);
  assert.equal(rendered.children[1].children[1].tag, 'strong');
  assert.equal(rendered.children[2].children[1].children[1].href, 'https://example.org/evidence');
  assert.equal(rendered.children[3].textContent, '<img src=x>');
});

test('Markdown tables keep inline formatting, references and surrounding paragraphs', () => {
  const document = { createElement: tag => ({
    tag, children: [], append(...children) { this.children.push(...children); },
  }) };
  const context = { document };
  vm.runInNewContext(markdown, context);
  const output = context.renderCommentMarkdown(
    'A comparison follows.\n\n| Option | Evidence |\n| --- | :---: |\n| **Appeal** | [1](<https://example.org/policy>) |\n\nReview the policy.'
  );
  assert.deepEqual(output.children.map(node => node.tag), ['p', 'div', 'p']);
  const table = output.children[1].children[0];
  assert.deepEqual(table.children.map(node => node.tag), ['thead', 'tbody']);
  const cells = table.children[1].children[0].children;
  assert.equal(cells[0].children[1].tag, 'strong');
  assert.equal(cells[1].children[1].href, 'https://example.org/policy');
});

test('zero-evidence turns keep criterion rows collapsed and render readable audit separators', () => {
  const make = tag => ({ tag, children: [], append(...rows) { this.children.push(...rows); } });
  const context = { document: { createElement: make } };
  vm.runInNewContext(shared, context);
  const trail = context.renderDecisionTrail({
    utterance_id: 'intro',
    transcription: { status: 'finalized', model: 'base.en', mic_id: 1 },
    long_term_memory: { status: 'loaded', count: 0 },
  }, {
    status: 'insufficient_information',
    summary: 'The turn introduces the topic.',
    score_status: 'insufficient_evidence_coverage',
    evidence_coverage: 0,
    score_breakdown: { soul: { score: null, assessed_criteria: 0, total_criteria: 2,
      criteria: { positive: { normalized_value: null, exclusion_reason: 'insufficient_information' } } } },
    dimensions: { soul: { positive: { status: 'insufficient_information',
      rationale: 'No evidence in the turn.', supporting_quotes: [] } } },
  });
  assert.equal(trail.children[0].textContent, 'Decision Trail \u00b7 Insufficient evidence');
  assert.ok(trail.children[1].children.some(child => child.textContent === 'loaded \u00b7 0 records'));
  const scores = trail.children[2];
  const overview = scores.children[1].children[0];
  assert.equal(overview.tag, 'table');
  assert.equal(overview.children[0].textContent, 'Assessment summary');
  assert.deepEqual(Array.from(overview.children[2].children[0].children, cell => cell.textContent),
    ['Score', 'Unavailable due to insufficient evidence']);
  const criteria = scores.children.at(-1);
  assert.equal(criteria.children[0].textContent, 'Criterion details');
  assert.equal(Boolean(criteria.open), false);
  const criterionTable = criteria.children[1].children[0];
  assert.equal(criterionTable.tag, 'table');
  assert.equal(criterionTable.children[0].textContent, 'Soul');
  assert.deepEqual(Array.from(criterionTable.children[2].children[0].children, cell => cell.textContent),
    ['positive', 'insufficient information', '\u2014', 'No evidence in the turn.', '\u2014']);
});
