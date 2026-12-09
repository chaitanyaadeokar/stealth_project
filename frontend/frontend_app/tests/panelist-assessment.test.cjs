const { test } = require('node:test');
const assert = require('node:assert/strict');
const { renderPanelistAssessment } = require('../src/components/panelist-assessment.js');
function render(assessment) {
  global.document = { createElement: tag => ({ tag, className: '', children: [], append(...children) { this.children.push(...children); } }) };
  try { return renderPanelistAssessment(assessment); } finally { delete global.document; }
}
function text(node) { return [node.textContent || '', ...node.children.map(text)].join(' '); }
function descendants(node, tag) { return [node, ...node.children.flatMap(child => descendants(child, tag))].filter(child => child.tag === tag); }

test('readable assessment preserves actual partial points, evidence and criterion details without dense tables', () => {
  const result = render({
    status: 'completed', score_status: 'insufficient_evidence_coverage', ethical_score: null,
    partial_score: { value: 20, evidence_coverage: 20, assessed_criteria: 2 }, evidence_coverage: 20,
    summary: 'The speaker expresses concern for students.', score_version: '2.0',
    scoring_thresholds: { minimum_overall_coverage: .6, minimum_group_coverage: .5 },
    score_breakdown: { soul: { score: 50, assessed_criteria: 1, total_criteria: 2, weight: .2, criteria: { positive: { normalized_value: 1 } } } },
    dimensions: { soul: { positive: { status: 'signal_present', rationale: 'Care for students.', supporting_quotes: ['<script>literal quoted text</script>'] } } },
  });
  assert.match(text(result), /20.00/);
  assert.match(text(result), /partial assessment, not a complete ethical score/);
  assert.match(text(result), /60%.*50%/);
  assert.match(text(result), /10.00 \/ 10.00 points/);
  assert.equal(descendants(result, 'table').length, 0);
  assert.equal(descendants(result, 'blockquote')[0].textContent, '<script>literal quoted text</script>');
  assert.equal(descendants(result, 'details').length, 1);
});

test('missing evaluation points remain unavailable and a valid zero stays numeric', () => {
  assert.match(text(render({ status: 'unavailable', summary: 'Evaluation timed out.' })), /Unavailable/);
  const zero = render({ ethical_score: 0, status: 'completed', evidence_coverage: 100 });
  assert.match(text(zero), /Ethical score 0.00 out of 100/);
  assert.match(text(zero), /Complete/);
});
