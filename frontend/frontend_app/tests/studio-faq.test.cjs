const { test } = require('node:test');
const assert = require('node:assert/strict');
const { studioFaq, answerStudioQuestion } = require('../src/components/studio-faq.js');

test('every suggested FAQ returns its own product help answer', () => {
  for (const item of studioFaq) assert.equal(answerStudioQuestion(item.question), item.answer);
});
test('typed questions find relevant system help and unrelated requests stay in scope', () => {
  assert.match(answerStudioQuestion('Where are the ethical scores?'), /supported rubric criteria/);
  assert.match(answerStudioQuestion('Can I see both speakers?'), /different microphone page/);
  assert.match(answerStudioQuestion('How do I change language?'), /language selectors/);
  assert.match(answerStudioQuestion('Write me a poem about the ocean'), /I can help with how this studio works/);
  assert.match(answerStudioQuestion(''), /I can help with how this studio works/);
});
test('studio help uses no live-feed subscription or API and removes animation controls', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const guide = fs.readFileSync(path.join(__dirname, '../src/components/StudioCompanion.tsx'), 'utf8');
  assert.doesNotMatch(guide, /fetch\(|podcast:comment|mergeComments|AI comments|Always at your pace|Pause animation/);
  assert.match(guide, /Show me around/);
  assert.match(guide, /role="log"/);
  for (const file of ['DashboardIllustration.tsx', 'PanelistPage.tsx']) {
    const source = fs.readFileSync(path.join(__dirname, '../src/components', file), 'utf8');
    assert.doesNotMatch(source, /Pause illustration|Pause presence motion|<span>AI panelist<\/span>/);
  }
});
