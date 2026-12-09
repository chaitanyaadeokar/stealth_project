const { test } = require('node:test');
const assert = require('node:assert/strict');
const { commentFromEvent, mergeComments, tourForPage } = require('../src/components/companion-data.js');
const event = (id, mic, minute = 1) => ({ type: 'reasoning', event_id: id, mic_id: mic, text: 'A real pipeline comment.', timestamp: `2026-12-07T10:${String(minute).padStart(2, '0')}:00Z`, source_text: 'The spoken turn.' });

test('companion accepts AI comments and ignores transcripts, errors and empty assessments', () => {
  assert.equal(commentFromEvent(null), null);
  assert.equal(commentFromEvent({ ...event('a', 1), type: 'transcript.final' }), null);
  assert.equal(commentFromEvent({ ...event('a', 1), type: 'error' }), null);
  assert.equal(commentFromEvent({ ...event('a', 1), text: '  ' }), null);
  assert.equal(commentFromEvent({ ...event('a', 1), mic_id: 0 }), null);
  assert.equal(commentFromEvent(event('a', 2)).source, 'The spoken turn.');
});

test('companion keeps both speakers in order, deduplicates polling, and bounds history', () => {
  let comments = mergeComments([], [event('a', 1, 1), event('b', 2, 2)]);
  comments = mergeComments(comments, [event('a', 1, 1), event('b', 2, 2)]);
  assert.deepEqual(comments.map(comment => comment.id), ['b', 'a']);
  comments = mergeComments(comments, Array.from({ length: 7 }, (_, i) => event('new-' + i, 1, i + 3)));
  assert.equal(comments.length, 5);
  assert.equal(comments[0].id, 'new-6');
});

test('walkthrough adapts to the actual screen and does not initiate recording', () => {
  assert.equal(tourForPage('/')[0].target, '.mic-grid');
  assert.ok(tourForPage('/mic/2').some(step => step.target === '#language'));
  assert.ok(tourForPage('/mic/1').some(step => step.target === '#start'));
  assert.ok(tourForPage('/live').some(step => step.target === '#conversation'));
  assert.ok(tourForPage('/live', '?view=memory').some(step => step.target === '#memory-turns'));
  assert.ok(tourForPage('/mic/1').every(step => typeof step.text === 'string' && typeof step.target === 'string'));
});
