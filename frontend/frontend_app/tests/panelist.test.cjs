const { test } = require('node:test');
const assert = require('node:assert/strict');
const { initialPanelistState, panelistReducer, readingSeconds } = require('../src/components/panelist-state.js');
const final = (id, mic = 1) => ({ type: 'transcript.final', event_id: id, mic_id: mic, text: 'A sentence.' });
const response = (id, source, mic = 1) => ({ type: 'reasoning', event_id: id, source_event_id: source, mic_id: mic, timestamp: '2026-12-08T10:00:00Z', text: 'A considered perspective.', source_text: 'A sentence.' });
const receive = (state, events, present = true) => panelistReducer(state, { type: 'events', events, present });

test('real finalized turns enter analysis; responses settle their own speaker and turn', () => {
  let state = receive(initialPanelistState(), [final('one', 1), final('two', 2)]);
  assert.equal(state.phase, 'analyzing');
  state = receive(state, [response('a', 'one', 1)]);
  assert.equal(state.phase, 'responding');
  assert.deepEqual(state.pending, ['2:two']);
  state = receive(state, [{ type: 'ethics.assessed', event_id: 'b', source_event_id: 'two', mic_id: 2 }]);
  assert.equal(state.pending.length, 0);
  assert.equal(state.history.length, 1);
});

test('history bootstrap and repeated snapshots do not replay old responses', () => {
  const events = [final('one'), response('a', 'one')];
  let state = receive(initialPanelistState(), events, false);
  assert.equal(state.phase, 'listening');
  assert.equal(state.active, null);
  assert.equal(state.history.length, 1);
  state = receive(state, events);
  assert.equal(state.queue.length, 0);
  assert.equal(state.active, null);
});

test('new responses queue without interrupting reading and return after presentation completion', () => {
  let state = receive(initialPanelistState(), [response('a', 'one'), response('b', 'two', 2)]);
  assert.equal(state.active.id, 'a');
  assert.equal(state.queue.length, 1);
  const serial = state.serial;
  state = panelistReducer(state, { type: 'presented', serial });
  assert.equal(state.phase, 'returning');
  assert.equal(state.history.length, 2);
  state = panelistReducer(state, { type: 'returned' });
  assert.equal(state.active.id, 'b');
  assert.equal(state.phase, 'responding');
  assert.equal(panelistReducer(state, { type: 'presented', serial }).active.id, 'b', 'stale animation callbacks cannot close a newer response');
});

test('assessments without comments and failed turns return to listening without fake responses', () => {
  let state = receive(initialPanelistState(), [final('a'), { type: 'ethics.assessed', event_id: 'e', source_event_id: 'a', mic_id: 1 }]);
  assert.equal(state.phase, 'listening');
  assert.equal(state.history.length, 0);
  state = receive(state, [final('b'), { type: 'error', event_id: 'error', source_event_id: 'b', mic_id: 1 }]);
  assert.equal(state.phase, 'listening');
  assert.match(state.notice, /could not be completed/);
});

test('history can be explicitly replayed and kept open; presentation duration follows word count', () => {
  let state = receive(initialPanelistState(), [response('a', 'one')], false);
  state = panelistReducer(state, { type: 'replay', id: 'a' });
  assert.equal(state.pinned, true);
  assert.equal(state.phase, 'responding');
  assert.ok(readingSeconds('short response') < readingSeconds('word '.repeat(150)));
  assert.equal(readingSeconds('word '.repeat(1000)), 75);
});
