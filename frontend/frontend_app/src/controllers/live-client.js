import { renderDecisionTrail, renderEthics } from './decision-trail.js';
import { renderCommentMarkdown } from './comment-markdown.js';

export function mountLive(root) {
  const connection = root.querySelector('#live-connection');
  const conversation = root.querySelector('#conversation');
  const empty = root.querySelector('#live-empty');
  const events = new Map();
  const disclosureState = new Map();
  let socket;
  let closed = false;
  let reconnectTimer;

  const eventKey = event => event.event_id || `${event.mic_id}:${event.type}:${event.timestamp}:${event.text}`;

  function receive(event) {
    if (![1, 2].includes(event.mic_id)) return;
    const key = eventKey(event);
    const previous = events.get(key);
    if (previous?.type === 'transcript.final' || previous?.type === 'transcript.discarded') return;
    if (event.type === 'transcript.partial' && previous?.revision > event.revision) return;
    events.set(key, event);
    if (event.type === 'reasoning' && event.text?.trim()
      && typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
      window.dispatchEvent(new CustomEvent('podcast:comment', { detail: event }));
    }

  }

  function render() {
    const all = Array.from(events.values());
    const transcripts = all.filter(event => ['transcript.partial', 'transcript.final'].includes(event.type));
    transcripts.sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp));
    const analyses = all.filter(event => ['reasoning', 'ethics.assessed', 'error'].includes(event.type));
    const rows = transcripts.map(event => {
      const row = document.createElement('article');
      row.className = `conversation-turn mic-${event.mic_id}`;
      const label = document.createElement('h2');
      label.textContent = `Microphone ${event.mic_id} · ${new Date(event.timestamp).toLocaleTimeString()}`;
      const text = document.createElement('p');
      text.className = event.type === 'transcript.partial' ? 'transcript-partial' : '';
      text.textContent = event.text;
      row.append(label, text);
      const matches = event.type === 'transcript.final' ? analyses.filter(analysis =>
        analysis.mic_id === event.mic_id && analysis.source_event_id === event.event_id) : [];
      if (!matches.length) {
        const pending = document.createElement('p');
        pending.textContent = event.type === 'transcript.partial'
          ? 'Listening\u2026' : 'Awaiting ethical assessment';
        row.append(pending);
      }
      for (const analysis of matches) {
        const key = eventKey(analysis);
        const state = disclosureState.get(key) || {};
        if (analysis.decision_trail || analysis.ethical_evaluation) disclosureState.set(key, state);
        if (analysis.decision_trail) {
          row.append(renderDecisionTrail(analysis.decision_trail, analysis.ethical_evaluation, state));
        }
        if (analysis.type !== 'ethics.assessed' && analysis.text?.trim()) {
          if (analysis.type === 'reasoning') {
            const heading = document.createElement('h3');
            heading.textContent = 'AI Comment';
            row.append(heading, renderCommentMarkdown(analysis.text));
          } else {
            const error = document.createElement('p');
            error.textContent = `${new Date(analysis.timestamp).toLocaleTimeString()} \u00b7 ${analysis.text}`;
            row.append(error);
          }
        }
        if (analysis.ethical_evaluation && !analysis.decision_trail) {
          row.append(renderEthics(analysis.ethical_evaluation, state));
        }
      }
      return row;
    });
    conversation.replaceChildren(...rows);
    empty.hidden = rows.length > 0;
  }

  async function refresh() {
    if (closed) return;
    try {
      const response = await fetch('/api/live', { cache: 'no-store' });
      if (!response.ok) throw new Error('Feed unavailable');
      const snapshot = await response.json();
      if (closed) return;
      for (const event of snapshot) receive(event);
      render();
      if (socket?.readyState !== WebSocket.OPEN) {
        connection.textContent = 'Connected — refreshing conversation every 3 seconds';
      }
    } catch {
      if (closed) return;
      if (socket?.readyState !== WebSocket.OPEN) {
        connection.textContent = 'Connection unavailable — retrying automatically';
      }
    }
  }

  function connect() {
    if (closed) return;
    socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/mic/0`);
    socket.onopen = () => { if (closed) return; connection.textContent = 'Live — both microphones connected'; };
    socket.onmessage = message => {
      if (closed) return;
      try { receive(JSON.parse(message.data)); render(); } catch { /* Ignore invalid messages. */ }
    };
    socket.onerror = () => { if (closed) return; connection.textContent = 'Reconnecting — conversation polling remains active'; };
    socket.onclose = () => {
      if (!closed) { void refresh(); reconnectTimer = setTimeout(connect, 2000); }
    };
  }

  void refresh();
  connect();
  const poll = setInterval(refresh, 3000);
  function dispose() {
    if (closed) return;
    closed = true;
    clearInterval(poll);
    clearTimeout(reconnectTimer);
    window.removeEventListener('pagehide', dispose);
    socket?.close();
  }
  window.addEventListener('pagehide', dispose);
  return dispose;
}
