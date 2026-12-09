// Only real feed events drive processing states. Presentation completion is explicit.
export function initialPanelistState() {
  return { phase: 'listening', seen: [], resolved: [], pending: [], history: [], queue: [], active: null, leaving: null, serial: 0, pinned: false, notice: '' };
}
const turnKey = (event, id = event.event_id) => `${event.mic_id}:${id}`;
const eventKey = event => `${event.event_id || `${event.mic_id}:${event.timestamp}:${event.text}`}:${event.type}:${event.revision || 0}`;
function settle(state) {
  if (state.phase === 'returning') return state;
  if (!state.active && state.queue.length) {
    const [active, ...queue] = state.queue;
    return { ...state, active, queue, serial: state.serial + 1, phase: 'responding', pinned: false };
  }
  return { ...state, phase: state.active ? 'responding' : state.pending.length ? 'analyzing' : 'listening' };
}
export function panelistReducer(state, action) {
  if (action.type === 'events') {
    const seen = new Set(state.seen);
    const resolved = new Set(state.resolved);
    const pending = new Set(state.pending);
    let history = [...state.history];
    const queue = [...state.queue];
    let notice = state.notice;
    for (const event of action.events) {
      if (!event || ![1, 2].includes(event.mic_id)) continue;
      const key = eventKey(event);
      if (seen.has(key)) continue;
      seen.add(key);
      if (event.type === 'transcript.final' && event.event_id && !resolved.has(turnKey(event))) pending.add(turnKey(event));
      if (['reasoning', 'ethics.assessed', 'error'].includes(event.type) && event.source_event_id) {
        const source = turnKey(event, event.source_event_id);
        resolved.add(source);
        pending.delete(source);
      }
      if (event.type === 'error') notice = 'An analysis could not be completed. Transcription can continue in your microphone tab.';
      if (event.type !== 'reasoning' || typeof event.text !== 'string' || !event.text.trim()) continue;
      const comment = {
        id: event.event_id || key, text: event.text.trim(), mic: event.mic_id,
        timestamp: event.timestamp || '', source: event.source_text || '',
        assessment: event.ethical_evaluation || null, trail: event.decision_trail || null,
      };
      if (!history.some(item => item.id === comment.id)) {
        history.unshift(comment);
        if (action.present) queue.push(comment);
      }
      notice = '';
    }
    history = history.sort((a, b) => (Date.parse(b.timestamp) || 0) - (Date.parse(a.timestamp) || 0)).slice(0, 60);
    return settle({ ...state, seen: [...seen].slice(-2000), resolved: [...resolved].slice(-1000), pending: [...pending], history, queue, notice });
  }
  if (action.type === 'hold' && state.active) return state.pinned ? state : { ...state, pinned: true };
  if (action.type === 'pin') return { ...state, pinned: !state.pinned };
  if (action.type === 'replay') {
    const active = state.history.find(item => item.id === action.id);
    if (!active) return state;
    return { ...state, active, leaving: null, phase: 'responding', pinned: true, serial: state.serial + 1 };
  }
  if (action.type === 'presented' && state.active && action.serial === state.serial) {
    return { ...state, active: null, leaving: state.active, phase: 'returning', pinned: false };
  }
  if (action.type === 'returned' && state.phase === 'returning') return settle({ ...state, leaving: null, phase: 'listening' });
  return state;
}
export function readingSeconds(text) {
  return Math.min(75, Math.max(10, Math.ceil(text.trim().split(/\s+/).length / 3) + 4));
}
