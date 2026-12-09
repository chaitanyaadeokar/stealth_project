// Presentation-only helpers: no model calls, recording, or generated advice.
export function commentFromEvent(event) {
  if (!event || event.type !== 'reasoning' || ![1, 2].includes(event.mic_id)
    || typeof event.text !== 'string' || !event.text.trim()) return null;
  const timestamp = typeof event.timestamp === 'string' ? event.timestamp : '';
  return {
    id: event.event_id || `${event.mic_id}:${timestamp}:${event.text}`,
    mic: event.mic_id, text: event.text.trim(), timestamp,
    source: typeof event.source_text === 'string' ? event.source_text : '',
  };
}

export function mergeComments(previous, events) {
  const combined = new Map(previous.map(comment => [comment.id, comment]));
  for (const event of events) {
    const comment = commentFromEvent(event);
    if (comment) combined.set(comment.id, comment);
  }
  return Array.from(combined.values())
    .sort((a, b) => (Date.parse(b.timestamp) || 0) - (Date.parse(a.timestamp) || 0))
    .slice(0, 5);
}

export function tourForPage(path, search = '') {
  if (path === '/live' && new URLSearchParams(search).get('view') === 'memory') return [
    { target: '.memory-inspector', title: 'Your shared context', text: 'This view shows the context the system maintains for both speakers. It refreshes automatically every five seconds.' },
    { target: '#memory-turns', title: 'Short-term memory', text: 'Recent committed turns help the system follow the current discussion. A new turn can take a moment to appear.' },
    { target: '#memory-long-term', title: 'Long-term memory', text: 'Stored knowledge and decisions appear here. Expand View memory records to inspect their details.' },
    { target: '#memory-refresh', title: 'Refresh when you need it', text: 'Use this button to request an update. You can keep this tab open alongside your microphone.' },
  ];
  if (/^\/mic\/[12]\/?$/.test(path)) return [
    { target: '#device', title: 'Choose your audio input', text: 'Start with the default microphone, or select an input after allowing microphone access. Each speaker should use a different microphone page.' },
    { target: '#language', title: 'Set your transcription language', text: 'Current behavior keeps local transcription. The Groq options transcribe after each utterance; choose the language that fits your conversation.' },
    { target: '#start', title: 'You control the recording', text: 'Press Start microphone and allow access when you are ready. This walkthrough never turns on your microphone.' },
    { target: '#mode', title: 'Speak on your terms', text: 'Use Open mic for continuous capture, or switch to push to talk. Mute and Stop remain available in the recording controls.' },
    { target: '#transcript', title: 'Follow your words', text: 'Your transcript appears here. Live drafts can change before the spoken turn is finalized.' },
    { target: '#reasoning', title: 'A little context, when it helps', text: 'AI comments and assessments appear here. Open Both microphones to follow both speakers.' },
  ];
  if (path === '/live') return [
    { target: '.speaker-legend', title: 'Two speakers, one discussion', text: 'Purple identifies Microphone 1; green identifies Microphone 2. Keep the recording tabs open while you follow along.' },
    { target: '#conversation', title: 'Read the conversation in order', text: 'Speech appears earliest first. AI comments are attached to the turn they relate to.' },
    { target: '.conversation-panel', title: 'Look behind the assessment', text: 'When an assessment arrives, expand its arrow to inspect scores, quoted evidence, and criteria. Missing evidence is not a complete ethical score.' },
    { target: 'a[href="/live?view=memory"]', title: 'Explore session memory', text: 'This opens a separate memory tab, with room to read short-term context and long-term records.' },
  ];
  return [
    { target: '.mic-grid', title: 'Welcome to your studio', text: 'Choose Microphone 1 for the first speaker and Microphone 2 for the second. Send the other speaker their own microphone link.' },
    { target: '.overview-link', title: 'One place to follow along', text: 'The conversation view brings both speakers and their AI comments together. Recording continues in each microphone tab.' },
    { target: '.app-header nav', title: 'Find your way around', text: 'Studio returns you here. Conversation opens the shared feed, where you can also open system memory.' },
  ];
}
