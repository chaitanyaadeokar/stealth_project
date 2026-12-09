import { renderDecisionTrail } from './decision-trail.js';
import { renderCommentMarkdown } from './comment-markdown.js';

export function mountMicrophone(root, mic) {
  let disposed = false;
  const listeners = [];
  function listen(target, type, handler) {
    target.addEventListener(type, handler);
    listeners.push(() => target.removeEventListener(type, handler));
  }
  const $ = (selector) => root.querySelector(selector);
  const languageSelect = $('#language');
  let muted = false, openMic = true, talking = false, running = false, busy = false;
  let stream, context, source, processor, socket;
  let pipelineStarted = false;
  let partialRow, partialId;
  const settledUtterances = new Map();
  let resampler;
  let pendingNetworkAudio = new Float32Array(0);
  let flushRequestId = 0;
  const flushRequests = new Map();
  let audioSinceFlush = false;
  const TARGET_SAMPLE_RATE = 16000;
  const NETWORK_FRAME_SAMPLES = 3200;

  class StreamingResampler {
    constructor(sourceRate, targetRate) {
      this.ratio = sourceRate / targetRate;
      this.tail = new Float32Array(0);
      this.position = 0;
    }

    push(input) {
      if (!input.length) return new Float32Array(0);
      const samples = new Float32Array(this.tail.length + input.length);
      samples.set(this.tail);
      samples.set(input, this.tail.length);
      const output = [];
      let position = this.position;
      while (position + 1 < samples.length) {
        const index = Math.floor(position);
        const fraction = position - index;
        output.push(
          samples[index] + (samples[index + 1] - samples[index]) * fraction,
        );
        position += this.ratio;
      }
      const keepIndex = Math.min(Math.floor(position), samples.length - 1);
      this.tail = samples.slice(keepIndex);
      this.position = position - keepIndex;
      return Float32Array.from(output);
    }
  }

  function sendAudio(audio) {
    if (audio.length) audioSinceFlush = true;
    const combined = new Float32Array(pendingNetworkAudio.length + audio.length);
    combined.set(pendingNetworkAudio);
    combined.set(audio, pendingNetworkAudio.length);
    let offset = 0;
    while (
      combined.length - offset >= NETWORK_FRAME_SAMPLES
      && socket?.readyState === WebSocket.OPEN
    ) {
      socket.send(combined.slice(offset, offset + NETWORK_FRAME_SAMPLES).buffer);
      audioSinceFlush = true;
      offset += NETWORK_FRAME_SAMPLES;
    }
    pendingNetworkAudio = combined.slice(offset);
  }

  function flushPendingAudio() {
    if (pendingNetworkAudio.length && socket?.readyState === WebSocket.OPEN) {
      socket.send(pendingNetworkAudio.buffer);
      audioSinceFlush = true;
    }
    pendingNetworkAudio = new Float32Array(0);
  }

  function requestAudioFlush() {
    if (socket?.readyState !== WebSocket.OPEN || !audioSinceFlush) {
      return Promise.resolve();
    }
    flushPendingAudio();
    audioSinceFlush = false;
    const requestId = String(++flushRequestId);
    return new Promise((resolve) => {
      const timeout = setTimeout(() => {
        flushRequests.delete(requestId);
        resolve();
      }, 5000);
      flushRequests.set(requestId, () => {
        clearTimeout(timeout);
        resolve();
      });
      socket.send(JSON.stringify({ action: 'flush', request_id: requestId }));
    });
  }

  function handleAudio(audio) {
    const rms = Math.sqrt(
      audio.reduce((sum, value) => sum + value * value, 0) / audio.length,
    );
    $('#level').value = Math.min(1, rms * 4);
    if (!running || muted || (!openMic && !talking)) return;
    sendAudio(resampler.push(audio));
  }

  function showError(error) {
    if (disposed) return;
    $('#error').textContent = error.message || String(error);
    $('#error').hidden = false;
  }
  function updateControls() {
    if (disposed) return;
    $('#start').disabled = busy || running;
    $('#stop').disabled = busy || !running;
    $('#device').disabled = busy;
    if (languageSelect) languageSelect.disabled = busy || running;
    $('#mute').disabled = busy || !running;
    $('#mute').textContent = muted ? 'Unmute' : 'Mute';
    $('#mute').setAttribute('aria-pressed', String(muted));
    $('#mode').textContent = openMic ? 'Open mic' : 'Push to talk';
    $('#mode').setAttribute('aria-pressed', String(!openMic));
    $('#ptt').disabled = busy || !running || openMic || muted;
    $('#ptt').setAttribute('aria-pressed', String(talking));
  }
  function setTalking(value) {
    const wasTalking = talking;
    talking = value && running && !openMic && !muted;
    if (wasTalking && !talking) void requestAudioFlush();
    updateControls();
  }
  async function controlPipeline(action, keepalive = false) {
    const language = languageSelect?.value;
    const query = action === 'start' && language && language !== 'local'
      ? '?language=' + encodeURIComponent(language) : '';
    const response = await fetch('/api/mics/' + mic + '/' + action + query, { method: 'POST', keepalive });
    if (!response.ok) {
      const body = await response.json?.().catch(() => null);
      throw new Error(typeof body?.detail === 'string' ? body.detail : 'Could not ' + action + ' microphone (' + response.status + '). Please retry.');
    }
  }
  function addEvent(event) {
    if (disposed) return;
    if (event.type === 'reasoning' && event.text?.trim()
      && typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
      window.dispatchEvent(new CustomEvent('podcast:comment', { detail: event }));
    }

    if (event.type === 'error') return showError(new Error(event.text));
    if (event.type === 'status') { $('#connection').textContent = event.text; return; }
    const assessment = event.ethical_evaluation;
    const transcript = settledUtterances.get(event.source_event_id);
    if (assessment && transcript && !transcript.children.length) {
      const score = document.createElement('span');
      score.className = 'utterance-score';
      if (typeof assessment.ethical_score === 'number') {
        score.textContent = ` \u00b7 Ethical score ${assessment.ethical_score.toFixed(2)} / 100`;
      } else if (typeof assessment.partial_score?.value === 'number') {
        score.textContent = ` \u00b7 ${assessment.score_version === '2.0' ? 'Points earned' : 'Partial ethical score'} ${assessment.partial_score.value.toFixed(2)} / 100`;
      } else if (assessment.score_status === 'insufficient_evidence_coverage') {
        score.textContent = ' \u00b7 Ethical score unavailable: insufficient evidence';
      } else {
        score.textContent = ` \u00b7 ${assessment.summary}`;
      }
      transcript.append(score);
      if (event.type === 'ethics.assessed' && event.decision_trail) {
        transcript.append(renderDecisionTrail(event.decision_trail, assessment));
      }
    }
    if (event.type === 'ethics.assessed') return;
    const row = document.createElement(event.type.startsWith('transcript.') ? 'div' : 'p');
    const time = new Date(event.timestamp).toLocaleTimeString();
    const source = event.source_text ? 'For “' + event.source_text + '” — ' : '';
    row.textContent = event.speaker + ' · ' + time + ' — ' + source + event.text;
    if (event.type.startsWith('transcript.')) {
      const id = event.event_id;
      if (id && settledUtterances.has(id)) return;
      if (event.type === 'transcript.partial') {
        if (partialRow && partialId !== id) {
          partialRow.remove();
          partialRow = undefined;
        }
        if (!partialRow) {
          partialRow = row;
          partialId = id;
          partialRow.className = 'transcript-partial';
          $('#transcript').prepend(partialRow);
        } else {
          partialRow.textContent = row.textContent;
        }
        return;
      }
      if (id) settledUtterances.set(id, null);
      if (partialRow && partialId === id) {
        if (event.type === 'transcript.discarded') partialRow.remove();
        else {
          partialRow.textContent = row.textContent;
          partialRow.className = '';
          if (id) settledUtterances.set(id, partialRow);
        }
        partialRow = undefined;
        partialId = undefined;
      } else if (event.type === 'transcript.final') {
        if (id) settledUtterances.set(id, row);
        $('#transcript').prepend(row);
      }
      return;
    }
    if (event.decision_trail) {
      const comment = document.createElement('article');
      row.textContent = event.speaker + ' · ' + time + ' — ' + source;
      comment.append(renderDecisionTrail(event.decision_trail, assessment), row, renderCommentMarkdown(event.text));
      $('#reasoning').prepend(comment);
    } else {
      $('#reasoning').prepend(row);
    }
  }
  function connectSocket() {
    if (disposed) return Promise.reject(new Error('Microphone view closed'));
    if (socket?.readyState === WebSocket.OPEN) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const connection = new WebSocket((location.protocol === 'https:' ? 'wss' : 'ws') + '://' + location.host + '/ws/mic/' + mic);
      socket = connection;
      const timeout = setTimeout(() => {
        reject(new Error('Connection timed out. Please retry.'));
        connection.close();
      }, 10000);
      connection.onopen = () => { clearTimeout(timeout); resolve(); };
      connection.onerror = () => { clearTimeout(timeout); reject(new Error('Could not connect to the server. Please retry.')); };
      connection.onclose = () => {
        clearTimeout(timeout);
        reject(new Error('Connection closed. Please retry.'));
        if (socket === connection) {
          pipelineStarted = false;
          partialRow?.remove();
          partialRow = undefined;
          partialId = undefined;
          if (running) {
            void stop().then(() => showError(new Error('Connection lost. Start the microphone to reconnect.')));
          }
        }
      };
      connection.onmessage = (message) => {
        if (socket !== connection) return;
        try {
          const event = JSON.parse(message.data);
          if (event.type === 'audio.flushed') {
            const resolve = flushRequests.get(event.request_id);
            flushRequests.delete(event.request_id);
            resolve?.();
            return;
          }
          addEvent(event);
        }
        catch { showError(new Error('Received an unreadable server message.')); }
      };
    });
  }
  async function releaseAudio(closeSocket = true) {
    running = false;
    talking = false;
    if (closeSocket && socket) {
      const previousSocket = socket;
      socket = undefined;
      previousSocket.close();
    }
    if (processor) {
      processor.onaudioprocess = null;
      if (processor.port) {
        processor.port.onmessage = null;
        processor.port.close();
      }
      processor.disconnect();
      processor = undefined;
    }
    source?.disconnect();
    source = undefined;
    stream?.getTracks().forEach((track) => track.stop());
    stream = undefined;
    const previousContext = context;
    context = undefined;
    if (previousContext && previousContext.state !== 'closed') await previousContext.close();
    resampler = undefined;
    pendingNetworkAudio = new Float32Array(0);
    audioSinceFlush = false;
    $('#level').value = 0;
  }
  async function stop() {
    busy = true;
    running = false;
    updateControls();
    try {
      await requestAudioFlush();
      if (pipelineStarted) { await controlPipeline('stop'); pipelineStarted = false; }
      await releaseAudio(false);
      $('#connection').textContent = 'Stopped';
    } catch (error) { showError(error); }
    finally { busy = false; updateControls(); }
  }
  async function start() {
    if (disposed || busy || running) return;
    busy = true;
    $('#error').hidden = true;
    $('#connection').textContent = 'Connecting';
    updateControls();
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Microphone access requires HTTPS or localhost and a supported browser.');
      // Resume during the button gesture so browsers allow audio processing.
      context = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE, latencyHint: 'interactive' });
      await context.resume();
      if (disposed) return;
      const deviceId = $('#device').value;
      const acquiredStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
          channelCount: { ideal: 1 },
          echoCancellation: { ideal: true },
          noiseSuppression: { ideal: true },
          autoGainControl: { ideal: true },
        },
      });
      if (disposed) { acquiredStream.getTracks().forEach(track => track.stop()); return; }
      stream = acquiredStream;
      source = context.createMediaStreamSource(stream);
      if (context.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
        await context.audioWorklet.addModule('/static/js/pcm-capture.js');
        processor = new AudioWorkletNode(context, 'pcm-capture');
        processor.port.onmessage = (event) => handleAudio(event.data);
      } else {
        processor = context.createScriptProcessor(2048, 1, 1);
        processor.onaudioprocess = (event) => {
          handleAudio(event.inputBuffer.getChannelData(0));
        };
      }
      if (disposed) return;
      resampler = new StreamingResampler(context.sampleRate, TARGET_SAMPLE_RATE);
      pendingNetworkAudio = new Float32Array(0);
      audioSinceFlush = false;
      await connectSocket();
      if (disposed) return;
      await controlPipeline('start');
      if (disposed) { await controlPipeline('stop', true); return; }
      pipelineStarted = true;
      if (socket.readyState !== WebSocket.OPEN) throw new Error('Connection closed. Please retry.');
      source.connect(processor);
      processor.connect(context.destination);
      running = true;
      $('#connection').textContent = 'Live';
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        if (disposed) return;
        $('#device').replaceChildren(new Option('Default microphone', ''));
        devices.filter((device) => device.kind === 'audioinput').forEach((device) => $('#device').add(new Option(device.label || 'Microphone', device.deviceId)));
        $('#device').value = deviceId;
      } catch { /* Recording can continue without a device list. */ }
    } catch (error) {
      if (!disposed) await stop();
      await releaseAudio();
      if (!disposed) $('#connection').textContent = 'Unavailable';
      showError(error);
    } finally { busy = false; updateControls(); }
  }
  listen($('#start'), 'click', start);
  listen($('#stop'), 'click', stop);
  listen($('#mute'), 'click', () => {
    muted = !muted;
    setTalking(false);
    if (muted) void requestAudioFlush();
  });
  listen($('#mode'), 'click', () => { openMic = !openMic; setTalking(false); });
  listen($('#ptt'), 'pointerdown', (event) => {
    if (event.button !== 0 || $('#ptt').disabled) return;
    event.preventDefault();
    $('#ptt').setPointerCapture(event.pointerId);
    setTalking(true);
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) listen($('#ptt'), name, () => setTalking(false));
  listen(window, 'keydown', (event) => {
    const typing = event.target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'A'].includes(event.target.tagName);
    if (event.code !== 'Space' || !running || openMic || typing) return;
    event.preventDefault();
    setTalking(true);
  });
  listen($('#ptt'), 'keydown', (event) => {
    if (!['Space', 'Enter'].includes(event.code)) return;
    event.preventDefault();
    setTalking(true);
  });
  listen(window, 'keyup', (event) => { if (['Space', 'Enter'].includes(event.code)) setTalking(false); });
  listen(window, 'blur', () => setTalking(false));
  listen($('#device'), 'change', async () => {
    if (!running || busy) return;
    await stop();
    await start();
  });
  listen(window, 'pagehide', dispose);
  updateControls();

  function dispose() {
    if (disposed) return;
    disposed = true;
    listeners.forEach(remove => remove());
    for (const resolve of flushRequests.values()) resolve();
    flushRequests.clear();
    if (pipelineStarted) {
      pipelineStarted = false;
      void controlPipeline('stop', true).catch(() => {});
    }
    void releaseAudio(true);
  }
  return dispose;
}
