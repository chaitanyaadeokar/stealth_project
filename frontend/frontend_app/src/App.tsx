import { useEffect, useRef } from 'react'
import { mountMicrophone } from './controllers/mic-client.js'
import { mountLive } from './controllers/live-client.js'
import { mountMemory } from './controllers/memory-client.js'
import './App.css'

function Selection() {
  return <>
    <section className="hero"><p className="eyebrow">Two-person recording</p><h1>Choose your microphone</h1><p>Each input runs on its own pipeline.</p></section>
    <section className="mic-grid">{[1, 2].map(id => <a className="mic-card" href={`/mic/${id}`} key={id}><span>0{id}</span><h2>Microphone {id}</h2><p>Join as the {id === 1 ? 'first' : 'second'} speaker</p></a>)}</section>
  </>
}

function Microphone({ id }: { id: number }) {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (root.current) return mountMicrophone(root.current, String(id))
  }, [id])
  return <div ref={root}>
    <section className="hero"><p className="eyebrow">Active input</p><h1>Microphone {id}</h1><p>Your pipeline is ready for its own audio stream.</p></section>
    <section className="status-card">
      <div><p className="label">Connection</p><p className="status" id="connection" role="status" aria-live="polite">Ready</p></div>
      <button type="button" id="start">Start microphone</button>
      <button type="button" id="stop" disabled>Stop</button>
      <button type="button" id="mute" aria-pressed="false" disabled>Mute</button>
      <button type="button" id="mode" aria-pressed="false">Open mic</button>
      <button type="button" id="ptt" aria-pressed="false" disabled>Hold to talk</button>
      <select id="device" aria-label="Audio input" defaultValue=""><option value="">Default microphone</option></select>
      <meter id="level" aria-label="Microphone level" min="0" max="1" value={0} />
    </section>
    <p id="error" role="alert" hidden />
    <p><a className="back" href="/live" target="_blank" rel="noopener">View both microphones (new tab)</a></p>
    <section className="panels"><div><h2>Transcript</h2><div id="transcript" /></div><div><h2>AI Comments</h2><div id="reasoning" /></div></section>
  </div>
}

function Live() {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!root.current) return
    const stopLive = mountLive(root.current)
    const stopMemory = mountMemory(root.current)
    return () => { stopLive(); stopMemory() }
  }, [])
  return <div ref={root}>
    <section className="hero"><p className="eyebrow">Live Podcast</p><h1>Both microphones</h1>
      <p>One conversation, in time order: earliest first. Keep your microphone tab open to continue recording.</p>
      <p id="live-connection" role="status" aria-live="polite">Connecting</p>
    </section>
    <section className="memory-inspector" aria-labelledby="memory-title">
      <h2 id="memory-title">System memory · testing view</h2>
      <p>Updates every 5 seconds. Only committed turns enter short-term memory, so it may lag the live transcript.</p>
      <button type="button" id="memory-refresh">Refresh memory</button>
      <p id="memory-status" role="status">Loading memory...</p><p id="memory-session" />
      <div className="panels"><article>
        <h3>Short-term memory</h3><p id="memory-config" /><h4>Recent turns</h4><p id="memory-window-source" /><ol id="memory-turns" />
        <h4>Session state</h4><p id="memory-state-source" /><pre id="memory-state" />
        <details><summary>Cache keys and pending writes</summary><pre id="memory-debug" /></details>
      </article><article><h3>Long-term memory</h3><p id="memory-long-term">Loading PostgreSQL long-term memory...</p><pre id="memory-long-records" /></article></div>
    </section>
    <p id="live-empty">Waiting for speech from either microphone...</p>
    <section id="conversation" aria-label="Conversation in timestamp order" aria-live="polite" />
  </div>
}

function App() {
  const path = window.location.pathname.replace(/\/$/, '') || '/'
  const mic = /^\/mic\/([12])$/.exec(path)
  const title = mic ? `Microphone ${mic[1]}` : path === '/live' ? 'Both microphones' : 'Choose your microphone'
  useEffect(() => { document.title = `${title} - Podcast Studio` }, [title])
  return <main className="shell"><a className="brand" href="/">Podcast Studio</a>
    {mic ? <Microphone id={Number(mic[1])} /> : path === '/live' ? <Live /> : path === '/' ? <Selection /> : <section className="hero"><h1>Page not found</h1><a className="back" href="/">Choose your microphone</a></section>}
  </main>
}

export default App
