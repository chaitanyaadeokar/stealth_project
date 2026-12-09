import { useEffect, useRef } from 'react'
import { mountMicrophone } from './controllers/mic-client.js'
import { mountLive } from './controllers/live-client.js'
import { mountMemory } from './controllers/memory-client.js'
import './App.css'
import StudioCompanion from './components/StudioCompanion'
import PanelistPage from './components/PanelistPage'
import DashboardIllustration from './components/DashboardIllustration'
import './Presentation.css'

type IconName = 'mic' | 'grid' | 'conversation' | 'arrow' | 'spark' | 'memory' | 'sliders' | 'refresh' | 'check'
function Icon({ name, className = '' }: { name: IconName; className?: string }) {
  const paths: Record<IconName, string> = {
    mic: 'M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3ZM5 10v2a7 7 0 0 0 14 0v-2M12 19v3M8 22h8',
    grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
    conversation: 'M21 11a8 8 0 0 1-8 8H5l-4 3V11a8 8 0 0 1 8-8h4a8 8 0 0 1 8 8ZM6 9h10M6 13h7',
    arrow: 'M5 12h14M13 6l6 6-6 6',
    spark: 'm12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3Z',
    memory: 'M5 4h14v16H5zM8 8h8M8 12h8M8 16h4M2 8h3M2 16h3M19 8h3M19 16h3',
    sliders: 'M4 7h16M4 17h16M8 4v6M16 14v6',
    refresh: 'M20 7a8 8 0 1 0 0 10M20 3v5h-5',
    check: 'm5 12 4 4L19 6',
  }
  return <svg className={`icon ${className}`} width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]} /></svg>
}

function Selection() {
  return <div className="dashboard-home">
    <section className="welcome-banner" aria-labelledby="welcome-title">
      <div className="hero"><p className="eyebrow">A little perspective. A better conversation.</p><h1 id="welcome-title">Good conversations<br />start here.</h1>
        <p>Bring your ideas. Choose a speaker input, start the conversation, and let Ari follow along with useful context.</p>
        <div className="welcome-actions"><a className="button button-primary" href="#speaker-choices">Join the studio<Icon name="arrow" /></a><a className="welcome-secondary" href="/live">Just following along?<Icon name="arrow" /></a></div>
        <div className="welcome-capabilities"><span><Icon name="conversation" />Live transcription</span><span><Icon name="spark" />Ethical insights</span><span><Icon name="memory" />Shared context</span></div>
      </div>
      <div className="welcome-host welcome-podcast-scene"><DashboardIllustration /></div>
    </section>
    <div className="section-heading speaker-section-heading"><div><p className="eyebrow">Your seat at the table</p><h2>Choose your microphone</h2></div><span className="quiet-label">One speaker per input</span></div>
    <section className="mic-grid" id="speaker-choices" aria-label="Choose a speaker input">{[1, 2].map(id => <a className={`mic-card speaker-${id}`} href={`/mic/${id}`} key={id}>
      <div className="card-top"><span className="icon-tile"><Icon name="mic" /></span><span className="speaker-tag">SPEAKER 0{id}</span></div>
      <h2>Microphone {id}</h2><p>{id === 1 ? 'Take the first seat and bring your point of view.' : 'Join the second seat and add another perspective.'}</p>
      <div className="card-bottom"><span>Join as Speaker {id}</span><Icon name="arrow" /></div>
    </a>)}</section>
    <section className="studio-destinations" aria-label="Explore your studio">
      <a className="overview-link" href="/live"><span className="overview-icon"><Icon name="conversation" /></span><span><strong>The shared conversation</strong><span>Both speakers. One chronological feed.</span></span><Icon name="arrow" /></a>
      <a className="destination-card destination-insights" href="/live?view=panelist"><span className="overview-icon"><Icon name="spark" /></span><span><strong>A perspective from Ari</strong><span>AI comments, assessments, and evidence.</span></span><Icon name="arrow" /></a>
      <a className="destination-card destination-memory" href="/live?view=memory"><span className="overview-icon"><Icon name="memory" /></span><span><strong>Context that connects</strong><span>Explore short-term and long-term memory.</span></span><Icon name="arrow" /></a>
    </section>
    <section className="workflow" aria-label="How the studio works"><div><span className="step-number">01</span><h3>Make yourself heard</h3><p>Select your audio device and language, then start when you are ready.</p></div><div><span className="step-number">02</span><h3>Let the discussion flow</h3><p>Speak naturally and follow the transcript as your ideas develop.</p></div><div><span className="step-number">03</span><h3>Look a little deeper</h3><p>Read the AI perspective and open the existing evaluation tables for the details.</p></div></section>
  </div>
}

const transcriptionLanguages = [
  ['hi', 'Hindi'], ['en', 'English'], ['as', 'Assamese'], ['bn', 'Bengali'],
  ['gu', 'Gujarati'], ['kn', 'Kannada'], ['ml', 'Malayalam'], ['mr', 'Marathi'],
  ['ne', 'Nepali'], ['pa', 'Punjabi'], ['ta', 'Tamil'], ['te', 'Telugu'], ['ur', 'Urdu'],
  ['ar', 'Arabic'], ['zh', 'Chinese'], ['fr', 'French'], ['de', 'German'],
  ['id', 'Indonesian'], ['it', 'Italian'], ['ja', 'Japanese'], ['ko', 'Korean'],
  ['pt', 'Portuguese'], ['ru', 'Russian'], ['es', 'Spanish'], ['th', 'Thai'], ['vi', 'Vietnamese'],
]

function Microphone({ id }: { id: number }) {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (root.current) return mountMicrophone(root.current, String(id))
  }, [id])
  return <div ref={root} className={`microphone-workspace speaker-${id}`}>
    <section className="hero"><p className="eyebrow">Recording studio <span className="breadcrumb-separator">/</span> Speaker 0{id}</p>
      <h1>Microphone {id}</h1><p>Choose your input, start recording, and follow your words and AI comments below.</p>
    </section>
    <section className="status-card" aria-label="Microphone controls">
      <div className="control-heading"><div className="control-title"><span className="icon-tile"><Icon name="mic" /></span><div><h2>Audio input</h2><p>Manage your microphone and recording mode.</p></div></div>
        <div className="connection-status"><span className="label">Connection</span><span className="status" id="connection" role="status" aria-live="polite">Ready</span></div>
      </div>
      <div className="recording-controls">
        <div className="button-group"><button type="button" id="start" className="button button-primary">Start microphone</button><button type="button" id="stop" className="button" disabled>Stop</button></div>
        <div className="button-group"><button type="button" id="mute" className="button" aria-pressed="false" disabled>Mute</button><button type="button" id="mode" className="button" aria-pressed="false">Open mic</button><button type="button" id="ptt" className="button" aria-pressed="false" disabled>Hold to talk</button></div>
      </div>
      <div className="input-settings"><div className="device-field"><label htmlFor="device">Input device</label><select id="device" defaultValue=""><option value="">Default microphone</option></select></div>
        <div className="device-field"><label htmlFor="language">Transcription language</label><select id="language" defaultValue="local">
          <option value="local">Current behavior</option>
          <optgroup label="Groq · transcript after each utterance">
            <option value="auto">Auto-detect</option><option value="hinglish">Hinglish</option>
            {transcriptionLanguages.map(([code, label]) => <option key={code} value={code}>{label}</option>)}
          </optgroup>
        </select></div>
        <div className="level-field"><label htmlFor="level">Input level</label><meter id="level" min="0" max="1" value={0} /><span>Audio activity</span></div>
        <p className="control-hint"><Icon name="sliders" />Switch to push to talk for more control. Hold space to speak.</p>
      </div>
    </section>
    <p id="error" role="alert" hidden />
    <div className="workspace-toolbar"><span className="quiet-label">Your microphone feed</span><a className="back" href="/live" target="_blank" rel="noopener">View both microphones (new tab)<Icon name="arrow" /></a></div>
    <section className="panels">
      <article className="feed-panel"><header className="panel-heading"><span className="panel-icon"><Icon name="conversation" /></span><div><h2>Transcript</h2><p>Your words, as they happen</p></div><span className="small-tag">MIC {id}</span></header><div id="transcript" className="feed-content" data-empty="Your transcript will appear here when you start speaking." /></article>
      <article className="feed-panel"><header className="panel-heading"><span className="panel-icon"><Icon name="spark" /></span><div><h2>AI Comments</h2><p>Context and insights from your discussion</p></div></header><div id="reasoning" className="feed-content" data-empty="Comments and assessments will appear here as the conversation develops." /></article>
    </section>
  </div>
}

function Live() {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (root.current) return mountLive(root.current)
  }, [])
  return <div ref={root}>
    <section className="hero"><p className="eyebrow">Conversation workspace</p><h1>Both microphones</h1>
      <p>One conversation, in time order: earliest first. Keep your microphone tab open to continue recording.</p>
    </section>
    <div className="live-toolbar"><div className="speaker-legend"><span><i className="speaker-dot" />Microphone 1</span><span><i className="speaker-dot second" />Microphone 2</span></div><p id="live-connection" role="status" aria-live="polite">Connecting</p>
      <a className="back" href="/live?view=memory" target="_blank" rel="noopener"><Icon name="memory" />System memory (new tab)<Icon name="arrow" /></a>
    </div>
      <section className="conversation-panel" aria-labelledby="conversation-title"><div className="section-heading"><h2 id="conversation-title">Conversation feed</h2><span className="quiet-label">Chronological order</span></div>
        <div id="live-empty" className="empty-state"><span className="empty-icon"><Icon name="conversation" /></span><h3>The conversation starts here</h3><p>Waiting for speech from either microphone. Transcripts and insights will appear together in this feed.</p><a className="back" href="/">Choose a microphone<Icon name="arrow" /></a></div>
        <section id="conversation" aria-label="Conversation in timestamp order" aria-live="polite" />
      </section>
  </div>
}

function Memory() {
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (root.current) return mountMemory(root.current)
  }, [])
  return <div ref={root}>
      <section className="hero"><h1 id="memory-title">System memory</h1>
        <p>Shared context across both speakers. Refreshes every 5 seconds.</p>
      </section>
      <section className="memory-inspector" aria-labelledby="memory-title">
        <header className="memory-heading"><p id="memory-status" role="status">Loading memory...</p><button type="button" id="memory-refresh" className="icon-button" aria-label="Refresh memory" title="Refresh memory"><Icon name="refresh" /></button></header>
        <p id="memory-session" />
        <div className="panels"><article>
          <h2>Short-term memory</h2><p id="memory-config" /><h3>Recent turns</h3><p id="memory-window-source" /><ol id="memory-turns" />
          <details className="memory-detail"><summary>Session state</summary><p id="memory-state-source" /><pre id="memory-state" /></details>
          <details className="memory-detail"><summary>Cache keys and pending writes</summary><pre id="memory-debug" /></details>
          <p className="memory-note">Only committed turns enter short-term memory; it may lag the live transcript.</p>
        </article><article><h2>Long-term memory</h2><p id="memory-long-term">Loading PostgreSQL long-term memory...</p><details className="memory-detail"><summary>View memory records</summary><pre id="memory-long-records" /></details></article></div>
      </section>
  </div>
}

function App() {
  const path = window.location.pathname.replace(/\/$/, '') || '/'
  const mic = /^\/mic\/([12])$/.exec(path)
  const isLive = path === '/live'
  const isPanelist = isLive && new URLSearchParams(window.location.search).get('view') === 'panelist'
  const isMemory = isLive && new URLSearchParams(window.location.search).get('view') === 'memory'
  const title = isPanelist ? 'AI panelist' : mic ? `Microphone ${mic[1]}` : isMemory ? 'System memory' : isLive ? 'Both microphones' : 'Choose your microphone'
  useEffect(() => { document.title = `${title} - Podcast Studio` }, [title])
  return <div className={`app-layout presentation-app${isPanelist ? ' panelist-layout' : ''}`} >
    <a href="#workspace" className="skip-link">Skip to workspace</a>
    <header className="app-header"><div className="header-inner"><a className="brand" href="/" aria-label="Podcast Studio home"><span className="brand-mark" aria-hidden="true"><i /><i /><i /><i /><i /></span>Podcast<span className="brand-light">Studio</span></a>
      <nav aria-label="Main navigation"><a href="/" target={mic ? '_blank' : undefined} rel="noopener" aria-current={path === '/' ? 'page' : undefined}><Icon name="grid" />Studio</a><a href="/live" target={mic ? '_blank' : undefined} rel="noopener" title={mic ? 'Opens in a new tab to keep your microphone recording' : undefined} aria-current={isLive && !isMemory && !isPanelist ? 'page' : undefined}><Icon name="conversation" />Conversation</a><a href="/live?view=panelist" target={mic ? '_blank' : undefined} rel="noopener" title={mic ? 'Opens in a new tab to keep your microphone recording' : undefined} aria-current={isPanelist ? 'page' : undefined}><Icon name="spark" />AI panelist</a><a href="/live?view=memory" target={mic ? '_blank' : undefined} rel="noopener" aria-current={isMemory ? 'page' : undefined}><Icon name="memory" />Memory</a></nav>
      <span className="workspace-label"><span />Your discussion studio</span>
    </div></header>
    <main className="shell" id="workspace">
      {isPanelist ? <PanelistPage /> : mic ? <Microphone id={Number(mic[1])} /> : isMemory ? <Memory /> : isLive ? <Live /> : path === '/' ? <Selection /> : <section className="hero"><h1>Page not found</h1><a className="back" href="/">Choose your microphone</a></section>}
    </main>
    {!isPanelist && <StudioCompanion />}
    <footer className="app-footer"><span>Podcast Studio</span><span>Real-time transcription. Thoughtful conversation.</span></footer>
  </div>
}

export default App
