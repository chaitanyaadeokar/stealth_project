import { useEffect, useReducer, useRef } from 'react'
import { initialPanelistState, panelistReducer, readingSeconds } from './panelist-state.js'
import { usePanelistFeed } from './usePanelistFeed'
import { renderCommentMarkdown } from '../controllers/comment-markdown.js'
import { renderDecisionTrail } from '../controllers/decision-trail.js'
import { renderPanelistAssessment } from './panelist-assessment.js'
import './PanelistPage.css'
import PanelistCharacter from './PanelistCharacter'

type Response = { id: string; text: string; mic: number; timestamp: string; source: string; assessment: Record<string, unknown> | null; trail: Record<string, unknown> | null }
function ResponseBody({ response, onInspect }: { response: Response; onInspect: (action: { type: string }) => void }) {
  const node = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const target = node.current
    if (!target) return
    target.replaceChildren(renderCommentMarkdown(response.text))
    if (response.assessment) target.append(renderPanelistAssessment(response.assessment))
    if (response.trail) target.append(renderDecisionTrail(response.trail, null))
    const inspect = (event: Event) => {
      if (event.target instanceof HTMLDetailsElement && event.target.open) onInspect({ type: 'hold' })
    }
    target.addEventListener('toggle', inspect, true)
    return () => { target.removeEventListener('toggle', inspect, true); target.replaceChildren() }
  }, [response, onInspect])
  return <div ref={node} className="panelist-comment-content" />
}
function timeLabel(timestamp: string) {
  return Number.isNaN(Date.parse(timestamp)) ? 'Recent turn' : new Date(timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

export default function PanelistPage() {
  const [state, dispatch] = useReducer(panelistReducer, undefined, initialPanelistState)
  const connection = usePanelistFeed(dispatch)
  const active = (state.active || state.leaving) as Response | null
  const phase = state.phase
  const titles: Record<string, string> = { listening: 'Here to listen.', analyzing: 'A moment to consider.', responding: 'Another perspective.', returning: 'Back to the conversation.' }
  const labels: Record<string, string> = { listening: 'Listening', analyzing: 'Awaiting analysis', responding: 'Responding', returning: 'Listening' }
  const connected = ['live', 'polling'].includes(connection)
  return <div className={`panelist-page phase-${phase}`}>
    <header className="panelist-masthead"><span className="panelist-kicker">THE THIRD PERSPECTIVE</span><span className={`panelist-connection ${connected ? 'is-connected' : ''}`} role="status"><i />{connection === 'live' ? 'Live conversation' : connection === 'polling' ? 'Connected via feed refresh' : connection === 'connecting' ? 'Connecting to conversation' : 'Reconnecting to conversation'}</span></header>
    <section className="panelist-introduction"><p className="panelist-kicker">AI PANELIST <span>/</span> STUDIO 03</p><h1>{titles[phase]}</h1><p>A considered voice at the table. Following the discussion, offering a perspective when it matters.</p></section>
    <section className="panelist-stage" aria-label="Virtual AI panelist">
      <div className="host-position"><div className="human-body"><PanelistCharacter /></div><div className="host-caption"><span className="host-name">Ari</span><span className="host-state" role="status" aria-live="polite">{labels[phase]}</span></div></div>
      {phase === 'analyzing' && <p className="panelist-processing">Considering {state.pending.length === 1 ? 'the latest spoken turn' : `${state.pending.length} spoken turns`}<span className="analysis-ticks" aria-hidden="true"><i /><i /><i /></span></p>}
      {active && <article key={state.serial} className="panelist-response" aria-labelledby="panelist-response-title">
        <header><div><p className="panelist-kicker">FROM THE PANEL</p><h2 id="panelist-response-title">A perspective on the discussion</h2></div><button type="button" className="panelist-icon-button" onClick={() => dispatch({ type: 'presented', serial: state.serial })} aria-label="Return panelist to listening">&times;</button></header>
        <div className="panelist-response-meta"><span>In response to Microphone {active.mic}</span><time dateTime={active.timestamp}>{timeLabel(active.timestamp)}</time></div>
        <ResponseBody response={active} onInspect={dispatch} />
        {active.source && <details className="panelist-source"><summary>Related spoken turn</summary><p>{active.source}</p></details>}
        <footer><span>{state.pinned ? 'Held open for reading' : 'Returns to listening after reading'}</span><button type="button" aria-pressed={state.pinned} onClick={() => dispatch({ type: 'pin' })}>{state.pinned ? 'Resume presentation' : 'Keep open'}</button></footer>
        {phase === 'responding' && <span className="panelist-reading-clock" aria-hidden="true" style={{ animationDuration: `${readingSeconds(active.text)}s`, animationPlayState: state.pinned ? 'paused' : 'running' }} onAnimationEnd={event => { if (event.animationName === 'panelist-reading' && !state.pinned) dispatch({ type: 'presented', serial: state.serial }) }} />}
      </article>}
      {phase === 'returning' && <span className="panelist-return-clock" aria-hidden="true" onAnimationEnd={event => { if (event.animationName === 'panelist-return') dispatch({ type: 'returned' }) }} />}
    </section>
    <div className="panelist-session-note"><span>01 / MICROPHONE 1 <b /> 02 / MICROPHONE 2</span><p>Keep your microphone tabs open. This page follows the shared feed.</p></div>
    {state.notice && <p className="panelist-notice" role="status">{state.notice}</p>}
    <section className="panelist-history" aria-labelledby="panelist-history-title"><header><div><p className="panelist-kicker">THE CONVERSATION, CONTINUED</p><h2 id="panelist-history-title">Previous perspectives <span>{state.history.length.toString().padStart(2, '0')}</span></h2></div><a href="/live">Full conversation &rarr;</a></header>
      {!state.history.length ? <p className="panelist-history-empty">AI comments will be saved here as they arrive. Existing comments appear in history without replaying automatically.</p> : <ol>{state.history.map((comment: Response) => <li key={comment.id}><button type="button" onClick={() => dispatch({ type: 'replay', id: comment.id })}><span className="panelist-history-time">{timeLabel(comment.timestamp)} <small>MIC {comment.mic}</small></span><span>{comment.text.replace(/\*\*/g, '').slice(0, 220)}{comment.text.length > 220 ? '...' : ''}</span><span className="panelist-history-action">Read response<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6" /></svg></span></button></li>)}</ol>}
    </section>
    <p className="panelist-disclosure">A virtual panelist presenting AI-generated analysis. Character animation is visual; no voice or microphone is activated on this page.</p>
  </div>
}
