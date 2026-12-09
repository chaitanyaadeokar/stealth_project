import { useEffect, useRef, useState } from 'react'
import { tourForPage } from './companion-data.js'
import { answerStudioQuestion, studioFaq } from './studio-faq.js'
import './StudioCompanion.css'
import PanelistCharacter from './PanelistCharacter'

type Mode = 'faq' | 'tour'
type Message = { role: 'user' | 'guide'; text: string }

export default function StudioCompanion() {
  const [open, setOpen] = useState(false)
  const [mode, setMode] = useState<Mode>('faq')
  const [step, setStep] = useState(0)
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const launcher = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLElement>(null)
  const chat = useRef<HTMLDivElement>(null)
  const steps = tourForPage(window.location.pathname, window.location.search || '')
  const current = steps[Math.min(step, steps.length - 1)]

  useEffect(() => {
    if (!open || mode !== 'tour') return
    const target = document.querySelector(current.target)
    if (!(target instanceof HTMLElement)) return
    target.classList.add('companion-tour-focus')
    const rect = target.getBoundingClientRect()
    const guide = panel.current?.getBoundingClientRect()
    const overlaps = guide && rect.right > guide.left && rect.left < guide.right
    const bottom = overlaps ? guide.top - 20 : window.innerHeight - 80
    const space = Math.max(60, bottom - 96)
    const top = 96 + Math.max(0, (space - Math.min(rect.height, space)) / 2)
    window.scrollBy({ top: rect.top - top, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
    return () => target.classList.remove('companion-tour-focus')
  }, [open, mode, current.target, step])

  useEffect(() => {
    if (!open) return
    panel.current?.focus({ preventScroll: true })
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && panel.current?.contains(document.activeElement)) {
        setOpen(false)
        launcher.current?.focus()
      }
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [open])

  useEffect(() => {
    if (open && mode === 'faq' && chat.current) chat.current.scrollTop = chat.current.scrollHeight
  }, [messages, open, mode])

  function close() { setOpen(false); launcher.current?.focus() }
  function ask(value: string) {
    const text = value.trim().slice(0, 500)
    if (!text) return
    setMessages(previous => [...previous, { role: 'user' as const, text }, { role: 'guide' as const, text: answerStudioQuestion(text) }].slice(-20))
    setQuestion('')
  }

  return <aside className="studio-companion" aria-label="Studio guide">
    {open && <section ref={panel} id="studio-guide-panel" className="companion-panel" aria-labelledby="studio-guide-title" tabIndex={-1}>
      <header className="companion-header"><span className="companion-mini-mark" aria-hidden="true">a.</span><div><h2 id="studio-guide-title">Ari, your studio guide</h2><p>Find your way around the studio.</p></div><button type="button" className="companion-close" onClick={close} aria-label="Minimize studio guide">&times;</button></header>
      <div className="companion-tabs" role="group" aria-label="Guide view"><button type="button" aria-pressed={mode === 'faq'} onClick={() => setMode('faq')}>FAQ</button><button type="button" aria-pressed={mode === 'tour'} onClick={() => { setMode('tour'); setStep(0) }}>Show me around</button></div>
      {mode === 'tour' ? <div className="companion-tour"><p className="companion-step">QUICK WALKTHROUGH <span>{step + 1} / {steps.length}</span></p><h3>{current.title}</h3><p>{current.text}</p><div className="companion-step-dots" aria-hidden="true">{steps.map((_, index) => <i key={index} className={index === step ? 'active' : ''} />)}</div><div className="companion-tour-actions"><button type="button" disabled={step === 0} onClick={() => setStep(step - 1)}>Back</button>{step < steps.length - 1 ? <button className="companion-primary" type="button" onClick={() => setStep(step + 1)}>Next step <span aria-hidden="true">&rarr;</span></button> : <button className="companion-primary" type="button" onClick={() => { setMode('faq'); setStep(0) }}>All set <span aria-hidden="true">&#10003;</span></button>}</div></div>
      : <div className="companion-faq">
        <p className="companion-faq-intro">Ask how the studio works, or choose a question.</p>
        <div ref={chat} className="companion-chat" role="log" aria-label="Studio help conversation" aria-live="polite" aria-relevant="additions">
          {messages.map((message, index) => <div key={index} className={`companion-message ${message.role}`}><span>{message.role === 'user' ? 'You' : 'Ari'}</span><p>{message.text}</p></div>)}
        </div>
        <div className="companion-faq-suggestions" aria-label="Common questions">{studioFaq.map(item => <button type="button" key={item.question} onClick={() => ask(item.question)}>{item.question}</button>)}</div>
        <form className="companion-faq-form" onSubmit={event => { event.preventDefault(); ask(question) }}><label htmlFor="studio-help-question">Your question</label><div><input id="studio-help-question" value={question} onChange={event => setQuestion(event.target.value)} placeholder="How do I see both speakers?" maxLength={500} autoComplete="off" /><button type="submit" disabled={!question.trim()}>Ask</button></div></form>
      </div>}
    </section>}
    <button ref={launcher} type="button" className="companion-launcher" onClick={() => { if (open) close(); else setOpen(true) }} aria-expanded={open} aria-controls="studio-guide-panel" aria-label={open ? 'Minimize studio guide' : 'Open studio guide'}>
      <span className={`studio-guide-avatar phase-listening${open && mode === 'tour' ? ' is-guiding' : ''}`} aria-hidden="true"><span className="human-body"><PanelistCharacter /></span></span><span className="companion-launcher-label">{open ? 'Your studio guide' : 'Need a hand?'}<small>{open ? 'Click to minimize' : 'Meet Ari, your studio guide'}</small></span>
    </button>
  </aside>
}
