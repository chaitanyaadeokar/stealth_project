import { useEffect, useState } from 'react'

type FeedEvent = { [key: string]: unknown }
type Sink = (action: { type: string; events: FeedEvent[]; present: boolean }) => void

export function usePanelistFeed(dispatch: Sink) {
  const [connection, setConnection] = useState('connecting')
  useEffect(() => {
    let closed = false
    let ready = false
    let busy = false
    let socket: WebSocket | undefined
    let reconnect: number | undefined
    let buffer: FeedEvent[] = []
    const abort = new AbortController()
    function ingest(events: FeedEvent[], present: boolean) {
      if (!closed) dispatch({ type: 'events', events, present })
    }
    async function refresh() {
      if (busy || closed) return
      busy = true
      try {
        const response = await fetch('/api/live', { cache: 'no-store', signal: abort.signal })
        if (!response.ok) throw new Error('Feed unavailable')
        const events = await response.json()
        if (!Array.isArray(events)) throw new Error('Invalid feed')
        if (closed) return
        ingest(events, ready)
        if (!ready) {
          ready = true
          ingest(buffer, true)
          buffer = []
        }
        setConnection(socket?.readyState === WebSocket.OPEN ? 'live' : 'polling')
      } catch { if (!closed) setConnection('reconnecting') }
      finally { busy = false }
    }
    function connect() {
      if (closed) return
      socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/mic/0`)
      socket.onopen = () => { if (!closed && ready) setConnection('live') }
      socket.onmessage = message => {
        if (closed) return
        try {
          const event = JSON.parse(message.data)
          if (ready) ingest([event], true)
          else buffer = [...buffer, event].slice(-200)
        } catch { /* A malformed event must not interrupt presentation. */ }
      }
      socket.onerror = () => { if (!closed) setConnection('reconnecting') }
      socket.onclose = () => {
        if (!closed) { void refresh(); reconnect = window.setTimeout(connect, 2000) }
      }
    }
    void refresh()
    connect()
    const poll = window.setInterval(refresh, 3000)
    const dispose = () => {
      if (closed) return
      closed = true
      abort.abort()
      window.clearInterval(poll)
      window.clearTimeout(reconnect)
      socket?.close()
    }
    window.addEventListener('pagehide', dispose)
    return () => { dispose(); window.removeEventListener('pagehide', dispose) }
  }, [dispatch])
  return connection
}
