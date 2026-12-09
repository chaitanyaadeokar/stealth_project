import { useId } from 'react'

/** Reference-based artwork: the same host in three event-driven poses. */
export default function PanelistCharacter() {
  const clip = useId().replaceAll(':', '') + '-reference-avatar'
  return <svg className="panelist-character reference-panelist" viewBox="0 0 300 400" fill="none" role="img" aria-label="Illustrated podcast host with glasses, red headphones and a coral top, adapted from the supplied reference">
    <defs><clipPath id={clip}><rect width="300" height="400" /></clipPath></defs>
    <g className="reference-avatar-drawing" clipPath={`url(#${clip})`}>
      <g className="reference-avatar-pose reference-listening"><image href="/static/panelist/reference-host-poses.png" x="0" y="0" width="900" height="400" /></g>
      <g className="reference-avatar-pose reference-thinking"><image href="/static/panelist/reference-host-poses.png" x="-300" y="0" width="900" height="400" /></g>
      <g className="reference-avatar-pose reference-responding"><image href="/static/panelist/reference-host-poses.png" x="-600" y="0" width="900" height="400" /></g>
    </g>
  </svg>
}
