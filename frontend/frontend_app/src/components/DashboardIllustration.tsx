import { useId } from 'react'

/** Dashboard-only artwork; never changes the AI panelist avatar. */
export default function DashboardIllustration() {
  const clip = useId().replaceAll(':', '') + '-podcast-scene'
  return <div className="dashboard-illustration">
    <svg className="dashboard-scene" viewBox="0 100 724 500" role="img" aria-label="Two illustrated podcast speakers sharing a conversation across a table with microphones">
      <defs><clipPath id={clip}><rect y="100" width="724" height="500" /></clipPath></defs>
      <g clipPath={`url(#${clip})`}><image className="dashboard-gesture-strip" href="/static/illustrations/podcast-welcome-poses.png" width="2172" height="724" /></g>
    </svg>
  </div>
}
