# Podcast Studio frontend

React and Vite render the existing microphone and live screens with the original CSS.
The `src/controllers` modules handle audio, live events, safe Markdown, decision trails,
and memory inspection; React effects mount them and clean up listeners and resources.
The AudioWorklet lives in `public/static/js/pcm-capture.js`.

From the repository root, build once (and rebuild after frontend edits):

```powershell
npm --prefix frontend/frontend_app ci
npm --prefix frontend/frontend_app run build
uv run uvicorn backend.app.main:app --reload
```

FastAPI serves `/`, `/mic/1`, `/mic/2`, `/live`, and the generated assets on port 8000.
Point ngrok at the same backend port as before. No separate frontend server is needed.

For React development, start FastAPI yourself in one terminal and run
`npm --prefix frontend/frontend_app run dev` in another. Open the URL printed by Vite.
Vite forwards `/api`, `/ws` (including WebSockets), and `/health` to port 8000.
If you use another backend port, update `server.proxy` in `vite.config.ts`.
Do not use `vite preview` as the backend; it does not run the API.
