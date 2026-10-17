# Frontend — Glaucoma AI (Stage 4)

React + TypeScript + Vite, styled with Tailwind CSS v4 and shadcn/ui (Base UI components).
The UI is in English and supports light and dark mode (system / light / dark toggle in the header).

## Structure

| Path | Role |
|------|------|
| `src/types/api.ts` | TypeScript mirror of the backend response (`backend/app/schemas/analysis.py`) |
| `src/services/api.ts` | `checkHealth()`, `analyzeImage()`, client-side file validation, HTTP status → English message |
| `src/hooks/useApiStatus.ts` | Pings `GET /health` on page load so the GPU container wakes up while the user picks a photo |
| `src/hooks/useTheme.ts` | Light / dark / system theme (stored in `localStorage`) |
| `src/components/UploadCard.tsx` | Drag & drop / file picker with preview |
| `src/components/LoadingView.tsx` | Waiting screen with a cancel button and a cold-start hint |
| `src/components/ResultsView.tsx` | Verdict, stage 1 and 2 probabilities, vCDR, 4 enlargeable images, explanations, disclaimer |
| `src/components/ErrorView.tsx` | Error message with retry |
| `src/App.tsx` | State machine: idle → selected → analyzing → done / error |

## Run locally

1. Start the backend (local FastAPI, from the repo root):
   ```bash
   .venv\Scripts\python -m uvicorn app.main:app --app-dir backend --port 8000
   ```
2. Install and start the frontend:
   ```bash
   cd frontend
   ```
   ```bash
   npm install
   ```
   ```bash
   npm run dev
   ```
3. Open http://localhost:5173.

By default the app talks to `http://127.0.0.1:8000`. To use the deployed Modal backend instead, create
`frontend/.env.local` (it is git-ignored; see `.env.example`):

```
VITE_API_URL=https://<workspace>--glaucoma-ai-api-web.us-east.modal.run
```

Restart `npm run dev` after changing it. The backend allows CORS from `http://localhost:5173` by default;
other origins (e.g. the Vercel domain) are configured with `GLAUCOMA_CORS_ORIGINS` (Stage 5).

## Scripts

- `npm run dev` — dev server with hot reload
- `npm run build` — typecheck (`tsc -b`) and production build into `dist/`
- `npm run lint` — oxlint

## Notes

- Files are validated in the browser first (JPG/PNG, 0 < size ≤ 10 MB); the server validates the real content again.
- Error texts come from the HTTP status code, not from the backend's (Polish) `detail` message.
- The verdict is derived from `label`, so the Polish `verdict` string from the API is not shown.
- The first request after ~2 minutes of inactivity is a Modal cold start (about 11 s for the server plus about 2 s of CUDA warm-up).
