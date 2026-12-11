# Smart Farming Assistant — Web Client

A calm, document-style React 18 + Vite + TypeScript web interface for the Smart Farming Assistant agronomic inference suite.

## Architecture & Design

- **Framework**: React 18, Vite 5, TypeScript 5
- **Data & State**: TanStack Query v5; numeric inputs parsed and validated by `src/lib/numeric.ts` (no form library)
- **Styling**: Tailwind CSS with custom hairline borders (`#E5E7EB` / `#262626`), muted text (`#6B7280` / `#A3A3A3`), and accent color `#1F6F4A` (light) / `#3FB37F` (dark) reserved for primary actions, focus rings, and top-result bars.
- **Routing**: React Router v6 with fixed 240px desktop sidebar and collapsible mobile navigation.
- **Typography**: Inter (400, 500, 600) with `tabular-nums` on all metrics and probabilities.

## Getting Started

### Prerequisites

- Node.js 22.18+ (tested on Node v24; `npm test` runs TypeScript directly with Node's built-in test runner)
- npm 9+ (tested on npm 11)
- Backend running locally on `http://localhost:8000`

### Installation

```powershell
cd frontend
npm ci
```

### Development Mode

Run the development server with live HMR:

```powershell
npm run dev
```

The application will be served at `http://localhost:5173`. API calls to `/api/v1` are automatically proxied to `http://localhost:8000` via `vite.config.ts`.

### Type-Check & Production Build

```powershell
npm run build
```

This compiles TypeScript using `tsc` and generates production assets into `frontend/dist`.

### Code Quality & Linting

```powershell
npm run lint
```

Zero warnings and zero errors are enforced.

### Unit tests

```powershell
npm test
```

Tests the input parser (`src/lib/numeric.ts`): comma decimals, trimming, empty values, ranges, integer years.

## Model inputs

Every model input is a text field (`inputmode="decimal"`, or `numeric` for the year) with a label, the unit inside the
field and the allowed range as helper text. The range comes from `GET /api/v1/meta/options`, never from the frontend.
What you type is sent exactly: no rounding, no step snapping, no change on blur. A comma is read as a decimal point,
spaces are trimmed, and an empty field is an error, never 0. Fields are checked on blur and on submit, and a prediction
runs only when you press the button or Enter. The result shows an "Inputs used" list of the exact values.
The only slider left is the Grad-CAM overlay opacity on the disease page, which changes the display, not the model input.

Set `VITE_API_URL` (e.g. in `frontend/.env`) only when the API is not reached through the dev proxy.

---

## Running Full Stack (Backend + Frontend)

Open two PowerShell windows in the repository root:

### Terminal 1: Backend (FastAPI)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Terminal 2: Frontend (Vite)
```powershell
cd frontend
npm run dev
```

Open your browser to `http://localhost:5173`.
