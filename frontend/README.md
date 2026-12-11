# Smart Farming Assistant — Web Client

A calm, document-style React 18 + Vite + TypeScript web interface for the Smart Farming Assistant agronomic inference suite.

## Architecture & Design

- **Framework**: React 18, Vite 5, TypeScript 5
- **Data & State**: TanStack Query v5, React Hook Form, Zod
- **Styling**: Tailwind CSS with custom hairline borders (`#E5E7EB` / `#262626`), muted text (`#6B7280` / `#A3A3A3`), and accent color `#1F6F4A` (light) / `#3FB37F` (dark) reserved for primary actions, focus rings, and top-result bars.
- **Routing**: React Router v6 with fixed 240px desktop sidebar and collapsible mobile navigation.
- **Typography**: Inter (400, 500, 600) with `tabular-nums` on all metrics and probabilities.

## Getting Started

### Prerequisites

- Node.js 18+ (tested on Node v24)
- npm 9+ (tested on npm 11)
- Backend running locally on `http://localhost:8000`

### Installation

```powershell
cd d:\agri\frontend
npm install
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

---

## Running Full Stack (Backend + Frontend)

Open two PowerShell windows:

### Terminal 1: Backend (FastAPI)
```powershell
cd d:\agri
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000
```

### Terminal 2: Frontend (Vite)
```powershell
cd d:\agri\frontend
npm run dev
```

Open your browser to `http://localhost:5173`.
