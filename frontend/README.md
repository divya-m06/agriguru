# Smart Farming Assistant: web client

React 18, TypeScript, Vite, Tailwind CSS and TanStack Query. The setup and start steps for the whole project are in the
[root README](../README.md).

## Commands

```powershell
npm ci            # install
npm run dev       # development server on http://localhost:5173
npm run lint      # no warnings allowed
npm test          # unit tests with Node's built-in runner (Node 22.18 or newer)
npm run build     # type check and production build in dist/
```

The development server passes `/api` on to `http://127.0.0.1:8000` (`vite.config.ts`). Set `VITE_API_URL` in `frontend/.env` only when
the API runs somewhere else.

## Where things are

| Path | Content |
|---|---|
| `src/pages/` | one file per page |
| `src/components/` | shared parts: layout, fields, result bars, warnings |
| `src/lib/tools.ts`, `fields.ts` | names, icons, labels and units used on every page |
| `src/lib/format.ts`, `history.ts`, `disease.ts` | numbers, metrics, history rows and disease names as readable text |
| `src/lib/numeric.ts`, `useNumericForm.ts` | reading and checking typed numbers |
| `src/styles/tokens.css` | colours of the dark and light themes |

## Number inputs

What you type is sent exactly: no rounding and no change when you leave the field. A comma works as a decimal point, spaces are
trimmed, and an empty field is an error, never 0. The helper text shows the model's training range from `GET /meta/options`.
Impossible values are refused; possible values outside the training range give a result with a warning.
