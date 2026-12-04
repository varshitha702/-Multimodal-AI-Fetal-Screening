# frontend/: Next.js web client

Owner: **Rakshitha V** (frontend).

Next.js 15 (App Router) + TypeScript + Tailwind CSS + shadcn/ui components (`src/components/ui`),
talking to the FastAPI backend.

## Run

```powershell
# terminal 1, from the repository root: start the backend on :8000
scripts\run_backend.bat

# terminal 2
cd frontend
npm install
npm run dev            # http://localhost:3000
```

The API URL defaults to `http://localhost:8000`; override it with `NEXT_PUBLIC_API_URL` (see `.env.example`).

## Design: "Sonography Console"

The UI borrows the visual language of an ultrasound machine: an ink-black console (default) with teal phosphor
echoes, sector-fan motifs, calliper overlays and monospace readouts; a light "report paper" theme is one click
away. Fonts: Inter, Space Grotesk (display), JetBrains Mono (readouts), loaded with `next/font`. All effects are
hand-written (canvas, SVG, CSS keyframes in `globals.css`): no animation library, and `prefers-reduced-motion`
turns them off.

## Pages (heart first, brief 3)

| Route | Page | What is special |
|---|---|---|
| `/` | Overview (landing) | "Fetal Heart & Health Screening". Live-scan hero: canvas speckle of a four-chamber view in a sector, sweeping beam, traced thorax and heart ellipses with minor-axis callipers, HUD readouts replaying this system's real output for FOCUS test image 008 (a median-error case); five-stage pipeline (route → heart → head → trust → fuse); count-up held-out metrics; "what we do not claim"; team |
| `/scan` | Ultrasound workstation | Upload **any** fetal ultrasound image or pick one of five bundled dataset images (`public/demo/`, CC BY 4.0); choose Detect / Heart / Head; `POST /api/v1/analyze` routes it; a **route badge** (HEART / HEAD / RE-ACQUIRE with P(thorax), P(trans-thalamic) and "Analyse as …" buttons) comes first; heart: overlay (heart red, thorax green), CTR ± SD, area ratio, reliability, "reference range not established"; head: plane badge with override, HC ± SD, centile chart; stage rail route → segment → measure → trust → context |
| `/ctg` | Fetal heart rate (CTG) | 21 features grouped into heart rate, activity, decelerations, variability; held-out examples; probability gauge; diverging SHAP chart |
| `/report` | Fetal health summary | Verdict band, section board **Heart → Growth → Image quality**, decision trace with the fired rules (R1–R9) lit (R3 shown as not active), caveats, print |
| `/evidence` | Evidence locker | Tabs Heart, Routing, Head (HC), Plane gate, Uncertainty, CTG, Fusion with live metrics from `/model-info`, evaluation figures (`public/evidence/`, click to enlarge), source files and limitations |

`/model` redirects to `/evidence` (`next.config.ts`). The ultrasound result (`AnalyzeResponse`), CTG result and the
Fetal health summary live in a shared in-memory session (`src/lib/session.tsx`) so they carry across pages; a
session tray in the header shows what has been analysed (Heart / Head, CTG) and the current level. Nothing is
stored on the server or in browser storage.

Other features kept: client-side upload checks that mirror the API; HC18 pixel spacing **auto-filled** by SHA-256
lookup (`src/lib/hc18-pixel-sizes.json`, from `python scripts/export_pixel_sizes.py`); INTERGROWTH-21st centile
chart; print report (heart first: summary, heart or head section, CTG); JSON and overlay downloads; loading, empty
and error states; API status; responsive down to 390 px; "not a medical device" on every page and in the report.

## Checks

```powershell
npm run lint
npm run build
npm run test:smoke     # starts `next start` and checks the pages (run after build)
# browser end-to-end (backend :8000 and `next start` :3000 running), from the repo root:
#   python scripts/ui_e2e.py   -> 24 checks, screenshots in docs/screenshots/
```

## Layout

```text
src/app/                 layout (header, disclaimer, theme), / (analyser), /model
src/components/          analyzer, upload-dropzone, results-panel, print-report, model-info, ...
src/components/ui/       shadcn/ui primitives (button, card, alert, badge, input, label, skeleton)
src/lib/api.ts           typed API client
src/lib/pixel-size.ts    HC18 pixel-spacing auto-fill
```
