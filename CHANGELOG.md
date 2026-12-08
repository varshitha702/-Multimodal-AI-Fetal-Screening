# Changelog

All notable changes are listed here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] - brief 4 (pregnancy-long, heart-first monitoring)

### Added
- **Step 1, datasets (#26):** CTU-UHB intrapartum CTG (552 records; pH ≤ 7.05 in 44), adfecgdb (5 records,
  3,191 verified fetal R-peaks), SUFHSDB (120 fetal PCGs, 104 with 10-s CTG reference), simulated fetal PCG (no
  reference), NInFEA (no numeric reference) and UCI Maternal Health Risk (1,014 rows, only 452 unique) downloaded,
  inspected and documented in `docs/DATASET.md` Parts 5-10. `scripts/download_physionet.py` (SHA-256 verified),
  `ml/ctu_uhb.py`, `ml/heartbeat_data.py`, `ml/maternal_risk.py`, tests D01-D12. `wfdb` added to requirements.
- **M1a FHR analysis (#27):** `ml/fhr.py` loads a raw FHR trace (WFDB / CSV) and handles artefacts (signal loss,
  out-of-range, jump-and-settle, short-gap interpolation); `ml/figo.py` implements FIGO 2015 (baseline,
  variability, accelerations, decelerations incl. prolonged, contractions, Table 1 category with all findings and
  what was not assessed), every threshold quoted with its page. CTU-UHB stage 1 (506): normal 151, suspicious 204,
  pathological 143, not assessable 8 (`outputs/ctu_features.csv`). Paper figure `docs/paper_figures/fhr_trace_figo.png`.
  ADR-0013. Tests A01-A30 (49 cases).
- **M2 heartbeat from a recording (#29):** `ml/heartbeat.py` (signal processing, 10-s windows): abdominal ECG
  (maternal beat subtraction + fetal-QRS envelope periodicity) and heart sounds (80-400 Hz envelope periodicity).
  New held-out data: Matonia et al. 2020 fetal ECG (CC0; DATASET Part 11; adfecgdb = 5 of its labour records, used
  as development). Held-out: abdominal ECG labour (7 records) MAE 1.18 bpm, 96.9 % within ± 5 bpm, coverage 92.8 %;
  pregnancy (10) 2.95 bpm, 94.5 %, 90.6 %; heart sounds SUFHSDB (50) 5.28 bpm, 76.1 %, coverage 46.3 %
  (experimental). One bug (halved rate) found by a synthetic test after the first held-out run; both runs reported.
  Bland-Altman figure `docs/paper_figures/heartbeat_bland_altman.png`. Tests M01-M10.
- **M3 heart size (#30):** rule R3 is now active on the cardiothoracic **area** ratio: ≥ 0.34 on a measurement
  TTA did not flag → Review recommended (ASE 2023 fetal echo guideline, Table 3: "normal <0.34"; ISUOG 2023
  "no larger than one-third of the area of the chest"). FOCUS annotations: 1 of 296 images ≥ 0.34; test set: 0 false
  flags (the one predicted value ≥ 0.34 is TTA-flagged). Diameter ratio stays information only (Sirilert 2019
  reference needs GA). CHD detection from images marked Phase-2 in docs and UI. Tests F25-F28; ADR-0010 addendum.
- **M4 maternal risk context (#31):** `ml/maternal_model.py`, split by feature vector (452 unique rows of 1,014;
  273 / 90 / 89). XGBoost chosen on validation, temperature-scaled: test macro-F1 0.65 (0.56-0.75), high-risk
  recall 21/23, mid-risk recall 4/21, ECE 0.118 -> 0.080. A random row split would report 0.83 (166/203
  test rows copied in training). SHAP figure `docs/paper_figures/maternal_shap.png`. Context, not a diagnosis.
  Tests K01-K08.
- **M6a/b pregnancy timeline and alerts (#32, #33):** SQLAlchemy models (Patient = pregnancy with LMP / EDD,
  Visit, ModuleResult, Alert) in a gitignored SQLite file; `ml/gestation.py` (EDD = LMP + 280 days, GA "w+d");
  `ml/alerts.py` rules A1-A10 (FIGO 2015, ASE 2023, INTERGROWTH-21st, M4; trend and recording-quality rules marked
  as design choices) with reason, next step and parent text that never names a diagnosis; four labelled demo
  pregnancies from public-dataset results (`python -m backend.app.db.seed`). ADR-0012. Tests V01-V06, L01-L16,
  W01-W07.
- **M6c pregnancy API (#34):** demo login (doctor / parent, HMAC-signed token; not real authentication), patients
  (sorted by open alert level), visits (GA from the LMP), per-module uploads (CTG CSV → FIGO 2015; abdominal ECG CSV
  or heart-sound WAV → M2; ultrasound → `/analyze`; maternal vitals → M4 with TreeSHAP top factors), alert sync after
  every upload (new → open, replaced result → resolved, a doctor's acknowledge / resolve kept), alerts list /
  acknowledge / resolve, timeline series with FIGO / ASE / INTERGROWTH bands, plain-language parent view. Existing
  endpoints unchanged and token-free. `docs/API.md`; tests T62-T77.
- **M6d pregnancy website (#35):** demo login (doctor / parent), doctor dashboard (pregnancies by open alert level,
  active alerts with acknowledge / resolve, new pregnancy), patient page (timeline small multiples on one
  gestational-age axis with cited bands and a table view, alerts, visits, alert history, print), new-visit flow heart
  first (CTG trace with FHR plot and FIGO baseline → heartbeat recording → heart ultrasound with routing override and
  uncertainty toggle → maternal vitals → head last → summary), parent view (plain language, no numbers, the demo
  scenario label cut from the name). Sample recordings from CTU-UHB and Matonia 2020 (`scripts/make_web_samples.py`).
  Smoke S4; E2E E25-E36 (`scripts/ui_e2e_pregnancy.py`); `scripts/ui_e2e.py` E01-E24 rerun (E03 now cites ASE 2023).
  Paper figure `docs/paper_figures/pregnancy_timeline.png`.

### Changed
- **Website redesign, "the chart":** the whole site now looks like a paper fetal-monitoring chart instead of a generic
  dark dashboard. Light chart paper with a millimetre grid is the default (dark = "night shift"); Fraunces display
  serif, IBM Plex Sans/Mono, handwritten doctor's notes (Caveat); alert levels drawn as rubber stamps (icon + word,
  never colour alone); square corners and hard offset shadows. The landing page tells the pregnancy as chapters
  (week 12 mother, 20 anomaly scan, 32 recordings, 40 labour, every visit: the alert), each with its held-out
  numbers, and opens on a real 20-minute CTU-UHB 1004 trace annotated with the `ml/figo.py` result for exactly that
  window (`scripts/make_web_samples.py` → `frontend/src/lib/hero-trace.json`). Dashboard, patient, visit and parent
  pages restyled. E2E updated (E06 light default; E26 handwritten tag); smoke port configurable (`SMOKE_PORT`).

### Removed
- **M1b acidaemia model (#28): evaluated, then cut from the product.** pH ≤ 7.05 on CTU-UHB, patient-level
  stratified hold-out (138 test, 11 acidaemic), CV-selected XGBoost: test AUC 0.73 (0.57-0.89) vs FIGO category
  alone 0.65 (0.55-0.75); sensitivity 6/11, specificity 88/127. The confound check (`ml/acidaemia_confound.py`)
  showed the signal is % signal loss / caesarean delivery, not the FHR: FHR features alone on recordings with a
  second stage give CV AUC 0.52 / 0.48. Code, split (`data/splits/ctu_split.csv`), outputs and ROC figure kept as a
  negative result; no score in the API or website. ADR-0013 addendum. Tests B01-B11.

## [Unreleased] - rename to CarmentaAI

### Changed
- Project renamed **FetalAI → CarmentaAI** (Carmenta: Roman goddess of childbirth and prophecy) in the web app,
  API title, dashboard, docs, figures and scripts. Environment prefix `FETALAI_` → `CARMENTAAI_`, logger names
  `fetalai.*` → `carmentaai.*`, launcher `start_fetalai.bat` → `start_carmentaai.bat`, demo bundle
  `CarmentaAI-demo.zip`, package name `carmentaai`. Earlier changelog entries keep the old name.

## [Unreleased] - brief 3 (heart-first fetal health screening)

### Added
- **Fetal heart dataset (FOCUS):** loader, cited CTR definitions (minor-axis diameter ratio, area ratio) and a
  patient-disjoint split (196/50/50; every FOCUS image matched to its FETAL_PLANES_DB patient; one train/test
  duplicate and three in-train duplicates removed). `data/splits/focus_split.csv`.
- **Heart model:** two-channel U-Net (heart, thorax), 384 px. FOCUS test: Dice heart 0.920, thorax 0.948,
  CTR MAE 0.038 (bias +0.027), P_CTR 91.1 % (published U-Net 90.2 %). TTA CTR ± SD with a validation-chosen
  low-reliability flag (flagged MAE 0.068 vs 0.029). No reference range → no abnormal flag.
- Tests H01–H20.
- **Routing (heart first):** `ml/routing.py`, the plane classifier decides heart / head / re-acquire; heart threshold
  P(thorax) ≥ 0.9236 chosen on validation (thorax recall ≥ 95 %). Held-out: 96.8% of unseen FOCUS images
  routed to heart, 0.4% of non-thorax FETAL_PLANES_DB images, 95.6% of trans-thalamic images to head.
- API: `POST /api/v1/analyze` (auto-routing, user override) and `POST /api/v1/heart/predict`; `heart_model_loaded`
  in `/health`; `heart_model` and `routing` in `/model-info`. `/predict` is unchanged (backwards compatible).
  Docker, the demo bundle and the launcher include the heart checkpoint. Tests R01–R07, T46–T58.
- **Fetal health summary (heart first):** rules R1–R9 in three sections, Heart (CTG heart-rate class, CTR) →
  Growth (HC centile) → Image quality. New: R3 abnormal CTR (documented, not active: no reference range), R4 heart
  not found, R5 CTR low reliability, R7 now also covers views the router rejects. `POST /api/v1/health-summary`
  (`/screening/summary` kept as an alias); response adds `title`, `sections`, `informational` and a `section` per
  driver. Tests F01–F24 (rewritten for the new numbering), T59–T61.
- **Website (heart first):** rebrand "Fetal Heart & Health Screening"; Ultrasound page on `/analyze` with a route
  badge (HEART / HEAD / RE-ACQUIRE, "Analyse as ..."), heart result card, five one-click dataset images
  (`frontend/public/demo`, CC BY 4.0); Fetal health summary page Heart → Growth → Image quality; Heart and Routing
  evidence tabs; four-chamber landing hero replaying FOCUS test 008 (a median-error case); CTG page shows one
  recording at a time (neutral Sample A–F, doctors' label revealed after classification). E2E rewritten (E01–E24).
- **Paper and handoff:** `docs/paper_figures/` (10 figures, 300 dpi PNG + PDF) and `docs/paper_tables.md`, both
  generated from the committed result files (`scripts/make_paper_figures.py`, `scripts/make_paper_tables.py`);
  ARCHITECTURE (routing and heart-pipeline diagrams, updated UML and DFDs), README, ROADMAP, HANDOFF rewritten
  heart first. Total 246 tests.

### Removed
- Screenshots of the pre-heart-first UI (`ui_upload_ready`, `ui_results`, `ui_plane_check_override`,
  `ui_evidence_plane`, `ui_report_screening_print`, `ui_report_page`).

## [Unreleased] - brief 2 (differentiating features)

### Added
- **Standard-plane quality gate (Feature A):** two-head EfficientNet-B0 (plane + brain sub-plane) trained on
  FETAL_PLANES_DB with a patient-level split; temperature scaling per head; gate threshold chosen on validation
  (TT recall ≥ 95 %). Official test: plane accuracy 94.0 % (macro-F1 0.934), sub-plane accuracy 82.7 %
  (macro-F1 0.721), ECE 0.035 → 0.014; 95.7 % of TT images accepted, 99.8 % of non-brain images rejected;
  60.3 % of HC18 images accepted (reported, not tuned). 224 px run kept as an ablation.
- API: `plane_check` block and `measurement_withheld` in `/predict`, `override_plane_check` form field,
  new `POST /api/v1/plane-check`, `plane_model_loaded` in `/health`, `plane_classifier` in `/model-info`.
- UI: plane-check badge (PASS / WARN / N/A, calibrated confidence, P(TT) vs threshold) before the HC result,
  "Measure anyway (override)" button, plane check on the printed report, plane-gate section on the model page.
- Tests: T26–T32, P01–P13, E03/E04/E12/E13 (114 total). ADR-0006. Docker mounts the plane checkpoint.
- **Measurement uncertainty (Feature B):** 8-pass test-time augmentation with transforms undone before
  combining; HC ± SD, uncertainty map, mask disagreement; "low reliability, re-scan" flag with thresholds at the
  validation 90th percentile (CV 1.05 %, disagreement 0.100). Held-out test: Spearman ρ(SD, |error|) 0.27
  (95 % CI 0.11–0.41); flagged 11 %, MAE 3.68 vs 1.99 mm. API `uncertainty` field and block,
  `uncertainty_png_base64`; UI HC ± SD, reliability card, overlay toggle; T33–T38, Q01–Q09, E13–E15
  (137 total); ADR-0007.
- **CTG branch and screening summary (Feature C):** UCI Cardiotocography loader (per-second features from the
  `Data` sheet, duplicate-safe stratified 70/15/15 split); XGBoost with balanced class weights from train only,
  compared with logistic regression and random forest. Held-out test: XGBoost macro-F1 0.963 (95 % CI
  0.936–0.986), ROC-AUC 0.987, Pathological recall 27/27; SHAP top factors. Rule-based screening summary
  (R1–R6; a pathological CTG always escalates; inputs not given are "not assessed"; different-patients caveat).
  API `/ctg/predict` (422 on invalid features), `/ctg/examples`, `/screening/summary`, `ctg_model_loaded`,
  `ctg_classifier`; UI CTG form with held-out examples, summary card, report section, model-page section;
  T39–T45, C01–C08, F01–F14, E15–E18 (183 total); ADR-0008; `scripts/check_mermaid.py`.

- **New UI ("Sonography Console")**: multi-page app with an animated landing page (live-scan hero, interactive
  pipeline, held-out metrics, "what we do not claim", team) and workspace pages `/scan` (console viewport,
  stage rail, findings rail), `/ctg` (grouped inputs, probability gauge, SHAP chart), `/report` (decision
  trace) and `/evidence` (live metrics and figures per model); shared in-memory session with a header tray;
  dark console theme by default plus a light report theme; no new npm dependencies. Smoke tests S1–S3 and
  the end-to-end check E01–E21 rewritten for the new pages; ADR-0009.

### Changed
- `/model` now redirects to `/evidence`.
- Response PNGs are encoded without `optimize` (about 7× faster, about 5 % larger).
- New runtime dependencies: scikit-learn (< 1.8), scipy, xgboost, shap, xlrd.

### Fixed
- CTG model failed to load in the Docker image (scikit-learn 1.9 vs the xgboost 2.1 wrapper); it is now loaded
  as a plain Booster truncated to the best iteration.

## [1.0.0] - 2026-11-12 (Phase-1 review build)

### Fixed
- **HC18 empty-mask bug**: annotations were resized before being filled, so 999/999 training masks were empty
  and the reported "Dice 1.0" was invalid. Masks are now filled at original resolution (#1).
- Dice/IoU no longer score empty-vs-empty as 1.0 (#1).
- Stale dataset paths and CSV column name in the trainer and dataset check (#1, #2).
- Streamlit dashboard: inference now matches the API; dataset audit matched 806 instead of 999 pairs (#7).

### Added
- Leakage-safe 70/15/15 split by examination group, committed as CSV (#3).
- GPU training at 256 px with AMP, augmentation, LR schedule and early stopping; best val Dice 0.976 (#4).
- Held-out test evaluation: Dice 0.973, IoU 0.948, HC MAE 2.18 mm; model card (#5).
- Ellipse geometry (Ramanujan perimeter) and a shared `Segmenter` for all consumers (#5).
- FastAPI backend: `/api/v1/health`, `/api/v1/model-info`, `/api/v1/predict`, with validation and
  structured logging (#6).
- Next.js frontend: upload, auto-filled HC18 pixel spacing, results, print report, model page, light/dark (#7).
- Tests: 23 API, 32 ML, 3 frontend smoke, 10 end-to-end UI checks; GitHub Actions CI (#6, #7, #8).
- Documentation: architecture with Mermaid diagrams, API, dataset card, model card, testing, roadmap, ADRs,
  handoff.

- Gestational-age input and HC-for-GA centile from the INTERGROWTH-21st fetal standard (Papageorghiou et al.,
  Lancet 2014), verified against all 189 cells of the official table; centile chart and report section;
  `/api/v1/reference/hc-centiles` (#10).

- Docker Compose for backend (CPU) + frontend, verified with the end-to-end UI check (#11).

### Changed
- Repository reorganised into `ml/`, `backend/`, `frontend/`, `dashboard/`, `scripts/`, `tests/`, `docs/` (#2).

### Removed
- Unused ultrasound + ECG experiment, original app and API stub moved to `legacy/` (#2).
