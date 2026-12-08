# Testing

Owner: Yashwanth Gowda M N (testing), with each module owner writing the tests for their module.
All results below are from **actual runs on 12 Nov 2026** (Windows 11, Python 3.11.9, RTX 4050 Laptop GPU).
Raw logs: `docs/evidence/pytest_run.txt`, `docs/evidence/frontend_smoke_run.txt`, `docs/evidence/ui_e2e_run.txt`.

## Summary

| Suite | Tool | Cases | Passed | Failed | Skipped |
|---|---|---|---|---|---|
| Backend API (T01–T61) | pytest + FastAPI TestClient | 83 (T18, T24 ×4; T40 ×8; T44 ×5; T57 ×3; T61 ×4 inputs) | 83 | 0 | 0 |
| Routing (R01–R07) | pytest | 7 | 7 | 0 | 0 |
| ML unit / integration (U01–U32) | pytest | 32 | 32 | 0 | 0 |
| Plane quality gate (P01–P13) | pytest | 13 | 13 | 0 | 0 |
| TTA uncertainty (Q01–Q09) | pytest | 14 (Q01 has 6 transforms) | 14 | 0 | 0 |
| CTG branch (C01–C08) | pytest | 8 | 8 | 0 | 0 |
| Fetal health summary rules (F01–F28) | pytest | 34 (F05, F07 ×2; F16 ×3; F26 ×3) | 34 | 0 | 0 |
| Fetal heart: FOCUS split, CTR, segmentation, TTA (H01–H20) | pytest | 20 | 20 | 0 | 0 |
| INTERGROWTH-21st verification (G01–G08) | pytest | 14 (incl. all 189 published table cells) | 14 | 0 | 0 |
| Brief-4 dataset helpers (D01–D12) | pytest | 21 (D06 ×2, D10 ×7, D12 ×3 inputs) | 21 | 0 | 0 |
| FHR trace + FIGO 2015 analysis (A01–A30) | pytest | 49 (A07 ×2, A09 ×4, A15 ×5, A17 ×5, A18 ×3, A21 ×4, A22 ×3) | 49 | 0 | 0 |
| Acidaemia model, cut (B01–B11) | pytest | 11 | 11 | 0 | 0 |
| Heartbeat from a recording (M01–M10) | pytest | 12 (M03 ×3) | 12 | 0 | 0 |
| Maternal risk classifier (K01–K08) | pytest | 8 | 8 | 0 | 0 |
| Gestational age (V01–V06) | pytest | 9 (V05 ×4) | 9 | 0 | 0 |
| Pregnancy alert engine (L01–L16) | pytest | 27 (L01 ×3, L04 ×4, L08 ×2, L10 ×4, L12 ×3) | 27 | 0 | 0 |
| Pregnancy database + demo seed (W01–W07) | pytest | 7 | 7 | 0 | 0 |
| Pregnancy API (T62–T77) | pytest + FastAPI TestClient, synthetic recordings | 16 | 16 | 0 | 0 |
| Frontend smoke (S1–S4) | `node --test` against `next start` | 4 | 4 | 0 | 0 |
| End-to-end UI (E01–E24) | Playwright + Chrome, live backend and GPU models | 24 | 24 | 0 | 0 |
| End-to-end pregnancy monitor (E25–E36) | Playwright + Chrome, production build, live backend, demo data | 12 | 12 | 0 | 0 |
| **Total** | | **425** | **425** | **0** | **0** |

Feature A (standard-plane gate) added T26–T32, P01–P13 and the plane steps in E03, E04, E12 and E13;
Feature B (TTA uncertainty) added T33–T38, Q01–Q09 and E13–E15. The Python suite is **117 passed** locally
(`docs/evidence/pytest_run.txt`). The API contract tests send `uncertainty=false` by default (8 CPU passes per
request would make them slow); T33–T38 exercise the TTA path.
Feature C (CTG + screening summary) added T39–T45, C01–C08, F01–F14 and E15–E18. The Python suite is
**159 passed** locally (`docs/evidence/pytest_run.txt`). The CTG model is committed, so the CTG API and model
tests also run in CI; only C07–C08 need the raw `CTG.xls` (skipped in CI like the other *data* tests).

Brief 3 step 1 (fetal heart) added H01–H20; step 2 (routing + API) added R01–R07 and T46–T58; step 3 (Fetal health summary) rewrote F01–F14 for the new rule numbers and added F15–F24 and T59–T61. The Python suite is **219 passed** locally (4 Dec 2026). Step 4 (heart-first website) rewrote the UI checks: S1–S2 and E01–E24 (`docs/evidence/ui_e2e_run.txt`, `docs/evidence/frontend_smoke_run.txt`). H08 needs the committed split only; H09 and H18 need the FOCUS images (skipped in CI like the other *data* tests).

Static checks: `ruff check .` (Python) clean; `npm run lint`, `npm run typecheck`, `npm run build` clean.

Screenshot of the pytest run: `docs/screenshots/test_run_pytest.png`.

**GitHub Actions CI** (run 43357597190, PR #14 CTG + screening summary): Python job **153 passed, 6 skipped** (the 4 *data*/checkpoint tests below plus C07–C08, which need `CTG.xls`), ruff clean, frontend job passed. PR #13 TTA uncertainty (run 43270591582): Python job **113 passed, 4 skipped**, ruff clean, frontend job passed. PR #12 plane gate (run 43262443536): Python job **93 passed, 4 skipped**, ruff clean, frontend job passed. Before that (run 43239985081): Python job **73 passed, 4 skipped** (51 + 4 skipped before step 5, run
43235961106), ruff clean; frontend job lint + build + smoke passed. The dataset and trained checkpoint are not in the repository, so the four tests
that need them (U05, U14, U27, U32, marked *data* below) are skipped in CI and run locally. The API tests never
need them: they use a randomly initialised checkpoint created in a temp folder.

## Brief-4 dataset helper tests (`tests/test_datasets_brief4.py`, run 7 Dec 2026: Python suite 240 passed)

Synthetic inputs with known answers; no raw data needed, so they run in CI.

| ID | What | Expected |
|---|---|---|
| D01 | CTU-UHB header: pH, BDecf, BE | parsed as floats |
| D02 | Header keys with digits / punctuation (`Apgar5`, `Gest. weeks`, `Pos. II.st.`) | kept (an earlier regex dropped `Apgar1`/`Apgar5`) |
| D03 | `NaN` values, signal-spec lines | NaN; signal lines ignored |
| D04 | FHR signal loss (0 or NaN) | 0.5, 0.25, empty → 1.0, clean → 0.0 |
| D05 | PhysioNet `SHA256SUMS.txt` parsing | (digest, path) pairs, `*` prefix stripped |
| D06 | Unsafe paths `../evil.py`, `/etc/passwd` (×2) | `ValueError` (checked with POSIX and Windows rules) |
| D07 | Maternal duplicate report, 3 copies + 1 | 2 unique, 2 extra copies, 3 rows in groups |
| D08 | Same features, different labels | 1 conflicting feature vector |
| D09 | SUFHSDB CTG cell `[]-142-130-135` | `[None, 142, 130, 135]` (gap keeps its position) |
| D10 | Subject ID → record (×7, incl. twins) | `F93001`→`f1`, `17-1: right twin`→`f17-1`, ... |
| D11 | Beats every 500 samples at 1 kHz | 120 bpm |
| D12 | Simulated PCG SNR from file name (×3) | `SNR-10_2dB`→-10.2, `SNR-20dB`→-20.0 |

## FHR trace and FIGO 2015 tests (`tests/test_fhr.py`, run 7 Dec 2026: Python suite 289 passed)

Synthetic 4 Hz traces with known answers (a smooth oscillation gives ~10 bpm bandwidth; trapezoid bumps are the
events). Thresholds are FIGO 2015 (Ayres-de-Campos et al., Int J Gynaecol Obstet 131:13-24), see `ml/figo.py`.

| ID | What | Expected |
|---|---|---|
| A01 | Clean 140 bpm trace | nothing removed, 100 % usable |
| A02 | Zeros and NaN | counted as signal loss |
| A03 | 2.5 s gap / 25 s gap | short gap interpolated (and masked), long gap kept missing |
| A04 | 30 and 280 bpm samples | removed as out of range |
| A05 | Single 60-bpm spike; 10-bpm step | spike removed, step kept |
| A06 | Custom artefact limits | respected |
| A07 | Empty / 2-D input (×2) | `ValueError` |
| A08 | CSV with one column; `time_s,fhr` | loaded; fs 4 Hz / from time column |
| A09 | Empty, header-only, non-increasing time, 3 unnamed columns (×4) | `ValueError` |
| A10 | `.txt` file | `ValueError` |
| A11 | Abrupt 40-bpm drop held 60 s | kept (real deceleration, not an artefact) |
| A12 | New level after a 50 s gap | accepted |
| A13 | Unsettled 190/100 burst | rejected |
| A14 | Normal 40-min trace | baseline 140 ± 1.5, variability 5-25, no events, **normal** |
| A15 | Baseline 158 / 165 / 112 / 105 / 95 bpm for 30 min (×5) | normal / suspicious (tachy) / normal / suspicious (brady) / pathological (< 100) |
| A16 | 165 bpm for only 8 min | not tachycardia (needs > 10 min) |
| A17 | Accelerations (×5): 20 bpm × 25 s; ~13 bpm; ~10 s; 40 s onset; 12 bpm × 12 s at 30 weeks | 1 / 0 / 0 / 0 / 1 |
| A18 | 30-bpm decelerations (×3): 10 s onset; 40 s onset; 3.7 min | variable / late-type / prolonged |
| A19 | ~13-bpm dip | not a deceleration |
| A20 | Deceleration > 5 min | **pathological** |
| A21 | Bandwidth 3 bpm 70 / 40 min; 32 bpm 45 / 25 min (×4) | reduced / not / increased / not |
| A22 | Synthetic contractions 70 / 30 / 200 s (×3) | all detected / none / none (FIGO 45-120 s) |
| A23 | Late-type deceleration with every contraction, 45 min | repetitive late → **pathological** |
| A24 | Variable deceleration with every contraction | repetitive → **suspicious** |
| A25 | Decelerations, no UC | category not assessable, listed under `not_assessed` |
| A26 | No signal at all | not assessable, no baseline |
| A27 | `classify()` against every Table-1 rule | as Table 1 |
| A28 | Every FIGO constant | equals the quoted value |
| A29 | Two decelerations that do not quite return to baseline | two events, not one prolonged |
| A30 | Pathological trace that is also tachycardic | category pathological, reasons list both |

## Acidaemia model tests (`tests/test_acidaemia.py`, run 8 Dec 2026: Python suite 300 passed)

B01-B06 use synthetic inputs (run in CI); B07-B11 check the committed split and the outputs of
`ml.train_acidaemia` / `ml.acidaemia_confound` (skipped when `outputs/` is absent). The model is cut from the
product (MODEL_CARD M1b); these tests keep the negative result reproducible.

| ID | What | Expected |
|---|---|---|
| B01 | Outcome threshold | pH ≤ 7.05 (Chudáček 2014); 7.05 → 1, 7.051 → 0 |
| B02 | Split of 552 with 44 positives | deterministic, disjoint, test 138 with 11 positives, folds 0-4 with 6-7 positives |
| B03 | Wilson CI for 6/11 and 0/10 | 0.280-0.787; lower bound 0 |
| B04 | Youden threshold, sensitivity / specificity on separable data | threshold between classes; 1.0 / 1.0 |
| B05 | Calibration of perfect and constant-0.5 predictions | Brier 0 and 0.25 |
| B06 | Dataset row choice and per-hour rates | stage 1 when present, else whole record; 6 accelerations in 30 min → 12 / h |
| B07 | Committed split | 552 unique records; test 138/11, train 414/33; equals a rebuild |
| B08 | Test predictions file | only test records, 138 rows |
| B09 | Metrics file | counts add up; AUC inside its CI; selection on training CV |
| B10 | Exported logistic-regression parameters | reproduce the saved test scores without sklearn |
| B11 | Confound check | FHR features alone (recordings with a second stage, no signal loss) CV AUC < 0.6 |

## Heartbeat estimator tests (`tests/test_heartbeat.py`, run 8 Dec 2026: Python suite 312 passed)

Synthetic signals with a known rate; no raw data needed (run in CI). M03 found the halved-rate bug described in
MODEL_CARD (M2).

| ID | What | Expected |
|---|---|---|
| M01 | Envelope pulse train at 140 bpm | 140 ± 1 bpm, quality > 0.5 |
| M02 | Flat envelope | no rate |
| M03 | 4-lead mixture: maternal 80 bpm (10× amplitude) + fetal 115 / 140 / 165 bpm + noise (×3) | fetal rate ± 2 bpm, ≥ 80 % coverage, ~80 maternal peaks in 60 s |
| M04 | 150-Hz tone bursts at 150 bpm (PCG) | 150 ± 2 bpm |
| M05 | White noise | ≤ 50 % of windows get an estimate |
| M06 | 2-D PCG, too-short PCG / ECG | `ValueError` |
| M07 | Reference beats at 120 bpm with a 7.5-s hole | 120 / none / 120 |
| M08 | Unverified beats over 4 s; a doubled annotation | no reference for the window |
| M09 | `score` on known errors | coverage 2/3, MAE 5, 50 % within ± 5, bias +5 |
| M10 | Search band | covers < 110 and > 160 bpm (FIGO brady- / tachycardia not clipped); 10-s window |

## Maternal risk tests (`tests/test_maternal_model.py`, run 8 Dec 2026: Python suite 326 passed)

| ID | What | Expected |
|---|---|---|
| K01 | Split of synthetic data with copies and conflicting labels | copies dropped; every feature vector (both labels) in one split |
| K02 | Split twice | identical |
| K03 | ECE of perfect predictions; 90 % confidence at 50 % accuracy | 0; 0.4 |
| K04 | Temperature scaling | T = 1 is identity; rows sum to 1; overconfident scores give T > 1 |
| K05 | `top_factors` | ordered by absolute SHAP, direction raises / lowers |
| K06 | Committed split | 452 unique rows, 273 / 90 / 89, no vector in two splits |
| K07 | Metrics file | confusion matrix sums to 89; F1 inside its CI; chosen on validation; beats majority class |
| K08 | Naive row split | most of its test rows have a copy in training; its F1 is higher than the honest one |

## Pregnancy timeline tests (run 8 Dec 2026: Python suite 369 passed)

`tests/test_gestation.py`, `tests/test_alerts.py`, `tests/test_pregnancy_db.py`; ADR-0012.

| ID | What | Expected |
|---|---|---|
| V01 | EDD from LMP and back, incl. a leap day | LMP + 280 days |
| V02 | GA days / weeks / label | 172 days = "24+4" |
| V03 | Date before LMP; > 45 weeks; 44+6 | refused / refused / accepted |
| V04 | LMP or EDD only; both agreeing (±1 day); disagreeing; neither | resolved / accepted / `ValueError` / `ValueError` |
| V05 | Trimester boundaries 13+6, 14+0, 27+6, 28+0 (×4) | 1, 2, 2, 3 |
| V06 | Label rounds down to completed days | 6 → "0+6", 7 → "1+0" |
| L01 | FIGO pathological / suspicious / not assessable (×3) | A1 Urgent / A2 Review / A3 Re-scan |
| L02 | Normal CTG | no alert |
| L03 | Recording FHR range | equals FIGO 110-160 (`ml/figo.py`) |
| L04 | Recording FHR 109.9 / 110 / 160 / 160.1 (×4) | A4 / none / none / A4 ("confirm with a CTG") |
| L05 | Recording with 30 % / 50 % coverage | A5 Re-scan (no rate alert) / none |
| L06 | FHR drop of 20 bpm in 14 days; in 15 days; 19 bpm | A6 / none / none |
| L07 | Drop to a low-coverage recording | no A6 |
| L08 | Area ratio 0.339 / 0.34 (×2) | none / A7 (ASE 2023) |
| L09 | Large area ratio with TTA flag; heart not found | A8 Re-scan only |
| L10 | HC z -1.89 / -1.88 / 1.88 / 1.89 (×4) | A9 / none / none / A9 |
| L11 | Small HC but plane not confirmed | A8 Re-scan only |
| L12 | Maternal high / mid / low (×3) | A10 / none / none |
| L13 | Four alerts at once | order A1 (Urgent), A7, A10 (Review), A8 (Re-scan) |
| L14 | Missing modules; no visit | listed "not done at this visit"; "No visit recorded" |
| L15 | Parent text of five alerts | no diagnosis or finding words; reason carries the GA |
| L16 | History replay | earlier alert kept in history; latest visit normal → no open alert |
| W01 | Create-all | four tables |
| W02 | Demo seed | 4 patients, all `is_demo` with note, every result sourced "(demo)", GA consistent |
| W03 | Demo scenarios | open alerts A: none; B: Urgent A1; C: Re-scan A5 + Review A10; D: Review A6 + A9 |
| W04 | Seed twice; reset | idempotent; rebuilt |
| W05 | Delete a patient | visits and alerts deleted |
| W06 | Visit for a missing patient | `IntegrityError` (FK on) |
| W07 | Demo D trend alert | from two recordings 7 days apart, says "design choice" |

## Pregnancy API tests (`tests/backend/test_pregnancy_api.py`, run 8 Dec 2026: Python suite 385 passed)

Synthetic recordings with a known answer (CTG at 140 / 95 bpm, abdominal ECG mixtures, heart-sound bursts) and the
random-weight head U-Net, so no raw data or trained ultrasound weights are needed; the maternal model is the committed
one. Each test has normal, boundary and negative inputs; model-missing cases return 503.

| ID | What | Expected |
|---|---|---|
| T62 | Demo login doctor / parent; parent without or with an unknown patient; unknown role | tokens and `/auth/me`; 422 / 404 / 422 |
| T63 | No token, malformed, wrong secret, expired (1 s after expiry vs 1 s before), parent on doctor endpoints | 401 ×3, `expired`, valid; 403; `/health` needs no token |
| T64 | Patient from LMP / EDD; no date, empty name, dates 10 days apart, future LMP; dates 1 day apart | EDD = LMP + 280, GA "14+2"; 422 ×4; 201 |
| T65 | Visit GA; on the LMP day; before LMP, future, pregnancy > 45 weeks; unknown patient / visit | 200 days = "28+4", 3rd trimester, 5 modules not done; GA 0; 422 ×3; 404 ×2 |
| T66 | CTG 40 min at 140 bpm (with / without time column); 9.9 min; empty, text, 4 columns, binary; fs 0; unknown visit | normal, baseline 140 ± 2, no alert; 400 ("10 minutes") ×6; 404 |
| T67 | CTG at 95 bpm, then replaced by 140 bpm | pathological → Urgent A1 open; then no alert, A1 resolved, one CTG result |
| T68 | Abdominal ECG 140 bpm (4 channels, maternal 80 bpm); heart-sound WAV 150 bpm at 4 kHz | 140 ± 2, coverage ≥ 0.8, 80 ± 3 maternal beats; 150 ± 2, resampled to 2 kHz |
| T69 | No fs; unknown kind; 5-s recording; not a WAV; non-numeric CSV | 400 / 422 / 400 / 400 / 400; nothing stored |
| T70 | Recording at 100 bpm; then noise | Review A4 (< 110, FIGO 2015); then Re-scan A5 open and A4 resolved |
| T71 | Ultrasound: heart model missing; auto without plane classifier; explicit head; GIF | 503; 422 "nothing stored"; head result stored without images, GA from the visit, plane `null`; 415 |
| T72 | Maternal high-risk and low-risk vitals; heart rate 120 (above training max 90); diastolic ≥ systolic, temperature in °C, missing fields; unknown visit | high risk + A10, 3 top factors, probabilities sum to 1; low risk, no alert; flagged `HeartRate`; 422 ×3; 404 |
| T73 | Maternal model missing | 503 `model_not_loaded`; CTG upload still works |
| T74 | Seeded alerts: order; acknowledge twice; resolve twice; acknowledge resolved; unknown; bad filter | Urgent first, levels descending; acknowledged (idempotent); resolved, then 409 ×2; 404; 422 |
| T75 | Seeded patient list | B (Urgent), C, D (Review, by name), A (none); all demo with note; detail level Urgent, 3 visits, disclaimer |
| T76 | Seeded Demo D timeline | 5 series heart first; bands 110-160, < 0.34, 3-97; two FHR points ≥ 20 bpm apart; HC point flagged |
| T77 | Parent view of Demo B with its own token; of Demo A; doctor preview of Demo A | plain messages (no banned words), Urgent first, checks listed, no alerts / results; 403; no messages |

## How to run

```powershell
python -m pytest -v                     # all Python tests (T + U)
python -m pytest tests/backend -v       # API tests only
cd frontend; npm run build; npm run test:smoke   # SMOKE_PORT=3177 if port 3123 is busy
# E2E (backend on :8000 and `next start` on :3000 running):
python scripts/ui_e2e.py
```

## Backend API test cases (`tests/backend/test_api.py`)

| ID | Type | Input | Expected | Result |
|---|---|---|---|---|
| T01 | Normal | `GET /health` with model loaded | 200, `status=ok`, `model_loaded=true` | Pass |
| T02 | Normal | `GET /model-info` | 200, input size, epoch, disclaimer | Pass |
| T03 | Normal | `GET /docs`, `/openapi.json` | 200; all 3 endpoints documented | Pass |
| T04 | Normal | Valid 320×240 PNG + pixel size 0.1 | 200; mask and overlay PNGs at original size; quality block; disclaimer | Pass |
| T05 | Normal | Valid RGB JPEG | 200 (converted to grayscale) | Pass |
| T06 | Normal | Valid PNG, no pixel size | 200; HC and area are `null`; warning flag | Pass |
| T07 | Normal | Valid PNG + pixel size 0.2 | Semi-axis mm = px × 0.2; HC > 0 | Pass |
| T08 | Boundary | 64×64 image (minimum side) | 200 | Pass |
| T09 | Boundary/negative | 32×32 image | 400 `invalid_image` | Pass |
| T10 | Boundary | File exactly at the size limit | 200 | Pass |
| T11 | Boundary | File 1 byte over the limit | 413 `file_too_large` | Pass |
| T12 | Negative | 11 MB upload (limit 10 MB) | 413 | Pass |
| T13 | Negative | Truncated (corrupted) PNG | 400 `invalid_image` | Pass |
| T14 | Negative | Random bytes declared as PNG | 400 | Pass |
| T15 | Negative | Empty file | 400 | Pass |
| T16 | Negative | PDF (`application/pdf`) | 415 `unsupported_media_type` | Pass |
| T17 | Negative | Real GIF renamed / declared as PNG | 415 (actual format checked) | Pass |
| T18 | Negative | `pixel_size_mm` = −0.1, 0, 5, `abc` | 422 `validation_error` (×4) | Pass |
| T19 | Negative | No file field | 422 | Pass |
| T20 | Negative | Checkpoint missing | `/health` → `degraded`; `/predict` and `/model-info` → 503 `model_not_loaded` | Pass |
| T21 | Normal | PNG + pixel size + GA 22.0 weeks | `growth` block; standard median 196.3 mm (published value at 22 weeks) | Pass |
| T22 | Normal | No GA | `growth` is `null` | Pass |
| T23 | Normal | GA but no pixel size | `growth` is `null` and a flag explains why | Pass |
| T24 | Boundary/negative | GA = 13.9, 40.5, −1, `abc` | 422 (×4) | Pass |
| T25 | Normal | `GET /reference/hc-centiles` | 53 points 14–40 weeks; 50th centile at 14 weeks = 97.9 mm (published) | Pass |
| T26 | Normal | Plane checkpoint present | `/health` → `plane_model_loaded=true`; `/model-info` has `plane_classifier` | Pass |
| T27 | Normal | Gate passes (threshold 0) | `plane_check.status=pass`, probabilities sum to 1, HC reported | Pass |
| T28 | Normal | Gate warns (threshold > 1), pixel size + GA | `status=warn`, "please re-acquire" message, `measurement_withheld=true`; HC, area and centile `null`; overlay still returned | Pass |
| T29 | Normal | Gate warns + `override_plane_check=true` | `overridden=true`, "Measured anyway", HC reported | Pass |
| T30 | Boundary | No plane checkpoint | `status=unavailable`, measurement not withheld | Pass |
| T31 | Normal/negative | `POST /plane-check` | 200 block (warn / unavailable); PDF → 415; junk bytes → 400 | Pass |
| T32 | Negative | `override_plane_check=maybe` | 422 | Pass |
| T33 | Normal | Default `/predict` (TTA on) | `uncertainty` block: 8 passes, disagreement in [0, 1], thresholds from the committed calibration; uncertainty PNG at original size | Pass |
| T34 | Normal | `uncertainty=false` | `uncertainty` and its PNG are `null` | Pass |
| T35 | Normal | Thresholds forced to −1 | `low_reliability=true`, reasons, first quality flag "Low reliability, re-scan recommended" | Pass |
| T36 | Boundary | No calibration file | No flag, `thresholds=null` | Pass |
| T37 | Normal | Plane gate warns + TTA | TTA HC mean/SD/passes withheld with the measurement; disagreement still reported | Pass |
| T38 | Normal/negative | `/model-info`; `uncertainty=sometimes` | `uncertainty` info (8 passes, primary HC); 422 | Pass |
| T39 | Normal | `/ctg/examples` and `/ctg/predict` for each of the 6 held-out examples | Predicted class = expert label; probabilities sum to 1; 5 SHAP factors; different-patients note | Pass |
| T40 | Negative | CTG body with a missing field, unknown field, LB 300, AC −0.1, ASTV 101, Tendency 2, `"abc"`, `"NaN"` | 422 `validation_error` (×8) | Pass |
| T41 | Boundary | CTG model missing | `/health` → `ctg_model_loaded=false`; `/ctg/predict` → 503; `/screening/summary` still 200 | Pass |
| T42 | Normal | Summary for normal / Pathological / Suspect / HC z −2.1 / plane warn / low reliability / empty | Routine / Urgent / Review ×4 / Insufficient data | Pass |
| T43 | Normal | Summary with plane warn + withheld + Pathological CTG | Drivers R1 then R4; HC centile not assessed; 6 rules; caveat; disclaimer | Pass |
| T44 | Negative | Summary with invalid CTG class, plane status, centile 120, probability 1.5, unknown field | 422 (×5) | Pass |
| T45 | Normal | `/model-info`, `/openapi.json` | `ctg_classifier` with test macro-F1 > 0.9 and 3-model comparison; CTG and summary paths documented | Pass |
| T46 | Normal | `GET /health` with a heart checkpoint | `heart_model_loaded=true` | Pass |
| T47 | Normal | `POST /heart/predict`, random-weight heart model | 200; sizes, `ctr_source`, reference note, CTR definition; no ratio without both structures (flag says why) | Pass |
| T48 | Normal | `/heart/predict` with `uncertainty=true` | 8 passes, per-pass CTRs, disagreement in [0, 1], heat map | Pass |
| T49 | Negative | `/heart/predict` without heart checkpoint | 503 `model_not_loaded` | Pass |
| T50 | Negative | `/heart/predict` text file / corrupt PNG | 415 / 400 | Pass |
| T51 | Boundary | `POST /analyze` without plane classifier | `rejected`, `detected=unavailable`, asks for an explicit choice | Pass |
| T52 | Normal | `/analyze` with `analysis=heart` | heart block, `overridden=true` | Pass |
| T53 | Normal | `/analyze` with `analysis=head` | head block (the `/predict` response) | Pass |
| T54 | Normal | `/analyze` auto, gate never passes, low P(thorax) | `rejected` with re-acquire message, no result blocks | Pass |
| T55 | Normal | `/analyze` auto, gate always passes | `head`, plane check pass, measurement not withheld | Pass |
| T56 | Negative | `/analyze` heart choice without heart checkpoint | 503 | Pass |
| T57 | Negative | `analysis=lung`, pixel size −1, GA 50 (×3) | 422 | Pass |
| T58 | Normal | `/model-info`, `/openapi.json` | `heart_model` (channels, FOCUS test n = 50), `routing` threshold; new paths documented | Pass |
| T59 | Normal | `POST /health-summary`, heart image + normal CTG + low CTR reliability | Review recommended; sections Heart → Growth → Image quality; R5 driver; CTR ± SD as information | Pass |
| T60 | Normal | Same body to `/screening/summary` | Identical response (alias) | Pass |
| T61 | Negative | `analysis_type=lung`, CTR 0 / 3, CTR SD −0.1 (×4) | 422 | Pass |

The API tests use random-weight checkpoints written to a temp folder, so the gate outcome is forced through the
stored threshold (0 → always pass, 1.01 → always warn). They test the contract, not classifier accuracy.

## INTERGROWTH-21st verification (`tests/test_intergrowth.py`)

Equations from Papageorghiou et al., *Lancet* 2014;384:869-79, Table 2; reference values from the official
INTERGROWTH-21st table (`tests/data/intergrowth21_fetal_hc_zscores.csv`, transcribed from
intergrowth21.com `grow_fetal-zs_hc_table.pdf`).

| ID | Case | Result |
|---|---|---|
| G01 | All 189 published cells (14–40 weeks × z −3…+3) reproduced within 0.06 mm (185 identical after rounding to 0.1 mm; 4 differ by one rounding unit at .x5 boundaries) | Pass |
| G02 | Published medians at 14, 20, 30, 40 weeks (×4) | Pass |
| G03 | HC at the median → z = 0, 50th centile | Pass |
| G04 | z ±1.88 ↔ 3rd / 97th centile | Pass |
| G05 | HC at z = −2.5 is flagged outside the 3rd–97th range | Pass |
| G06 | GA 13.9, 40.1, 0, −5 rejected (×4) | Pass |
| G07 | SD increases with gestational age | Pass |
| G08 | Centile curves cover 14–40 weeks and are ordered | Pass |

## ML test cases (`tests/test_*.py`)

| ID | File | Case | Result |
|---|---|---|---|
| U01 | test_masks | Filling a 1-px synthetic outline gives the expected ellipse area (±2 %) and centre | Pass |
| U02 | test_masks | Fixed pipeline: mask still non-empty after downsizing to 128 px | Pass |
| U03 | test_masks | **Bug regression:** old resize-then-fill pipeline produces an (almost) empty mask | Pass |
| U04 | test_masks | Empty annotation is rejected | Pass |
| U05 | test_masks | *data*: all 999 real HC18 masks are non-empty (1–90 % foreground) | Pass |
| U06 | test_metrics | Empty target + empty prediction is NaN, **not 1.0** | Pass |
| U07 | test_metrics | Perfect prediction: Dice = IoU = 1 | Pass |
| U08 | test_metrics | Empty prediction on non-empty target: Dice = 0 | Pass |
| U09 | test_metrics | Half overlap: Dice 0.5, IoU 1/3 | Pass |
| U10 | test_metrics | Soft Dice loss ≈ 0 for a correct prediction | Pass |
| U11 | test_split | Group ID parsing (`014_3HC.png` → `014`), bad names rejected | Pass |
| U12 | test_split | Split is deterministic and no group appears in two splits | Pass |
| U13 | test_split | Different seed gives a different split | Pass |
| U14 | test_split | *data*: committed split == regenerated split, 70/15/15 ± 3 %, no leakage | Pass |
| U15 | test_dataset | Preprocessing shape/dtype/range | Pass |
| U16 | test_dataset | Augmentation keeps the mask binary and aligned with the image | Pass |
| U17 | test_dataset | Augmentation is reproducible for a fixed seed | Pass |
| U18 | test_geometry | Circle perimeter exact (2πr) | Pass |
| U19 | test_geometry | Ellipse a=10, b=5 perimeter = 48.4422411 (rel. 1e-8) | Pass |
| U20 | test_geometry | Degenerate ellipse (b=0) → 4a | Pass |
| U21 | test_geometry | Negative axis rejected | Pass |
| U22 | test_geometry | Fit recovers a drawn ellipse (axes ±1.5 px, angle ±1°) | Pass |
| U23 | test_geometry | Angle refers to the major axis for a tall ellipse | Pass |
| U24 | test_geometry | Empty mask → no fit | Pass |
| U25 | test_geometry | Largest component removes specks | Pass |
| U26 | test_geometry | HC is correct after the anisotropic 800×540 → 256×256 → 800×540 round trip (±1 %) | Pass |
| U27 | test_geometry | *data*: reference outlines reproduce the CSV HC within 0.1 mm (100 images) | Pass |
| U28 | test_inference | Full-resolution Dice/IoU helper | Pass |
| U29 | test_inference | Prediction returned at original resolution, probabilities in [0, 1] | Pass |
| U30 | test_inference | Non-grayscale input rejected | Pass |
| U31 | test_inference | No pixel size → no HC | Pass |
| U32 | test_inference | *data + checkpoint*: trained model within 10 mm on 5 held-out test images | Pass |

## Plane quality gate test cases (`tests/test_planes.py`)

| ID | Case | Result |
|---|---|---|
| P01 | Letterbox keeps the aspect ratio and pads with black | Pass |
| P02 | ImageNet normalisation gives the same result for uint8 and float input | Pass |
| P03 | Temperature scaling recovers a known over-confidence factor (T ≈ 3) | Pass |
| P04 | ECE is 0 for calibrated and 0.24 for over-confident toy predictions | Pass |
| P05 | Gate score = P(brain) × P(TT \| brain) | Pass |
| P06 | Threshold rule meets the target TT recall and is the largest such threshold | Pass |
| P07 | GPU augmentation keeps shape and range | Pass |
| P08 | Official CSV parsing (`;`, trailing-space column), labels and sub-labels | Pass |
| P09 | Split: official test untouched, train/val patient-disjoint, deterministic | Pass |
| P10 | `PlaneClassifier.check` probabilities, pass decision and sub-plane only for brain | Pass |
| P11 | Colour (3-D) input rejected | Pass |
| P12 | Unknown plane label rejected | Pass |
| P13 | Split file round trip | Pass |

## TTA uncertainty test cases (`tests/test_uncertainty.py`)

| ID | Case | Result |
|---|---|---|
| Q01 | Undoing each geometric transform (×6) recovers the image inside the valid region | Pass |
| Q02 | Flip is exact; a zoom-in marks the lost border as invalid | Pass |
| Q03 | Gamma changes intensity only (no geometric undo) | Pass |
| Q04 | Stub segmenter on a clean ellipse: 8 HCs, mean = Ramanujan HC (±3 %), CV < 1 %, low disagreement | Pass |
| Q05 | No pixel spacing → no HC mean / SD | Pass |
| Q06 | Blank image → no HC, disagreement 0 | Pass |
| Q07 | Colour input rejected | Pass |
| Q08 | Reliability reasons: CV, disagreement, failed fits; no calibration → no flag | Pass |
| Q09 | Uncertainty heat-map overlay keeps the image where SD = 0 | Pass |

## CTG test cases (`tests/test_ctg.py`)

| ID | Case | Result |
|---|---|---|
| C01 | 21 feature definitions in UCI order with valid ranges | Pass |
| C02 | Split keeps duplicate records together, ~70/15/15, stratified, deterministic (synthetic data) | Pass |
| C03 | Committed model and examples exist; examples cover all classes and come from the test split | Pass |
| C04 | Each held-out example is predicted as its expert label; probabilities sum to 1 | Pass |
| C05 | Top SHAP factors sorted by magnitude with valid feature names and directions | Pass |
| C06 | Prediction is deterministic | Pass |
| C07 | *data*: 2,126 records, NSP counts 1,655 / 295 / 176, AC is a per-second rate | Pass |
| C08 | *data*: committed split equals the regenerated split | Pass |

## Fetal health summary test cases (`tests/test_fusion.py`)

| ID | Case | Result |
|---|---|---|
| F01 | Head image, all inputs unremarkable → Routine; the CTR is listed as not assessed | Pass |
| F02 | R1: pathological CTG → Urgent review | Pass |
| F03 | R1 wins over R6/R7/R8 and is listed first | Pass |
| F04 | R2: suspect CTG → Review recommended | Pass |
| F05 | R6: HC z −1.9 / +2.4 → Review recommended, section Growth (×2) | Pass |
| F06 | R6 boundary: \|z\| = 1.88 stays Routine | Pass |
| F07 | R7: plane warn with withheld / overridden measurement (×2) | Pass |
| F08 | R8: HC low reliability → Review recommended | Pass |
| F09 | Missing inputs are listed as not assessed, not assumed normal | Pass |
| F10 | Ultrasound only and CTG only | Pass |
| F11 | No input → Insufficient data (4 items not assessed) | Pass |
| F12 | Unavailable plane check → not assessed | Pass |
| F13 | Caveats: different patients (FOCUS, HC18, FETAL_PLANES_DB, UCI) and no CTR reference range | Pass |
| F14 | Unknown CTG class / plane status / analysis type rejected | Pass |
| F15 | Heart image: Routine; diameter CTR ± SD information only; area ratio 0.24 → "Heart size" unremarkable | Pass |
| F16 | Diameter CTR 0.2 / 0.44 / 0.75 alone does not change the level (×3) | Pass |
| F17 | R4: heart image without heart/thorax → Review recommended, no CTR reported | Pass |
| F18 | R5: CTR low reliability → Review recommended | Pass |
| F19 | Pathological CTG still escalates with a heart image (R1 before R5) | Pass |
| F20 | R7: view not recognised → Review recommended; CTR not assessed | Pass |
| F21 | Sections are Heart → Growth → Image quality, each with its own not-assessed list | Pass |
| F22 | Drivers of equal level are ordered heart first | Pass |
| F23 | Heart image without TTA lists the heart uncertainty as not assessed | Pass |
| F24 | Nine rules documented; R3 cites ASE 2023 and 0.34 | Pass |
| F25 | Area-ratio limit equals ASE 2023 (0.34) | Pass |
| F26 | Area ratio 0.339 / 0.34 / 0.45 on a reliable measurement (×3) | Routine / Review (R3) / Review (R3) |
| F27 | Area ratio 0.46 with TTA low reliability | only R5 (re-scan); area ratio "not classified" |
| F28 | Area ratio 0.40 without TTA; area ratio missing | R3 "uncertainty not checked"; "not assessed" |

## Fetal heart test cases (`tests/test_focus.py`, `tests/test_heart.py`)

| ID | Case | Result |
|---|---|---|
| H01 | Ellipse annotation parsing (`x y a b theta class`), `thoracic` alias, missing class / bad line rejected | Pass |
| H02 | CTR uses the minor axes whatever the parameter order; zero-size thorax rejected | Pass |
| H03 | CTAR equals the ellipse-area ratio | Pass |
| H04 | P_CTR equals the FOCUS paper formula 1 − \|R_true − R_pred\| / R_true | Pass |
| H05 | Pixel hash detects identical pixels only (shape and value changes detected) | Pass |
| H06 | Split removes duplicates and cross-split patients, never drops official test images, deterministic | Pass |
| H07 | Images without a patient match are their own group | Pass |
| H08 | Committed split: 300 rows, 296 kept, all matched to FETAL_PLANES_DB, no duplicate image or patient across splits, 196/50/50 | Pass |
| H09 | *data*: committed split equals regeneration from the annotation files; CTR of `training/001` = 68.6 / 175.6 | Pass |
| H10 | Two-channel U-Net output shape; head model (1 channel) unchanged | Pass |
| H11 | `measure()` recovers CTR and CTAR from ideal ellipse masks | Pass |
| H12 | Low-resolution map is rescaled to the non-square original before fitting | Pass |
| H13 | No heart found → no ratio (never a made-up value) | Pass |
| H14 | Mask loader rejects an empty mask and a heart outside the thorax | Pass |
| H15 | Dice, HD95 and toolkit ellipse rasterisation | Pass |
| H16 | Agreement statistics (MAE, bias, limits of agreement) | Pass |
| H17 | Segmenter runs from a checkpoint; wrong input shape rejected | Pass |
| H18 | *data*: dataset masks non-empty after resizing and augmentation; heart smaller than thorax | Pass |
| H19 | Heart TTA runs all 8 passes and returns per-structure SD maps | Pass |
| H20 | Reliability reasons use the validation thresholds; no calibration → no flag | Pass |

## Routing test cases (`tests/test_routing.py`)

| ID | Case | Result |
|---|---|---|
| R01 | Confirmed trans-thalamic head plane → head | Pass |
| R02 | Confident thorax → heart | Pass |
| R03 | Heart threshold boundary is inclusive (exactly at threshold → heart, just below → re-acquire) | Pass |
| R04 | Other planes → re-acquire, message names the plane | Pass |
| R05 | Explicit user choice overrides and keeps the detection; unknown choice rejected | Pass |
| R06 | Threshold rule keeps the target recall (8 of 10 at 80 %) | Pass |
| R07 | Committed calibration meets its rule (validation thorax recall ≥ 95 %, < 2 % non-thorax to heart) | Pass |

## Frontend smoke test (`frontend/tests/smoke.test.mjs`)

| ID | Case | Result |
|---|---|---|
| S1 | Landing page renders the heart-first pitch ("Fetal Heart & Health Screening"), the four-chamber hero, "What we do not claim" and the disclaimer | Pass |
| S2 | `/scan`, `/ctg`, `/report`, `/evidence` render with their heart-first titles; `/scan` shows the Detect/Heart/Head choice and the pixel-spacing input for head images | Pass |
| S3 | Old `/model` link redirects (307) to `/evidence`; unknown route returns 404 | Pass |
| S4 | `/login`, `/patients`, `/patients/1`, `/patients/1/visit/1`, `/parent/1` render with the disclaimer; the sample CTG and abdominal-ECG files are served | Pass |

## End-to-end UI check (`scripts/ui_e2e.py`)

Real Chrome, real backend, trained models on the GPU, against the **production build** of the heart-first UI
(Overview, Ultrasound, Heart rate, Health summary, Evidence). Workspace pages are reached through the in-app links
so the shared session (ultrasound → CTG → summary) is tested as a user would use it. Images: the bundled dataset
samples (FOCUS test 008 and 044, HC18 794, a FETAL_PLANES_DB test femur) and HC18 test-split files uploaded directly
(`006_HC.png`, `544_HC.png`). Log: `docs/evidence/ui_e2e_run.txt` (4 Dec 2026).

| ID | Case | Result |
|---|---|---|
| E01 | Landing: heart-first rebrand, four-chamber hero replay, pipeline, disclaimer, "Model ready" | Pass |
| E02 | Ultrasound workstation: empty state, Detect/Heart/Head choice, 5 dataset sample images | Pass |
| E03 | FOCUS test 008 → route badge HEART; CTR 0.461 ± 0.005 vs reference 0.435 (asserted within 0.05); reliability OK; reference note cites ASE 2023 (area ratio < 0.34) | Pass (rerun 8 Dec 2026) |
| E04 | Heart viewport switches to the TTA uncertainty map | Pass |
| E05 | Print report for the heart result (heart section, CTR) renders (screenshot + PDF) | Pass |
| E06 | Light chart-paper theme by default; dark (night shift) toggles and back | Pass |
| E07 | FOCUS test 044 (worst CTR error of the test set) → heart route, "Low: re-scan" flag shown | Pass |
| E08 | `006_HC.png` → route RE-ACQUIRE; "Analyse as head" measures HC 67.3 mm vs reference 67.84 mm (within 5 mm), plane warning kept ("Measured anyway") | Pass |
| E09 | Corrupted upload shows the API's 400 message | Pass |
| E10 | Wrong file type is rejected in the browser | Pass |
| E11 | Evidence locker: live heart, routing, head, plane-gate and CTG metrics with figures (tabs) | Pass |
| E12 | Mobile (390 px): landing and heart results render, no horizontal scroll | Pass |
| E13 | Gestational age outside 14–40 weeks rejected in the form (Analyse disabled) | Pass |
| E14 | `544_HC.png` with GA 20+0 → route HEAD, plane check PASS, centile 42nd and chart | Pass |
| E15 | `544_HC.png`: HC shown as HC ± TTA SD (170.9 ± 1.6 mm), reliability OK | Pass |
| E16 | Head viewport switches to the TTA uncertainty map | Pass |
| E17 | Fetal health summary from the head image alone: Routine; fetal heart rate and heart ultrasound listed as not assessed | Pass |
| E18 | CTG page: "one recording gives one verdict" explainer; 6 neutral sample buttons (A–F, no labels); Sample B → NORMAL; the doctors' label is shown only after classifying ("doctors said Normal"); summary Routine, heart rate assessed | Pass |
| E19 | Sample C → PATHOLOGICAL (doctors agree) → Urgent review, R1 lit in the decision trace, session tray updated; printed report includes it | Pass |
| E20 | Out-of-range CTG input (LB 400 bpm) rejected in the form | Pass |
| E21 | Heart image + Normal CTG in a fresh session → Routine; Heart section first with the CTR; HC centile not assessed | Pass |
| E22 | `794_HC.png` → head route, reliability "Low: re-scan" | Pass |
| E23 | Femur image → route RE-ACQUIRE ("fetal femur"); forcing heart reports no CTR (never a made-up value) | Pass |
| E24 | Swagger UI lists `/analyze`, `/heart/predict` and the other endpoints | Pass |

### Pregnancy monitor (`scripts/ui_e2e_pregnancy.py`, run 8 Dec 2026, log `docs/evidence/ui_e2e_pregnancy_run.txt`)

Doctor dashboard → patient timeline → new visit (heart first) → alert → parent view, on the production build with the
live backend and models. The demo data are re-seeded before and after the run. The sample files are cut from public
data by `scripts/make_web_samples.py` (`frontend/public/samples/ATTRIBUTION.md`). The full run of
`scripts/ui_e2e.py` (E01–E24) was repeated the same day and passed (`docs/evidence/ui_e2e_run.txt`).

| ID | Case | Result |
|---|---|---|
| E25 | `/patients` without login → `/login` (demo roles, "not real authentication"); doctor login → dashboard, role chip | Pass |
| E26 | Dashboard order B (Urgent), C, D (Review), A (no open alert); handwritten "demo data" tags; active-alerts panel with patient names | Pass |
| E27 | Demo D timeline: FHR, area ratio, CTR, HC centile and maternal panels with cited bands (FIGO 2015, ASE 2023, INTERGROWTH-21st); A6 trend and A9 alerts; table view | Pass |
| E28 | New visit, step 1: sample CTU-UHB 1007 → FIGO pathological; FHR plot with baseline and 110–160 band; reasons; not assessed | Pass |
| E29 | Step 2: sample Matonia B1-05 abdominal ECG (60 s) → FHR 143 bpm (asserted 110–160) | Pass |
| E30 | Step 3: FOCUS test 008, automatic routing, uncertainty on → heart; area ratio and CTR stored; routing message | Pass |
| E31 | Step 4: maternal vitals example → high risk with three explaining factors | Pass |
| E32 | Step 5 (head last): HC18 544, pixel spacing auto-filled → HC stored with the visit's GA | Pass |
| E33 | Visit summary: Urgent A1 first, Review A10; acknowledge A1 → "acknowledged" | Pass |
| E34 | Timeline gains today's two FHR points; dashboard lists the acknowledged A1 under Demo D, ranked by its open Review alerts | Pass |
| E35 | Parent login (pregnancy number): plain messages, name without the doctor's scenario label, no "pathological / FIGO / bpm / centile / ratio / high risk / falling / small head", disclaimer; another pregnancy refused | Pass |
| E36 | Mobile 390 px: login and dashboard | Pass |

The Phase-1 E01–E12 (before the plane gate) also passed against the **Docker Compose** stack:
`docs/evidence/ui_e2e_docker_run.txt`.

## Model evaluation

Held-out test metrics (Dice 0.973, HC MAE 2.18 mm; plane gate accuracy 94.0 %, TT acceptance 95.7 %) are
documented in [`MODEL_CARD.md`](MODEL_CARD.md), together with the TTA uncertainty evaluation (Spearman ρ 0.27
between HC SD and HC error on the test split).
Fetal heart (FOCUS test, n = 50): Dice heart 0.920, thorax 0.948, CTR MAE 0.038, P_CTR 91.1 %; see the heart section of the model card.

## Known issues

* `npm audit` reports advisories in **build-time tooling only**: PostCSS 8.4.31 bundled inside `next`,
  and minimatch inside the ESLint TypeScript parser. Neither is shipped to the browser, and neither can be
  fixed without breaking upgrades of `next` / `eslint-config-next`. Re-check when upgrading.
