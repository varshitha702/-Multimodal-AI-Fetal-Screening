# CarmentaAI REST API (v1)

Base URL (local): `http://localhost:8000`. Interactive docs: `/docs` (Swagger UI), `/redoc`, schema at `/openapi.json`.

> Academic research prototype, not a medical device. Every prediction response includes this disclaimer.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/analyze` | **Start here.** What does the image show? Routes to the heart pipeline (CTR), the head pipeline (HC) or "re-acquire"; the user can force `heart` or `head` |
| POST | `/api/v1/heart/predict` | Heart and thorax segmentation on a four-chamber view → cardiothoracic ratio (CTR ± SD), area ratio, overlay |
| GET | `/api/v1/health` | Liveness and readiness (`ok`, or `degraded` if the model is not loaded) |
| GET | `/api/v1/model-info` | Architecture, checkpoint, validation Dice, held-out test metrics |
| POST | `/api/v1/predict` | **Plane check**, then segment the fetal head, measure head circumference, optional GA centile, **HC ± SD by test-time augmentation** |
| POST | `/api/v1/plane-check` | Only the standard-plane quality gate (which plane is this; is it trans-thalamic?) |
| POST | `/api/v1/ctg/predict` | CTG record (21 features, JSON) → Normal / Suspect / Pathological + top SHAP factors |
| GET | `/api/v1/ctg/examples` | Six held-out test CTG records (two per class) for the UI's "load example" |
| POST | `/api/v1/health-summary` | **Fetal health summary**, heart first (Heart → Growth → Image quality): Routine / Review recommended / Urgent review. `/screening/summary` is an alias |
| GET | `/api/v1/reference/hc-centiles` | INTERGROWTH-21st HC centile curves (3rd/10th/50th/90th/97th), 14–40 weeks |

**Pregnancy tool** (Brief 4; [details below](#pregnancy-tool-brief-4-m6c)). Demo bearer token required; all except the
parent view need the doctor role.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/auth/demo-login` | Demo login as `doctor` or `parent` (+ `patient_id`) → signed token. **Not real authentication** |
| GET | `/api/v1/auth/me` | Role (and patient) of the token |
| GET / POST | `/api/v1/patients` | List pregnancies, most urgent first / create one from the LMP or EDD |
| GET | `/api/v1/patients/{id}` | Patient, visits with results, active alerts, what the latest visit did not assess |
| POST | `/api/v1/patients/{id}/visits` | New visit (GA computed from the LMP) |
| GET | `/api/v1/visits/{id}` | One visit with its module results |
| POST | `/api/v1/visits/{id}/ctg` | CTG trace CSV → M1 (FIGO 2015) |
| POST | `/api/v1/visits/{id}/heartbeat` | Abdominal ECG CSV or heart-sound WAV → M2 (FHR per 10-s window) |
| POST | `/api/v1/visits/{id}/ultrasound` | Image → the `/analyze` pipeline (heart first, head as one part) |
| POST | `/api/v1/visits/{id}/maternal` | Maternal vitals (JSON) → M4 risk with top factors |
| GET | `/api/v1/patients/{id}/timeline` | Series vs gestational age with reference bands |
| GET | `/api/v1/alerts` | Alerts, most severe first (`status` = active / open / acknowledged / resolved / all; `patient_id`) |
| POST | `/api/v1/alerts/{id}/acknowledge`, `/resolve` | Doctor acknowledges / resolves an alert |
| GET | `/api/v1/patients/{id}/parent` | Parent view: dates, checks done, plain-language follow-ups, no numbers |

### GET /api/v1/health

```json
{ "status": "ok", "model_loaded": true, "plane_model_loaded": true, "ctg_model_loaded": true,
  "heart_model_loaded": true, "version": "1.0.0" }
```

Always returns 200 while the process is up; `status` is `"degraded"` when the segmentation checkpoint failed to
load. `plane_model_loaded` is `false` when the plane classifier is missing; the API then still measures and
every response reports the plane check as `unavailable`.

### POST /api/v1/analyze (auto-routing, heart first)

`multipart/form-data`: `file` (PNG/JPEG, ≤ 10 MB), `analysis` = `auto` (default) | `heart` | `head`,
`pixel_size_mm` and `gestational_age_weeks` (head images only, same ranges as `/predict`), `uncertainty`
(default `true`). Decision (`ml/routing.py`) from the calibrated plane classifier:

1. trans-thalamic head plane (TT gate passes) → `head`: the full `/predict` response in `head`;
2. else P(Fetal thorax) ≥ **0.9236** (chosen on the plane model's validation split: highest threshold with thorax
   recall ≥ 95 %) → `heart`: the `/heart/predict` response in `heart`;
3. else → `rejected`, `heart` and `head` are `null`, `routing.message` says what the image looks like.

`analysis=heart` or `head` is the user's explicit choice: it overrides detection (`routing.overridden = true`,
`routing.detected` keeps what the classifier chose), and `head` also overrides the trans-thalamic gate. Without a
plane classifier, `auto` returns `rejected` with `detected = "unavailable"` and asks for an explicit choice.
503 if the chosen pipeline's model is not loaded; 400/413/415/422 as for `/predict`.

Real result for FOCUS test image `testing/images/050.png` (abridged; local GPU server):

```json
{ "routing": { "analysis_type": "heart", "detected": "heart", "requested": "auto", "overridden": false,
               "p_thorax": 0.993, "heart_threshold": 0.9236, "tt_threshold": 0.1379,
               "message": "Fetal thorax / heart view (P(thorax) = 0.99): heart analysis." },
  "plane_check": { "status": "warn", "plane": "Fetal thorax", "...": "..." },
  "heart": { "ctr": 0.4468, "ctr_source": "tta_mean", "ctr_single_pass": 0.4186, "ctar": 0.205,
             "uncertainty": { "n_passes": 8, "ctr_sd": 0.0372, "low_reliability": true, "...": "..." },
             "flags": ["Low reliability, re-scan recommended: CTR varies across 8 augmented passes (SD 0.037 > 0.027)."],
             "reference_range": "Diameter ratio: no gestational-age-matched reference applied ... Area ratio: ASE 2023 ... normal < 0.34 ...", "...": "..." },
  "head": null }
```

(The reference CTR of this image is 0.418: the single pass is close, and the TTA spread flags it, which is the
documented weakness of the CTR SD; see the model card.) HC18 `544_HC.png` is routed to `head` (HC 170.95 mm,
centile 41.8); the FETAL_PLANES_DB femur image above is `rejected` ("Looks like fetal femur (100%) ... please
re-acquire").

### POST /api/v1/heart/predict

`multipart/form-data`: `file`, `uncertainty` (default `true`). Assumes a four-chamber view (no routing).
Response: `heart_detected`, `thorax_detected`, `ctr` (primary: TTA mean when uncertainty ran, because it had the
lower validation MAE; otherwise the single pass), `ctr_single_pass`, `ctr_source`, `ctar`, `ctr_definition`,
`reference_range` (diameter ratio information only; area ratio vs ASE 2023, normal < 0.34; CHD detection Phase-2), `cardiac_ellipse` / `thorax_ellipse` (px),
`heart_inside_thorax`, `mean_confidence`, `flags`, `uncertainty` (8 passes: `ctr_mean`, `ctr_sd`, `ctr_passes`,
`disagreement_fraction`, `low_reliability`, `reasons`, validation `thresholds`), `uncertainty_png_base64`,
`overlay_png_base64` (heart red, thorax green, fitted ellipses), `inference_ms`, `model_version`, `disclaimer`.
CTR needs no pixel spacing. If the heart or thorax is not found, `ctr` is `null` and a flag says why (never a
made-up value). 503 without the heart checkpoint.

### GET /api/v1/model-info

Returns `name`, `architecture`, `input_size`, `device`, `checkpoint_epoch`, `validation_dice`,
`test_metrics` (contents of `outputs/test_metrics.json`), `training_data`, `intended_use`, `disclaimer`, and
`plane_classifier` (architecture, epoch, temperatures, `tt_threshold`, threshold rule and official-test metrics
from `outputs/plane_metrics.json`; `null` if the plane model is not loaded), and `uncertainty` (TTA passes,
validation thresholds, held-out test evaluation; `null` without `outputs/uncertainty_calibration.json`), and
`ctg_classifier` (XGBoost details, held-out test metrics and the test macro-F1 of all three compared models),
`heart_model` (architecture, channels, FOCUS test metrics, CTR definition, reference note, TTA thresholds) and
`routing` (contents of `outputs/routing_calibration.json`).
503 if the model is not loaded.

### POST /api/v1/predict

`multipart/form-data`:

| Field | Type | Required | Rules |
|---|---|---|---|
| `file` | file | yes | PNG or JPEG, ≤ 10 MB, each side ≥ 64 px, ≤ 20 MP |
| `pixel_size_mm` | number | no | 0 < value ≤ 1.0 (mm per pixel). Without it, HC and area in mm are `null` |
| `gestational_age_weeks` | number | no | 14 ≤ value ≤ 40, exact weeks (22+3 → 22.43). With HC available, adds a `growth` block |
| `override_plane_check` | boolean | no | Default `false`. If the plane check warns, measure anyway (the warning is kept) |
| `uncertainty` | boolean | no | Default `true`: run 8 test-time-augmented passes for HC ± SD, the uncertainty map and the low-reliability flag. `false` = faster single pass |

**Order of operations:** validate → decode → **plane check** → U-Net → ellipse → HC → centile → **TTA uncertainty**. If
`plane_check.status` is `"warn"` and `override_plane_check` is not set, the response has
`measurement_withheld: true` and `head_circumference_mm`, `head_area_mm2`, the ellipse sizes in mm and `growth`
are `null`; the mask and overlay are still returned so the user can see the image.

Example:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@data/raw/HC18/training_set/006_HC.png;type=image/png" \
  -F "pixel_size_mm=0.0656056482541" \
  -F "override_plane_check=true"
```

Response (200; base64 strings shortened). This is a real response for a held-out test image whose
reference HC is 67.84 mm, sent with `-F override_plane_check=true`. This early-gestation image (HC18 has many)
is **not** accepted by the plane gate (see `MODEL_CARD.md`, "HC18 acceptance"); without the override the same
request returns `measurement_withheld: true` and `head_circumference_mm: null`:

```json
{
  "image_width": 800, "image_height": 540, "pixel_size_mm": 0.0656056482541,
  "plane_check": { "status": "warn", "plane": "Fetal brain", "plane_confidence": 0.7539,
                   "brain_subplane": "Trans-cerebellum", "brain_subplane_confidence": 0.8283,
                   "tt_probability": 0.007, "threshold": 0.1379, "overridden": true,
                   "message": "This looks like a trans-cerebellum brain plane, not trans-thalamic. HC is defined on the trans-thalamic plane; please re-acquire. Measured anyway because override_plane_check was set.",
                   "plane_probabilities": { "...": 0 }, "subplane_probabilities": { "...": 0 },
                   "model_version": "planes-effnetb0-epoch16" },
  "measurement_withheld": false,
  "head_detected": true,
  "head_circumference_mm": 67.34,
  "head_area_mm2": 358.9, "head_area_px": 83387,
  "ellipse": { "center_x_px": 433.73, "center_y_px": 240.49, "semi_major_px": 175.92,
               "semi_minor_px": 150.3, "angle_deg": 71.12, "semi_major_mm": 11.54, "semi_minor_mm": 9.86 },
  "quality": { "mean_confidence": 0.9791, "uncertain_fraction": 0.0307, "mask_area_fraction": 0.193,
               "touches_border": false, "ellipse_fit_ratio": 1.004, "flags": [] },
  "mask_png_base64": "iVBORw0KGgo...", "overlay_png_base64": "iVBORw0KGgo...",
  "inference_ms": 169.2, "model_version": "hc18-unet-epoch50",
  "disclaimer": "Academic research prototype, not a medical device. ..."
}
```

* `plane_check`: `status` is `pass` (calibrated P(trans-thalamic) = P(brain) × P(TT | brain) ≥ `threshold`),
  `warn`, or `unavailable` (no plane model). `message` is plain language; `overridden` is true when the
  measurement was forced. Threshold and calibration come from the validation set (`MODEL_CARD.md`).
* `uncertainty` (unless `uncertainty=false`): test-time augmentation, 8 passes (flip, zoom 0.9/1.1,
  gamma 0.8/1.25 and combinations), each undone before combining. `head_circumference_mm` stays the single-pass
  value (it had the lower validation MAE); show it as HC ± `hc_sd_mm`. `low_reliability` is true when
  `hc_cv_percent` or `disagreement_fraction` exceeds its validation-chosen threshold, and then the first
  `quality.flags` entry is "Low reliability, re-scan recommended: …". When the measurement is withheld by the
  plane gate, the TTA HC values are withheld too. Real example, held-out test image `794_HC.png`
  (reference HC 308.5 mm; `head_circumference_mm` 301.39):

  ```json
  "uncertainty": { "n_passes": 8, "hc_mean_mm": 295.34, "hc_sd_mm": 14.17, "hc_cv_percent": 4.796,
    "hc_passes_mm": [301.39, 301.58, 306.46, 270.16, 295.92, 304.34, 306.58, 276.27],
    "disagreement_fraction": 0.3177, "low_reliability": true,
    "reasons": ["HC varies across 8 augmented passes (CV 4.80 % > 1.05 %).",
                "Augmented passes disagree on 31.8% of the head region (> 10.0%)."],
    "thresholds": { "hc_cv_percent": 1.0547, "disagreement_fraction": 0.0999 }, "tta_ms": 276.9 }
  ```
* `uncertainty_png_base64`: per-pixel SD of the 8 probability maps as a heat-map overlay (PNG).
* `inference_ms` covers the plane check, segmentation and (if on) TTA.
* `mask_png_base64`: binary mask (0/255) at the original resolution.
* `overlay_png_base64`: image with the mask (green) and fitted ellipse (yellow).
* `growth` (only with `gestational_age_weeks` and a measured HC): the HC compared with the INTERGROWTH-21st
  fetal standard (Papageorghiou et al., *Lancet* 2014;384:869-79), for example for `544_HC.png` with an
  example GA of 20.0 weeks:
  `{"gestational_age_weeks": 20.0, "z_score": -0.21, "centile": 41.8, "median_mm": 172.5, "p3_mm": 158.5,
  "p97_mm": 186.5, "within_p3_p97": true, "reference": "INTERGROWTH-21st fetal growth standard (...)"}`.
  A comparison with a population standard, not a diagnosis.
* `quality.flags`: plain-language warnings (low confidence, uncertain boundary, head touching the
  border, non-elliptical shape, no pixel spacing). These are heuristics, not calibrated uncertainty
  (see `docs/MODEL_CARD.md`).

### POST /api/v1/plane-check

`multipart/form-data` with `file` only (same rules and errors as `/predict`). Returns the `plane_check` block.
Real response for a FETAL_PLANES_DB test femur image (`Patient00647_Plane5_1_of_1.png`):

```json
{ "status": "warn", "plane": "Fetal femur", "plane_confidence": 0.9986,
  "brain_subplane": null, "brain_subplane_confidence": null, "tt_probability": 0.0, "threshold": 0.1379,
  "plane_probabilities": { "Fetal brain": 0.0003, "Fetal abdomen": 0.0, "Fetal femur": 0.9986,
                           "Fetal thorax": 0.0001, "Maternal cervix": 0.0001, "Other": 0.0009 },
  "subplane_probabilities": { "...": 0 }, "overridden": false,
  "message": "This looks like a fetal femur image (100%), not a fetal brain. HC is defined on the trans-thalamic plane; please re-acquire.",
  "model_version": "planes-effnetb0-epoch16" }
```

Latency (one 800 × 540 image): plane check 31 ms on CPU / 61 ms on the RTX 4050. Full `/predict` round trip
(curl to `127.0.0.1`): Docker CPU backend 0.22–0.24 s with `uncertainty=false`, 0.99–1.06 s with TTA; laptop GPU
server 0.40–0.44 s and 1.21–1.28 s (`docs/evidence/docker_tta_latency.txt`).

### POST /api/v1/ctg/predict

JSON body with exactly the 21 SisPorto features (UCI order; AC, FM, UC, DL, DS, DP are **events per second**).
Every field is required, numeric and range-checked (e.g. `LB` 50–240 bpm, rates 0–1 /s, `ASTV`/`ALTV` 0–100 %,
`Tendency` −1…1; full list in `ml/ctg.py`). Missing, extra, non-numeric, NaN or out-of-range fields → **422**.
503 if the CTG model is not loaded. Real response for held-out test record `CTG1955` (expert label
Pathological; top factors shortened to 2 of 5):

```bash
curl -X POST http://localhost:8000/api/v1/ctg/predict -H "Content-Type: application/json" -d '{"LB": 133, "AC": 0,
  "FM": 0, "UC": 0.010089686, "DL": 0.002242152, "DS": 0, "DP": 0.002242152, "ASTV": 60, "MSTV": 3, "ALTV": 0,
  "MLTV": 0, "Width": 105, "Min": 60, "Max": 165, "Nmax": 5, "Nzeros": 0, "Mode": 125, "Mean": 97, "Median": 105,
  "Variance": 80, "Tendency": 0}'
```

```json
{ "predicted_class": "Pathological",
  "probabilities": { "Normal": 0.0001, "Suspect": 0.0, "Pathological": 0.9999 },
  "top_factors": [
    { "feature": "Median", "description": "FHR histogram median", "unit": "bpm", "value": 105.0, "shap": 1.8512, "direction": "towards" },
    { "feature": "Mean", "description": "FHR histogram mean", "unit": "bpm", "value": 97.0, "shap": 1.5547, "direction": "towards" } ],
  "model_version": "ctg-xgboost-it359",
  "note": "The CTG model (UCI Cardiotocography) and the ultrasound models (HC18, FETAL_PLANES_DB) were trained on different patients.",
  "disclaimer": "Academic research prototype, not a medical device. ..." }
```

`shap` is the contribution (log-odds) toward the predicted class. About 30 ms per record on the Docker CPU backend.

### GET /api/v1/ctg/examples

`[{"record": "CTG0908", "label": "Normal", "split": "test", "features": {...}}, ...]`: two correctly classified
records per class from the held-out test split.

### POST /api/v1/health-summary (Fetal health summary, heart first)

`/api/v1/screening/summary` is the former name and an alias (same request and response). JSON body, every field
optional (take the values from `/analyze`, `/heart/predict`, `/predict` and `/ctg/predict`):

* routing and heart: `analysis_type` (`heart`/`head`/`rejected`), `heart_detected`, `ctr` (0–2), `ctr_sd` (0–1),
  `ctar`, `heart_low_reliability`;
* head: `plane_status` (`pass`/`warn`/`unavailable`), `plane_overridden`, `measurement_withheld`, `hc_mm`,
  `hc_z_score`, `hc_centile`, `low_reliability`;
* CTG: `ctg_class`, `ctg_probability`.

Unknown fields or invalid values → 422. Without `analysis_type` but with `plane_status`, the image is treated as
a head image (older clients keep working). Response: `title` ("Fetal health summary"), `level`, `drivers` (most
severe first, heart first within a level, each with its `section`), `unremarkable`, `not_assessed`,
`informational` (the CTR, never classified), `sections` (Heart → Growth → Image quality, each with findings,
informational and not-assessed items), `rules` (R1–R9), `rules_version`, `caveats`, `disclaimer`. Real response
(trimmed) for the FOCUS test image 050 result plus a suspect CTG:

```bash
curl -X POST http://localhost:8000/api/v1/health-summary -H "Content-Type: application/json" \
  -d '{"analysis_type": "heart", "heart_detected": true, "ctr": 0.4468, "ctr_sd": 0.0372, "ctar": 0.205,
       "heart_low_reliability": true, "ctg_class": "Suspect", "ctg_probability": 0.9986}'
```

```json
{ "title": "Fetal health summary", "level": "Review recommended",
  "drivers": [
    { "input": "Fetal heart rate (CTG)", "finding": "Suspect (p = 1.00)", "level": "Review recommended", "rule": "R2", "section": "Heart" },
    { "input": "Heart measurement reliability", "finding": "CTR varies across augmented passes; re-scan", "level": "Review recommended", "rule": "R5", "section": "Heart" } ],
  "unremarkable": [ { "input": "Ultrasound view", "finding": "Heart (thorax / four-chamber) view recognised", "level": "Routine", "rule": "R9", "section": "Image quality" } ],
  "not_assessed": ["HC centile (needs a head image with HC in mm and gestational age)"],
  "informational": ["Cardiothoracic diameter ratio 0.447 ± 0.037: no gestational-age-matched reference applied, so not classified"],
  "sections": [ { "name": "Heart", "findings": ["..."], "informational": ["..."], "not_assessed": [] },
                { "name": "Growth", "findings": [], "informational": [], "not_assessed": ["HC centile (...)"] },
                { "name": "Image quality", "findings": ["..."], "informational": [], "not_assessed": [] } ],
  "rules_version": "fetal-health-rules-2", "rules": ["R1 Heart: CTG fetal heart-rate class Pathological -> Urgent review ...", "..."],
  "caveats": ["The heart (FOCUS), head (HC18, FETAL_PLANES_DB) and CTG (UCI Cardiotocography) models were trained on different patients; ...", "..."] }
```

## Pregnancy tool (Brief 4, M6c)

Rules: `ml/alerts.py` (A1-A10, ADR-0012). Storage: SQLite (`CARMENTAAI_DATABASE_URL`, default `data/carmentaai.db`,
gitignored), created at startup. Demo data: `python -m backend.app.db.seed` (four fictional pregnancies built from
public-dataset results, each marked `is_demo` with a note). **Do not enter real patient data.**

### Demo login

```http
POST /api/v1/auth/demo-login
{"role": "doctor"}                       # or {"role": "parent", "patient_id": 2}
-> {"token": "eyJ...", "token_type": "bearer", "role": "doctor", "patient_id": null, "expires_at": 1796...}
```

Send `Authorization: Bearer <token>`. The token is base64url claims + HMAC-SHA256 (`CARMENTAAI_DEMO_TOKEN_SECRET`),
valid `CARMENTAAI_DEMO_TOKEN_HOURS` (12). No passwords and no accounts: anyone can choose either role. It only
selects the view; a parent token opens only its own patient's parent view (403 otherwise). Real identity and SMS /
e-mail notifications are Phase-2; alerts are in-app only.

### Patients and visits

* `POST /patients` `{"display_name": "...", "lmp": "2026-04-01"}` or with `"edd"`; EDD = LMP + 280 days; both may be
  given if they agree within a day. 422 for neither, disagreeing dates or a future LMP.
* `GET /patients`: each with `ga_label_today` ("35+6"; `null` beyond 45 weeks), visit count, `open_alerts`,
  `highest_open_level`. Order: highest open level (Urgent > Review > Re-scan > none), then number of open alerts,
  then name.
* `POST /patients/{id}/visits` `{"visit_date": "2026-12-08", "note": "..."}` (date defaults to today): GA in days from
  the LMP; 422 before the LMP, beyond 45 weeks or in the future. Each visit lists `results` (heart first) and
  `not_done` (never assumed normal).

### Uploads (one result per module per visit; a new upload replaces the old one)

Every upload returns `{"result": {...}, "evaluation": {"level", "alerts", "not_assessed"}, "disclaimer"}` and
re-evaluates the alerts of that visit and of the latest visit:

* a newly firing alert is stored **open**; a stored one keeps its status (a doctor's acknowledge or resolve is never
  undone) and gets the new reason;
* an open / acknowledged alert of that visit that no longer fires (the result was replaced) is **resolved**
  automatically. Alerts of other visits are not touched.

| Endpoint | Input (multipart unless noted) | Stored | Needs a model? |
|---|---|---|---|
| `/ctg` | `file`: CSV with `fhr` (bpm), optional `uc` and `time_s`; or headerless `fhr` / `time_s,fhr`. `fs_hz` if there is no time column (default 4 Hz). ≥ 10 min (FIGO baseline windows) | `figo_category`, `fhr_baseline_bpm`, `signal_loss_pct`; payload: reasons, not assessed, baseline per minute, counts | no (rules) |
| `/heartbeat` | `kind=abdominal_ecg`: CSV, one column per channel (a `time`/`time_s` column is dropped), `fs_hz` required. `kind=pcg`: WAV (first channel, down-sampled to ~2 kHz as in the validation). ≥ 10 s | `fhr_bpm` (median of 10-s windows), `fhr_coverage`; payload: every window | no (signal processing) |
| `/ultrasound` | as `/analyze` (`analysis`, `pixel_size_mm`, `uncertainty`); GA comes from the visit (head centile, 14-40 weeks) | heart: `ctr`, `ctar`, `low_reliability`; head: `hc_mm`, `hc_z`, `hc_centile`, `plane_ok` (`null` when the plane check is unavailable), `low_reliability`. Images are not stored | heart / head U-Net: 503 if missing. Not recognised → 422, nothing stored |
| `/maternal` | JSON `{"Age", "SystolicBP", "DiastolicBP", "BS" (mmol/L), "BodyTemp" (°F), "HeartRate"}`; plausibility limits, diastolic < systolic | `maternal_risk`, `maternal_p_high`; payload: probabilities, top 3 factors (TreeSHAP from XGBoost), `outside_training_range` | M4: 503 if missing |

Example (real public data, 8 Dec 2026): CTU-UHB record 1007 (whole trace, with UC) → pathological, baseline 140 bpm,
Urgent A1; Matonia B1_Pregnancy_05 abdominal ECG (4 channels, 500 Hz) → 138.6 bpm, coverage 100 %; SUFHSDB `f1.wav`
→ 151.0 bpm, coverage 67 %; FOCUS test image 001 (auto) → heart, CTR 0.458, area ratio 0.256.

### Timeline

`GET /patients/{id}/timeline` → `series`, heart first, each with `label`, `unit`, `reference`, `band` and `points`
(`visit_date`, `ga_days`, `ga_weeks`, `value`, `module`, `flagged`):

| `key` | Band | Reference |
|---|---|---|
| `fhr` | 110-160 bpm | FIGO 2015 4.1.1 (CTG baseline; a recording median is a short-recording estimate) |
| `ctar` | < 0.34 | ASE 2023 Table 3 |
| `ctr` | none | information only |
| `hc_centile` | 3rd-97th | INTERGROWTH-21st (Papageorghiou et al. 2014) |
| `maternal_p_high` | none (`flagged` = predicted high risk) | M4, context only |

Measurements the alert rules treat as re-scans (recording coverage < 50 %, TTA low reliability, plane not confirmed)
are left out of the series.

### Alerts

`GET /alerts?status=active` (default: open + acknowledged), sorted by level, then heart-first module order, then rule.
`POST /alerts/{id}/acknowledge` (open → acknowledged; again = no change) and `/resolve` (→ resolved). 409 when the
alert is already resolved, 404 when it does not exist.

### Parent view

`GET /patients/{id}/parent` (the parent's own token, or a doctor previewing): name, GA today, EDD, trimester, the
visits with the checks done ("heart scan", "heartbeat recording", ...), and `messages`: the parent texts of the active
alerts, most urgent first. No numbers, findings or diagnoses (tested against a list of banned words).

## Errors

All errors share one format:

```json
{ "error": { "code": "file_too_large", "message": "File exceeds the 10 MB limit" } }
```

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_image` | Empty, truncated or corrupted file (`PIL.Image.verify`), undecodable, smaller than 64 px, larger than 20 MP |
| 413 | `file_too_large` | Upload larger than `CARMENTAAI_MAX_UPLOAD_MB` (default 10). Read in 1 MB chunks and rejected as soon as the limit is passed |
| 415 | `unsupported_media_type` | Declared type is not `image/png` / `image/jpeg`, or the decoded format is not PNG/JPEG (e.g. a GIF renamed `.png`) |
| 422 | `validation_error` | Missing `file`, `pixel_size_mm` not a number in (0, 1], `gestational_age_weeks` not in [14, 40], or `override_plane_check` / `uncertainty` not a boolean. `details` lists the field and reason |
| 400 | `invalid_recording` | Pregnancy uploads: empty / non-numeric / malformed CSV or WAV, missing or out-of-range sample rate, CTG shorter than 10 min, recording shorter than one 10-s window |
| 401 | `not_authenticated` | Pregnancy endpoints: no, malformed, wrongly signed or expired demo token |
| 403 | `forbidden` | Parent token on a doctor endpoint, or on another patient's parent view |
| 404 | `not_found` | Unknown patient, visit or alert |
| 409 | `conflict` | Acknowledge / resolve an alert that is already resolved |
| 422 | `unprocessable` | Pregnancy: dates refused (see above); ultrasound not recognised as heart or head (nothing stored) |
| 503 | `model_not_loaded` | Checkpoint missing or failed to load at startup (`/ctg/predict`: CTG model missing; `/visits/{id}/maternal`: M4 missing; `/visits/{id}/ultrasound`: heart or head U-Net missing) |

## Configuration

Environment variables (or `.env`, see `.env.example`):

| Variable | Default |
|---|---|
| `CARMENTAAI_CHECKPOINT_PATH` | `outputs/hc18_unet_best.pth` |
| `CARMENTAAI_PLANE_CHECKPOINT_PATH` | `outputs/plane_classifier_best.pth` (optional; gate `unavailable` without it) |
| `CARMENTAAI_CTG_MODEL_PATH` | `outputs/ctg_xgb.json` (committed; CTG endpoints return 503 without it) |
| `CARMENTAAI_HEART_CHECKPOINT_PATH` | `outputs/heart_unet_best.pth` (heart endpoints return 503 without it) |
| `CARMENTAAI_MATERNAL_MODEL_PATH` | `outputs/maternal_xgb.json` (committed, with `maternal_model.json`; 503 without it) |
| `CARMENTAAI_DATABASE_URL` | `sqlite:///<repo>/data/carmentaai.db` (gitignored) |
| `CARMENTAAI_DEMO_TOKEN_SECRET` | a fixed demo value; set your own (the demo login is not real authentication) |
| `CARMENTAAI_DEMO_TOKEN_HOURS` | `12` |
| `CARMENTAAI_MAX_RECORDING_MB` | `50` (CTG / heartbeat uploads) |
| `CARMENTAAI_DEVICE` | automatic (`cuda` if available) |
| `CARMENTAAI_MAX_UPLOAD_MB` | `10` |
| `CARMENTAAI_CORS_ORIGINS` | `["http://localhost:3000","http://127.0.0.1:3000"]` |
| `CARMENTAAI_LOG_LEVEL` | `INFO` |

Logs are JSON lines (one per request with `request_id`, method, path, status, ms; one per prediction).
Clients may send `X-Request-ID`; it is echoed in the response.
