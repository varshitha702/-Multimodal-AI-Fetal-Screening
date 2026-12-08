# Model cards: FHR analysis (FIGO 2015), acidaemia (cut), FHR from a recording, maternal risk, fetal heart (CTR), HC18 U-Net, standard-plane gate, TTA uncertainty and CTG

# Model card: fetal heart rate analysis from a raw CTG trace (FIGO 2015; Brief 4, M1a)

Owner: Nachiketha K G. Code: `ml/fhr.py`, `ml/figo.py`, `ml/ctu_features.py`. Decision record: ADR-0013.
**Academic research prototype, not a medical device.** Not a FIGO-certified or clinically validated CTG analyser.

## What it does

Input: a raw FHR trace (bpm, CTU-UHB at 4 Hz; WFDB or CSV) and, optionally, the uterine activity (UC) channel.
Output: % signal loss / artefact / usable signal, the FIGO baseline (per minute, from 10-min windows),
variability (1-min bandwidth), accelerations, decelerations (variable-type, late-type, prolonged), contractions,
the FIGO 2015 category (normal / suspicious / pathological, Table 1) with **every** abnormal finding as a reason,
and a list of what was **not assessed**. It is rule-based (no training).

## Thresholds (all from FIGO 2015, Ayres-de-Campos et al., Int J Gynaecol Obstet 131:13-24)

Quoted with section and page in `ml/figo.py`, pinned by test A28 and exercised on synthetic traces in A14-A30:
baseline 110-160 bpm; tachy-/bradycardia > 160 / < 110 bpm for > 10 min; < 100 bpm pathological; variability
5-25 bpm, reduced < 5 bpm > 50 min (or > 3 min in a deceleration), increased > 25 bpm > 30 min; acceleration
> 15 bpm, > 15 s, < 10 min, onset to peak < 30 s (10 bpm / 10 s before 32 weeks); deceleration > 15 bpm > 15 s,
gradual > 30 s, prolonged > 3 min, pathological > 5 min; contractions 45-120 s; repetitive > 50 % of contractions;
repetitive late / prolonged during 30 min (20 with reduced variability). Engineering parameters (artefact limits,
smoothing, contraction peak detection) are listed in ADR-0013 and are **not** clinical thresholds.

## Results on CTU-UHB (`python -m ml.ctu_features`, `outputs/ctu_features_summary.json`)

First stage of labour (samples before `Pos. II.st.`), 506 records, median length 60 min:

| Quantity | Median (IQR) or count |
|---|---|
| Signal loss | 13.4 % (4.5-23.3) |
| Usable signal after artefact handling | 89.0 % (78.9-97.1) |
| Baseline | 138.9 bpm (131.2-148.0) |
| Variability (bandwidth) | 19.5 bpm (15.8-24.1) |
| Accelerations / decelerations per record | 4 (1-6) / 12 (7-17) |
| Contractions per 10 min | 2.0 (1.3-2.5) |
| FIGO category | normal 151, suspicious 204, pathological 143, not assessable 8 |
| pH ≤ 7.05 within category | normal 5/151 (3.3 %), suspicious 14/204 (6.9 %), pathological 11/143 (7.7 %), n.a. 1/8 |

Whole recordings (552, including the second stage): normal 111, suspicious 221, pathological 205, not
assessable 15. For comparison, the clinician classification of the 552 recordings reported in Chudáček 2014
(Table 1, from Chudáček 2011) is normal 139 / suspicious 306 / pathological 107; that was the only reference used
when the engineering parameters were set (pH was not looked at; ADR-0013).

## Validation and its limits

* **Validated on synthetic traces with known answers** (tests A01-A30: baseline, each threshold on both sides,
  event shapes, merged events, contractions, Table-1 rules, missing data).
* **Not validated against clinicians:** CTU-UHB v1.0.0 has no expert FIGO annotations. The category split above
  is a plausibility check only.
* The acidaemia rate rises only weakly from normal to pathological (3.3 % → 7.7 %), in line with the known low
  specificity of intrapartum CTG; the outcome model (M1b) is evaluated separately.
* Intrapartum only: FIGO 2015 is a labour guideline and CTU-UHB is labour data at 37-43 weeks.
* Not assessed: sinusoidal pattern; early decelerations (gradual early decelerations are labelled late-type, which
  can over-call); repetitiveness without a usable UC signal (category then "not assessable" if decelerations exist).
* Contraction detection from a tocodynamometer is approximate and undercounts on noisy UC (median 2.0 / 10 min).
* Variability is the 1-min bandwidth of the 4 Hz signal; residual noise makes it higher than a visual reading
  (median 19.5 bpm), so reduced variability may be under-called.


# Model card: neonatal acidaemia from CTG features (Brief 4, M1b) - **cut from the product**

Code: `ml/acidaemia.py`, `ml/train_acidaemia.py`, `ml/acidaemia_confound.py`. Tests B01-B11.
**Verdict: does not work as a fetal-heart model. Not exposed in the API or website.** Kept as a documented
negative result (evaluation code, split and outputs stay in the repository so the numbers can be reproduced).

## Set-up

* Outcome: umbilical artery **pH ≤ 7.05** (Chudáček et al., BMC Pregnancy Childbirth 14:16, 2014: "pH ≤7.05 [16]
  is used as a threshold by most studies"). CTU-UHB: 44 of 552 (8.0 %).
* Inputs: the 16 M1a features of the first stage of labour (`ml/acidaemia.py` `FEATURE_NAMES`: event rates per hour,
  baseline, variability, longest abnormal episodes, contractions / 10 min, % signal loss, FIGO category). The 46
  recordings without a second-stage marker (42 caesareans) enter as the whole recording.
* Split (`data/splits/ctu_split.csv`): one recording per delivery, so record-level = patient-level. Stratified test
  hold-out of 138 (11 acidaemic); 414 for training (33 acidaemic).
* Selection on training only: logistic regression (C grid) and XGBoost (8 configurations), repeated stratified
  5-fold CV × 10, best mean CV AUC. Threshold (Youden J) and logistic recalibration from out-of-fold predictions.
  The test set was predicted once (`python -m ml.train_acidaemia`, rerun 8 Dec 2026 with identical metrics).

## Held-out test results (n = 138, 11 acidaemic; `outputs/ctu_metrics.json`)

| Model | Test AUC (95 % bootstrap CI) | Train CV AUC (mean ± SD) |
|---|---|---|
| XGBoost (chosen: depth 3, 100 trees, min_child_weight 5) | 0.73 (0.57-0.89) | 0.729 ± 0.102 |
| Logistic regression (C = 0.01) | 0.70 (0.51-0.88) | 0.725 ± 0.103 |
| FIGO category alone (normal / suspicious / pathological) | 0.65 (0.55-0.75) | 0.553 (train, no fitting) |
| Chance | 0.50 | |

At the OOF threshold (0.101): sensitivity 6/11 = 55 % (Wilson 95 % CI 28-79 %), specificity 88/127 = 69 %
(61-77 %), PPV 13 %, NPV 95 %. Brier 0.065, ECE 0.048 (5 equal-count bins). ROC: `docs/paper_figures/ctu_roc.png`.

## Why it is cut: the signal is recording quality and delivery mode, not the fetal heart

The largest input in both models is **% signal loss** (largest standardised logistic coefficient, +0.38; largest
mean |SHAP|, 0.76). `python -m ml.acidaemia_confound` (`outputs/ctu_confound.json`, **training records and CV only,
test set not used**) shows why:

| Training records | n | Acidaemic | Median signal loss |
|---|---|---|---|
| With a second stage (stage-1 segment used) | 383 | 25 (6.5 %) | 13.0 % |
| No second-stage marker (whole record, mostly caesarean) | 31 | 8 (26 %) | 33.5 % |

The caesarean traces end with the decision and transfer to theatre (signal loss), and those babies are more often
acidaemic. Delivery mode is not known while the CTG is being monitored, so this is leakage, not physiology.

| CV AUC (mean ± SD, 10 × 5-fold) | Logistic regression | XGBoost |
|---|---|---|
| All 414, all features | 0.725 ± 0.103 | 0.729 ± 0.102 |
| All 414, without signal loss | 0.638 ± 0.110 | 0.592 ± 0.126 |
| 383 with a second stage, all features | 0.648 ± 0.122 | 0.701 ± 0.129 |
| **383 with a second stage, without signal loss (FHR features only)** | **0.523 ± 0.122** | **0.482 ± 0.102** |

Signal loss alone: AUC 0.70 (all training) and 0.66 (with a second stage); FIGO category alone 0.55 / 0.57. With
the leakage removed, the FHR features are at chance. Even signal loss within the first stage is a property of the
recording (maternal movement, probe position), not of the fetus, and would not transfer to another hospital or
device. A score built on it would be misleading in a monitoring app, so it is not shown.

## Published context (checked against the primary text, 8 Dec 2026)

* Mendis et al., Bioengineering 10(9):1007, 2023 (doi:10.3390/bioengineering10091007), review: "the current best
  performance achieved on the complete CTU-UHB dataset with pH threshold < 7.05 is 33–65% TPR" at 5-20 % FPR;
  clinical practice "about 31–48% at a 16–21% false positive rate"; Petrozziello et al. AUC 0.82 on all of CTU-UHB.
* Ekengård et al., Eur J Obstet Gynecol Reprod Biol X 9:100120, 2020 (doi:10.1016/j.eurox.2020.100120), 295
  neonates with pH < 7.05 vs 591 with pH ≥ 7.15, second stage: "The classification pathological using FIGO-15 had a
  sensitivity of 50 % and specificity of 88 %".
* Varisco et al., Bioengineering 13(2):146, 2026 (doi:10.3390/bioengineering13020146), quoting the review by
  Francis et al.: of 36 studies, 22 used CTU-UHB and "only 4 performed a validation of the prediction results using
  an external dataset".

Our sensitivity 55 % at 31 % FPR sits inside the published clinical range, but the confound check shows that this
number does not come from the FHR. Published CTU-UHB pipelines that include caesarean or end-of-recording segments
may carry the same leakage; we did not check them.

## What this means for CarmentaAI

* The intrapartum FHR output is the **FIGO 2015 analysis (M1a)**: a cited, explainable, rule-based reading of the
  trace. It does not claim to predict acidaemia (pH ≤ 7.05 in 3.3 % of normal vs 7.7 % of pathological stage-1
  traces).
* Signal loss is shown to the user as a trace-quality warning (M1a already reports it), never as a risk score.
* For the paper this is a useful negative result: on CTU-UHB, a naive pipeline reaches a respectable-looking
  AUC 0.73 that comes from delivery mode and signal quality.


# Model card: fetal heart rate from a recording (Brief 4, M2)

Owner: Yashwanth Gowda M N. Code: `ml/heartbeat.py`, `ml/evaluate_heartbeat.py`. Tests M01-M10.
**Academic research prototype, not a medical device.**

| Input | Label | Why |
|---|---|---|
| Abdominal ECG (4 leads) | **validated on public held-out recordings (research)** | 17 held-out records with expert-verified fetal R peaks |
| Heart sounds (stethoscope PCG) | **experimental** | reference is a 10-s CTG average with assumed alignment; estimates in fewer than half of the windows |

## Method (signal processing, no training)

One FHR value per 10-s window, from the autocorrelation of an envelope: the shortest lag in the 80-220 bpm band
whose peak is within 90 % of the highest (the fundamental), with the peak height as quality; windows with quality
< 0.4 get no estimate. Abdominal ECG: 5-45 Hz band-pass, maternal R peaks found on the combined leads, a running
median maternal beat (20 beats, -0.25 to +0.45 s) subtracted around each, 10-40 Hz fetal-QRS band envelope, best
lead per window. PCG: 80-400 Hz band-pass envelope. All parameters are engineering choices made on the development
records only (`HeartbeatConfig`), not clinical thresholds.

## Data and design

* Development (parameters chosen here only): the five adfecgdb records (= Matonia B2 01, 02, 07, 10, 11) and the
  odd-numbered SUFHSDB subjects (54 records).
* Held-out: Matonia B2 labour 03, 04, 05, 06, 08, 09, 12 (direct scalp-ECG R peaks); Matonia B1 pregnancy 01-10,
  32-42 weeks (beats flagged as expert verified only; weaker reference, DATASET Part 11); even-numbered SUFHSDB
  subjects (50 records).
* Reference per window: 60 / mean RR of the reference beats in the window (needs ≥ 80 % of the window covered and
  every interval within 50-240 bpm); SUFHSDB: the spreadsheet's 10-s CTG average.

## Results (`python -m ml.evaluate_heartbeat`, `outputs/heartbeat_metrics.json`)

| Set | Records | Windows with reference | Coverage | MAE (bpm) | Within ± 5 bpm | Bias (95 % limits of agreement) | Record MAE median (max) |
|---|---|---|---|---|---|---|---|
| ECG development | 5 | 147 | 99.3 % | 0.55 | 97.9 % | +0.3 (-2.5 to +3.1) | 0.42 (1.1) |
| **ECG held-out, labour** | 7 | 207 | 92.8 % | **1.18** | **96.9 %** | +0.0 (-14.2 to +14.2) | 0.22 (10.5) |
| **ECG held-out, pregnancy** | 10 | 1,174 | 90.6 % | **2.95** | **94.5 %** | -2.3 (-26.4 to +21.8) | 0.85 (32.5) |
| PCG development | 54 | 337 | 57.3 % | 4.39 | 78.8 % | +0.7 (-19.2 to +20.6) | 3.31 (84.8) |
| **PCG held-out** | 50 | 307 | **46.3 %** | **5.28** | **76.1 %** | +1.4 (-24.3 to +27.1) | 2.86 (52.8) |

MAE and ± 5 bpm are over windows that have an estimate; coverage is the share of referenced windows that get one.
Bland-Altman: `docs/paper_figures/heartbeat_bland_altman.png`. SUFHSDB alignment check (held-out): MAE 5.28 bpm
with the reference as assumed vs 5.91 / 7.04 bpm shifted by -1 / +1 window, which supports windows counted from the
start of the recording.

## Honest history: one bug found after the first held-out run

The first version took the **longest** near-maximal autocorrelation lag, which halves the rate of a regular beat
(a pulse train has equal peaks at 1×, 2×, ... the period). The synthetic test M03 at 165 bpm exposed it (estimate
82.5) after the held-out sets had been run once. The fix (shortest lag) is the textbook choice and was re-checked
on the development records only (no parameter changed). First-run held-out numbers, kept in
`outputs/heartbeat_metrics_v1_before_octave_fix.json`: labour MAE 2.45 bpm / 95.3 % within ± 5; pregnancy 5.85 bpm
/ 91.0 %; PCG 5.30 bpm / 76.8 %. The held-out sets have therefore been seen twice.

## Failure modes and limits

* **Maternal residue:** pregnancy record B1-08 locks onto ~94 bpm (maternal 82 bpm, fetal 146 bpm; record MAE 32.5)
  and labour record B2-03 (FHR ~157) is estimated in only 54 % of windows with MAE 10.5. The quality value does not
  catch these, so a single wrong record can look confident.
* PCG gives an estimate in under half the windows and its reference is a CTG average whose alignment is our reading
  (supported above, not documented); the ECG reference is beat-level.
* 10-s averages only: no beat-to-beat output, so no variability or deceleration analysis from these recordings
  (that remains M1 on a CTG trace).
* Few recordings (17 ECG test records, all from one Polish centre and device; SUFHSDB from one Iranian centre).
  No Doppler audio: no public dataset with a numeric reference was found (DATASET Parts 9 and 11).


# Model card: maternal risk context (UCI Maternal Health Risk; Brief 4, M4)

Owner: Pujari Varshitha. Code: `ml/maternal_model.py` (uses `ml/maternal_risk.py`). Tests K01-K08.
**Context for the baby's risk, not a diagnosis. Academic research prototype, not a medical device.**

## Data and split

UCI 863 (Ahmed & Kashem 2020, CC BY 4.0): 1,014 rows, **only 452 unique**; 35 feature vectors carry two labels
(DATASET Part 10). Split unit = feature vector (all copies and both labels of a vector in one split), 60 / 20 / 20,
stratified by the vector's most severe label, seed 42 (`data/splits/maternal_split.csv`): train 273 / val 90 /
test 89 unique rows (5 conflicting vectors in test, so the test set has unavoidable errors). Labels are the
dataset's; no clinical thresholds are added.

## Model (`python -m ml.maternal_model`, `outputs/maternal_metrics.json`)

Logistic regression (C grid) vs XGBoost (depth 2-4 × 100/300 trees), chosen by validation macro-F1: XGBoost depth
4, 300 trees (validation macro-F1 0.609; best logistic regression 0.473). Temperature
scaling on validation (T = 1.71).

## Held-out test (89 unique rows)

| | Macro-F1 (95 % bootstrap CI) | Accuracy |
|---|---|---|
| **XGBoost, temperature-scaled (chosen)** | **0.65 (0.56-0.75)** | 74 % |
| Logistic regression | 0.49 (0.42-0.55) | 66 % |
| Majority class | 0.22 | |

| Class | Recall (Wilson 95 % CI) | n |
|---|---|---|
| High risk | **21/23 = 91 % (73-98 %)** | 23 |
| Mid risk | 4/21 = 19 % (8-40 %) | 21 |
| Low risk | 41/45 = 91 % (79-96 %) | 45 |

Confusion matrix (rows true low / mid / high, columns predicted): [[41, 4, 0], [13, 4, 4], [2, 0, 21]]. Mid risk is mostly predicted as low risk
(13 of 21): the model separates high from not-high, not the middle class. Calibration (top-label ECE, 10 bins):
0.118 before, 0.080 after temperature scaling.

**Why published numbers are higher:** the same model on a random 80/20 split of all 1,014 rows scores macro-F1
0.83 (accuracy 83 %), but 166 of its 203 test rows have an identical feature vector in training.

## Explanations

SHAP (TreeExplainer) for the high-risk class on the test rows, mean |SHAP|: BS 0.89, BodyTemp 0.63, SystolicBP 0.56, Age 0.50, HeartRate 0.31, DiastolicBP 0.21.
Figure `docs/paper_figures/maternal_shap.png`. `top_factors()` gives the three features that pushed a prediction
most, e.g. the most high-risk test row (SBP 140, BS 13, age 40): SystolicBP, BS and Age raise the high-risk score.

## Limits

* One source (rural Bangladesh, UCI description), small (452 unique rows), labels of unknown derivation; some
  implausible values (heart rate 7 bpm in 2 rows) kept as published.
* Mid-risk recall 19 %: do not show "mid risk" as reassurance. In the app the output is context beside the
  baby's results, never an alert on its own.
* Not validated on any other population.

# Model card: fetal heart (heart and thorax segmentation, cardiothoracic ratio)

> **Academic research prototype, not a medical device.** Not clinically validated. Must not be used
> for diagnosis, screening decisions or pregnancy care.

## Overview

| | |
|---|---|
| Task | Segment the fetal **heart** and **thorax** on a four-chamber ultrasound view, then measure the cardiothoracic ratio |
| Architecture | Same U-Net as the head model (`ml/model.py`) with **2 output channels**, one sigmoid each (the heart lies inside the thorax); 7,762,498 parameters |
| Input | Grayscale image resized to 384 × 384, intensities / 255 |
| Measurement | Each mask (p ≥ 0.5, largest component) resized to the original image → `cv2.fitEllipse` → **CTR = heart minor axis / thorax minor axis** (cardiothoracic diameter ratio as defined by FOCUS) and **CTAR = ellipse-area ratio**. A ratio needs no pixel spacing. Definitions and sources: `ml/focus.py`, `docs/DATASET.md` Part 4 |
| Reference range | **Not established in this prototype.** No accessible primary source gives a normal range for this exact (ellipse minor-axis) ratio, so the system reports the value and never labels it abnormal |
| Checkpoint | `outputs/heart_unet_best.pth` (epoch 88), not committed; regenerate with `python -m ml.train_heart` |
| Owners | Nachiketha K G (model), Pujari Varshitha (data) |

## Data and training

FOCUS (Zenodo 10.5281/zenodo.14597550, CC BY 4.0), patient-disjoint split from `data/splits/focus_split.csv`:
train 196 / val 50 / test 50 images (the official test set, unchanged). Adam (lr 0.001),
ReduceLROnPlateau, batch 8, AMP on an RTX 4050, BCE + per-channel soft Dice (so the small heart counts as much
as the thorax), augmentation hflip, rotation +-15 deg, scale 0.9-1.1, brightness/contrast, early stopping (patience 25) on mean validation
Dice. 113 epochs, 20.3 min; best validation Dice heart 0.9164, thorax
0.9376 (`outputs/heart_training_summary.json`, curves `outputs/heart_training_curves.png`). Only one
input size (384 px) and one seed were trained.

Measurement-code check: fitting ellipses to the **reference** masks of the 50 test images reproduces the annotated
CTR with a mean absolute error of 0.0013 (max 0.0034), so the errors below come from the segmentation, not the geometry.

## Results on the held-out FOCUS test set (n = 50, `python -m ml.evaluate_heart`)

All metrics at the original image resolution against the FOCUS reference annotations
(`outputs/heart_test_metrics.json`, per image `outputs/heart_test_predictions.csv`).

| Structure | Dice | IoU | Ellipse Dice (toolkit metric) | HD95 (px), mean / median |
|---|---|---|---|---|
| Heart | 0.920 ± 0.031 | 0.853 | 0.921 | 19.5 / 16.2 |
| Thorax | 0.948 ± 0.040 | 0.903 | 0.954 | 40.6 / 23.0 |

| Ratio | MAE (95 % CI) | Bias | Bland–Altman 95 % limits | Pearson r | Relative error |
|---|---|---|---|---|---|
| CTR (diameter) | 0.0378 (0.0259–0.0528) | +0.0274 | -0.082 to +0.137 | 0.536 | 8.9 % |
| CTAR (area) | 0.0249 (0.0169–0.0355) | +0.0103 | -0.071 to +0.092 | 0.543 | 11.0 % |

Reference CTR on the test set: mean 0.434. FOCUS paper metric P_CTR = 1 − |R_true − R_pred| / R_true:
**91.1 %** (91.1 % against the official-toolkit CTR values).
Inference 0.26 s per image on the GPU including file loading.

**Comparison with the published baseline** (FOCUS README / Zhang et al. MICCAI 2025, U-Net, mean ± SD of 10 runs on the
same test set): Dice heart 0.891, thorax 0.940; HD95 heart 25.6 px, thorax 32.7 px; P_CTR 90.2 %. Our single run is
comparable or better on Dice and P_CTR; our thorax HD95 mean is worse because of two failures (median 23.0 px). Their
setup (input size, ellipse-fit details) differs, and one seed is not a 10-run average, so treat this as "on par", not
as a claim of superiority.

Figures: `docs/figures/heart_examples.png` (best / median / worst CTR error), `docs/figures/heart_ctr_agreement.png`
(scatter and Bland–Altman).

**Error analysis.** The largest error, `testing/044` (CTR 0.766 vs 0.461), is a thorax under-segmentation (thorax
Dice 0.707); `testing/010` has a stray thorax boundary (HD95 198 px). Without the two images with thorax Dice ≤ 0.90,
CTR MAE is 0.032 and r = 0.638. The **bias of +0.027** on test is not seen on validation (+0.003), so we do not
correct it; the narrow CTR range in the data (test SD ≈ 0.045) also limits the correlation. For scale: the four FOCUS
images annotated twice differ by 0.002–0.038 in CTR.

## Uncertainty (TTA, same 8 transforms as Feature B; `python -m ml.evaluate_heart_uncertainty`)

Rules fixed before running, as for HC: thresholds = 90th percentile on validation (CTR SD > 0.0268 or
heart disagreement > 0.278); primary CTR = the lower validation MAE of single pass
(0.0328) and TTA mean (0.0323) → **TTA mean**.

| Test (n = 50) | Value |
|---|---|
| CTR MAE single pass / TTA mean | 0.0378 / 0.0347 |
| CTR SD median / P90 / max | 0.0099 / 0.0207 / 0.0602 |
| Spearman ρ, CTR SD vs absolute error | 0.08 (95 % CI -0.24 to 0.38, p = 0.576) |
| Flagged "low reliability" | 7 (14%); MAE flagged 0.0675 vs unflagged 0.0293 |
| Largest 10 % of errors caught | 2/5 (incl. the worst case, `testing/044`) |

Honest reading: the **flag** separates worse measurements (flagged MAE ≈ 2.3× unflagged) and catches the worst
failure, but the **SD value is not a reliable per-image error estimate** (ρ not significantly different from 0 on 50
images). The UI shows CTR ± SD with that caveat.

## Routing: heart / head / re-acquire (`ml/routing.py`, `python -m ml.evaluate_routing`)

The plane classifier decides what the image shows: trans-thalamic head (existing TT gate) → head pipeline; else
P(Fetal thorax) ≥ **0.9236** → heart pipeline; else re-acquire. The heart threshold was chosen on the plane
model's validation split with the TT gate's rule (highest threshold with thorax recall ≥ 95 %: validation recall
95.2%, non-thorax routed to heart 0.5%). FETAL_PLANES_DB already has a "Fetal thorax" class, so no
separate heart-view classifier was needed (`outputs/routing_metrics.json`, `docs/figures/routing_confusion.png`):

| Held-out images | Routed to heart | head | re-acquire |
|---|---|---|---|
| FETAL_PLANES_DB test, Fetal thorax (n = 660) | **84.9%** | 0 | 100 |
| FETAL_PLANES_DB test, all other classes (n = 4611) | 0.4% | 1011 | 3581 |
| FETAL_PLANES_DB test, trans-thalamic (n = 765) | 0 | **95.6%** | 34 |
| FOCUS images the plane model never saw (n = 123) | **96.8%** | 0 | 4 |
| FOCUS images it saw in training (n = 173, optimistic) | 99.4% | 0 | 1 |
| HC18 test split (n = 151) | 1 | 58.3% | 62 |

Reading: the fair heart-detection number is the **96.8%** on FOCUS images unseen by the plane model
(median P(thorax) 0.9965). FETAL_PLANES_DB labels only "Thorax", not the specific cardiac view, so the router
cannot tell a four-chamber view from another thorax view: the lower 84.9% on all FETAL_PLANES_DB thorax images
and the chance that a non-four-chamber thorax view reaches the heart pipeline are limitations (a four-chamber-
specific check needs view labels; Phase 2). HC18 keeps the known domain gap of the TT gate
(58 % accepted); one early-gestation HC18 head (`019_2HC.png`, a small round skull) was routed to heart. The user
can always override the decision.

## Heart size reference (rule R3; Brief 4, #30, 8 Dec 2026)

What was checked (primary text, 8 Dec 2026; leads from a Gemini Deep Research report, every quote re-read at source):

| Source | What it gives | Used? |
|---|---|---|
| ASE 2023 fetal echocardiography guideline (Moon-Grady et al., J Am Soc Echocardiogr 36:679-723, doi:10.1016/j.echo.2023.04.014), Table 3, p. 686 | "measurement of cardiothoracic area ratio (normal <0.34)"; method (Fig. 18): inside chest area vs epicardial heart area | **Yes: R3 on the area ratio** |
| ISUOG 2023 cardiac screening guideline (Carvalho et al., Ultrasound Obstet Gynecol 61:788-803, doi:10.1002/uog.26224) | "A normal heart is usually no larger than one-third of the area of the chest." | Supporting statement (qualitative) |
| Sirilert et al. 2019 (J Ultrasound Med 38:999-1007, doi:10.1002/jum.14786), 683 Thai fetuses, 14-40 weeks | diameter CTR = 0.365 + 0.004 × GA weeks (SD = 0.031 + 0.001 × GA) | **No**: needs gestational age (FOCUS has none) and the abstract does not confirm the measurement matches the FOCUS minor-axis definition |

Why the area limit fits our measurement: our CTAR is the ellipse-area ratio of the segmented heart and thorax. On
the FOCUS annotations (routine screening images, FETAL_PLANES_DB) it has median 0.242 and 2.5-97.5th percentile
0.183-0.320; **1 of 296 images is ≥ 0.34** (a validation image). On the 50 test images the model's predicted CTAR
is ≥ 0.34 once (image 044: 0.456 vs reference 0.232, a thorax under-segmentation, Dice 0.71); that image is already
flagged low reliability by TTA (SD 0.060 > 0.027), so R3 is not applied there and R5 asks for a re-scan instead:
**0 false heart-size flags on the 50 test images.** No FOCUS image has a confirmed enlarged heart, so the
sensitivity of the flag is unknown. The ellipse is an approximation of the traced area the guideline uses.

Rule: area ratio ≥ 0.34 on a measurement TTA did not flag → Review recommended ("heart may be enlarged"); without
TTA the finding says "uncertainty not checked". Tests F25-F28.

**Detecting congenital heart disease (CHD) from images is Phase-2**: it needs labelled hospital data and clinical
validation; no public labelled fetal CHD image dataset was found. The prototype checks heart size only.

## Limitations

* 196 training images from one public source (two Barcelona hospitals, FETAL_PLANES_DB), one annotation team; no
  external test set. Generalisation to other machines, operators or gestational ages is unknown.
* Four-chamber images only: the model assumes the image *is* a four-chamber view (routing decides that, step 2).
* No reference range → no "abnormal CTR" flag; the ratio is shown for information only.
* CTR is a single static measurement; no cardiac-cycle phase (end-diastole) selection, no Doppler, no rhythm.
* One seed and one input size; no ensemble.


# Model card: CarmentaAI HC18 U-Net

> **Academic research prototype, not a medical device.** Not clinically validated. Must not be used
> for diagnosis, screening decisions or pregnancy care.

## Overview

| | |
|---|---|
| Task | Binary segmentation of the fetal head in 2-D ultrasound, then head-circumference (HC) measurement |
| Architecture | U-Net, 4 down/up levels, base 32 channels, BatchNorm, 7,762,465 parameters (`ml/model.py`) |
| Input | Grayscale image resized to 256 × 256, intensities / 255 |
| Output | Per-pixel head probability; mask = p ≥ 0.5, largest connected component |
| HC method | Mask resized back to original resolution → `cv2.fitEllipse` on its contour → perimeter by Ramanujan's second approximation → × pixel spacing (mm/px) |
| Checkpoint | `outputs/hc18_unet_best.pth` (epoch 50), not committed; regenerate with `python -m ml.train` |
| Owners | Nachiketha K G (training and evaluation), Pujari Varshitha (data pipeline) |

## Data

HC18 grand-challenge training set (van den Heuvel et al., *PLoS ONE* 13(8): e0200412, 2018;
doi:10.5281/zenodo.1327317): 999 images with ellipse annotations and reference HC. See
[`DATASET.md`](DATASET.md).

Split (`data/splits/hc18_split.csv`, seed 42): **by examination group** (filename prefix, 806 groups),
so repeat scans of the same fetus never cross splits; HC-stratified.

| Split | Images | Groups | Used for |
|---|---|---|---|
| train | 696 | 565 | weight updates |
| val | 152 | 120 | early stopping, LR schedule, checkpoint selection |
| test | 151 | 121 | **final evaluation only** (results below) |

The official HC18 test set (335 images) has no public labels and is used only for qualitative demos.

## Training

Adam (lr 1e-3, halved on a validation-Dice plateau of 5 epochs), BCE + soft Dice loss, batch 16, mixed
precision (AMP), augmentation (horizontal flip, rotation ±15°, scale 0.9–1.1, brightness/contrast),
early stopping with patience 15. NVIDIA RTX 4050 Laptop GPU (6 GB): 65 epochs, **11.4 min**.
Best validation Dice **0.9760** (IoU 0.9539) at epoch 50. Curves: `docs/screenshots/training_curves.png`.

## Results on the held-out test split (n = 151)

Produced by `python -m ml.evaluate` → `outputs/test_metrics.json`, `outputs/test_predictions.csv`.
Segmentation metrics are computed at the **original** image resolution against the filled reference ellipse.

| Metric | Mean ± SD | Median | Range |
|---|---|---|---|
| Dice | 0.973 ± 0.028 | 0.979 | 0.731 – 0.992 |
| IoU | 0.948 ± 0.046 | 0.960 | 0.576 – 0.984 |
| HC error, predicted − reference (mm) | −0.10 ± 2.95 | −0.33 | −7.67 – +11.58 |

* **HC mean absolute error: 2.18 mm** (mean absolute percentage error 1.48 %).
* Absolute HC error percentiles: P50 1.80 mm, P90 4.66 mm, P95 5.93 mm.
* Bland–Altman bias −0.10 mm, 95 % limits of agreement −5.89 to +5.69 mm.
* Ellipse-fit failures: 0 / 151.

Figures: `docs/screenshots/test_hc_agreement.png` (scatter + Bland–Altman),
`docs/screenshots/test_examples.png` (worst / median / best),
`docs/screenshots/official_test_set_qualitative.png`.

### Measurement-code check

Fitting ellipses to the 999 **reference** annotations reproduces the CSV reference HC with an MAE of
0.009 mm (filled-mask route: 0.078 mm). The HC error above therefore comes from the segmentation, not
from the geometry code (`tests/test_geometry.py`).

## Limitations

* **Small, early-gestation heads are the weakest case.** The two worst test images (`022_2HC`,
  `022_HC`, HC ≈ 65 mm) leak into surrounding tissue (Dice 0.73 / 0.86, HC error +11.6 / −5.2 mm).
* Trained and tested on one public dataset (HC18) only. No external validation; performance on other
  machines, sites, settings or populations is unknown.
* The U-Net itself assumes a trans-thalamic plane. Since Feature A, a separate standard-plane classifier
  checks this first (see the second model card below); the U-Net still segments whatever it is given.
* Pixel spacing must be supplied (HC18 CSV or scanner DICOM metadata). A wrong spacing scales HC proportionally.
* Quality indicators in the API (mean confidence, uncertain-boundary fraction, border contact, ellipse-fit
  ratio) are **heuristics**. On the test split they correlate only weakly with HC error (Spearman ≈ 0.1);
  the uncertain-boundary flag (> 5 % of pixels with 0.3 < p < 0.7) fired on 3 / 151 images, including the
  worst case. Thresholds were set before the test evaluation. They are not calibrated uncertainty.
  Feature B adds test-time-augmentation uncertainty (HC ± SD, Spearman ρ 0.27 with the real error), see the
  addendum at the end.
* Image-level resize to a square distorts the aspect ratio; this is undone before measurement.

## Bug history

An earlier version reported "Dice 1.0". That number was **invalid**: every training mask was empty
because of a resize-before-fill bug. See [`evidence/README.md`](evidence/README.md).

---

# Model card: standard-plane quality gate (Feature A)

> Same disclaimer: research prototype, not a medical device.

## Why

HC is defined on the **trans-thalamic (TT)** plane. Commercial machines measure HC automatically on whatever
image they are given; CarmentaAI first checks *which plane the image is* and warns (and withholds the
measurement) when it is not a confirmed TT plane. Owners: Pujari Varshitha (data), Nachiketha K G (model),
Vishwas K (API integration), Rakshitha V (UI).

## Overview

| | |
|---|---|
| Task | (1) plane: Fetal brain / abdomen / femur / thorax / Maternal cervix / Other; (2) brain sub-plane: Trans-thalamic / Trans-cerebellum / Trans-ventricular / Other |
| Architecture | ImageNet EfficientNet-B0 backbone (torchvision) + two linear heads, dropout 0.3 (`ml/planes.py`) |
| Input | Grayscale, letterboxed to **320 × 320**, replicated to 3 channels, ImageNet normalisation |
| Gate score | calibrated P(brain) × P(TT \| brain); **pass if ≥ 0.138** |
| Calibration | One temperature per head fitted on validation: T = 1.62 (plane), 2.28 (sub-plane) |
| Threshold rule | Largest threshold with validation TT recall ≥ 0.95 (fixed **before** test evaluation) |
| Checkpoint | `outputs/plane_classifier_best.pth` (epoch 16), not committed; `python -m ml.train_planes --size 320 --batch-size 32` |
| Latency (one 800×540 image, laptop) | 31 ms CPU, 61 ms RTX 4050 (segmentation: 81 ms CPU, 61 ms GPU) |

## Data and training

FETAL_PLANES_DB (Burgos-Artizzu et al., *Sci Rep* 2020): official test set kept untouched (5,271 images, 896
patients); official training set split by `Patient_num` into train 6,091 / val 1,038 images (762 / 134
patients). See [`DATASET.md`](DATASET.md). Loss = cross-entropy (plane) + cross-entropy (sub-plane, brain
images only). AdamW lr 3e-4, one-cycle schedule, batch 32, AMP, GPU augmentation, early stopping on validation
mean(plane macro-F1, sub-plane macro-F1): 22 epochs, **16.5 min** on the RTX 4050; best epoch 16 (validation
plane macro-F1 0.954, sub-plane macro-F1 0.785).

**Model selection (ablation).** Two input sizes were trained with the same recipe; the one with the better
**validation** score was kept, before either was evaluated on test. For completeness both test results:

| Input | Val score | Test plane acc / macro-F1 | Test sub-plane acc / macro-F1 | TT accepted | non-TT rejected | HC18 accepted |
|---|---|---|---|---|---|---|
| 224 px | 0.860 | 0.935 / 0.930 | 0.816 / 0.719 | 95.3 % | 93.2 % | 63.9 % |
| **320 px (deployed)** | **0.869** | **0.940 / 0.934** | **0.827 / 0.721** | **95.7 %** | **93.8 %** | **60.3 %** |

(224 px run: `outputs/plane_ablation_224px/`.)

## Results on the official FETAL_PLANES_DB test set

`python -m ml.evaluate_planes` → `outputs/plane_metrics.json`, `outputs/plane_test_predictions.csv`.

**Plane (n = 5,271): accuracy 0.940, macro-F1 0.934.** The dataset paper's best CNN (DenseNet-169) reports
a 6.2 % top-1 error on the same six classes, i.e. this model is in the same range.

| Plane | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Fetal brain | 0.987 | 0.991 | 0.989 | 1,472 |
| Fetal abdomen | 0.852 | 0.961 | 0.903 | 358 |
| Fetal femur | 0.870 | 0.891 | 0.880 | 524 |
| Fetal thorax | 0.907 | 0.956 | 0.931 | 660 |
| Maternal cervix | 0.995 | 0.995 | 0.995 | 645 |
| Other | 0.933 | 0.875 | 0.903 | 1,612 |

**Brain sub-plane (test brain images, n = 1,472): accuracy 0.827, macro-F1 0.721.**

| Sub-plane | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Trans-thalamic | 0.835 | 0.881 | 0.858 | 765 |
| Trans-cerebellum | 0.870 | 0.885 | 0.877 | 339 |
| Trans-ventricular | 0.822 | 0.732 | 0.774 | 302 |
| Other (brain) | 0.431 | 0.333 | 0.376 | 66 |

The paper reports a 25.0 % error for its best CNN on the three standard brain planes; our head also has an
"Other" class, so the numbers are not directly comparable. The main confusion is TV → TT (72 of 302 TV images).

**Calibration (temperature scaling, fitted on validation, measured on test):**

| Head | ECE before | ECE after | NLL before | NLL after |
|---|---|---|---|---|
| Plane | 0.035 | **0.014** | 0.245 | 0.197 |
| Brain sub-plane | 0.120 | **0.033** | 0.780 | 0.498 |

**Gate (threshold 0.138):**

| Test category | n | Passed |
|---|---|---|
| Brain: Trans-thalamic | 765 | **95.7 %** |
| Brain: Trans-ventricular | 302 | 52.3 % |
| Brain: Trans-cerebellum | 339 | 22.4 % |
| Brain: Other | 66 | 57.6 % |
| Abdomen / femur / thorax / cervix / other | 3,799 | 0.0–0.4 % (non-brain rejected 99.8 %) |

All non-TT images: 93.8 % rejected. The gate reliably stops **wrong-organ** images, but lets through about half
of the trans-ventricular and "other" brain planes, the cases closest to TT.

Figures: `docs/screenshots/plane_confusion.png`, `plane_reliability.png`, `plane_gate_scores.png`,
`plane_hc18_rejected.png`.

## HC18 acceptance (reported honestly)

All 1,334 HC18 images (999 training + 335 official test) are meant to be HC-measurement images, so ideally
all would pass. **60.3 % pass** (training set 60.9 %, test set 58.8 %). 94.5 % are recognised as fetal brain;
the loss is mostly TT vs TV (535 called TV vs 558 TT) and early gestation:

| HC18 reference HC (training set) | n | Recognised as brain | Accepted |
|---|---|---|---|
| < 100 mm (≈ ≤ 16 weeks) | 184 | 72.3 % | **31.5 %** |
| 100–150 mm | 61 | 96.7 % | 85.2 % |
| 150–200 mm | 538 | 99.8 % | 57.3 % |
| 200–250 mm | 67 | 100 % | 73.1 % |
| ≥ 250 mm | 149 | 98.7 % | 94.6 % |

Reasons: (1) FETAL_PLANES_DB covers 18–40 weeks only, while HC18 has many smaller, earlier heads;
(2) different machines and country, and HC18's black anonymisation boxes; (3) TT vs TV is a fine distinction
even inside FETAL_PLANES_DB. The threshold was **not** re-tuned on HC18. For demos on HC18 the API's
`override_plane_check` (UI: "Measure anyway") measures anyway and keeps the warning on the report.

## Limitations of the gate

* Trained on one dataset from two hospitals; domain shift is visible on HC18 (above). External validation on
  local hospital data is Phase-2 work.
* It classifies the plane; it does not score image quality within the plane (e.g. symmetry, calliper
  landmarks). It does not see the HC18 annotations.
* Calibration was fitted and checked in-distribution; calibrated probabilities on other scanners may be off.

---

# Model card addendum: measurement uncertainty by test-time augmentation (Feature B)

Owners: Nachiketha K G (method and evaluation), Vishwas K (API), Rakshitha V (UI).

## Method (`ml/uncertainty.py`)

The trained U-Net is run **8 times** per image under label-preserving transforms: identity, horizontal flip,
zoom 0.9 and 1.1, gamma 0.8 and 1.25, flip + zoom 0.9, flip + zoom 1.1. Every geometric transform is
**undone** on the probability map before combining (pixels a zoom-in pushed out of view fall back to the
identity pass). From the 8 passes:

* **HC ± SD:** an ellipse and HC per pass; SD over passes (and CV = SD / mean);
* **uncertainty map:** per-pixel SD of the 8 probability maps (heat-map overlay in the UI);
* **disagreement fraction:** pixels where the 8 binary masks do not all agree / their union.

**Low reliability, re-scan** is flagged if CV or disagreement exceeds its threshold. Rules fixed **before**
running, on the **validation** split (n = 152), stored in `outputs/uncertainty_calibration.json`:

| | Rule | Value |
|---|---|---|
| CV threshold | 90th percentile on validation | **1.05 %** |
| Disagreement threshold | 90th percentile on validation | **0.100** |
| Reported HC | lower validation MAE of single pass (1.843 mm) vs TTA mean (1.861 mm) | **single pass**; ± is the TTA SD |

## Results on the held-out test split (n = 151), `python -m ml.evaluate_uncertainty`

| Question | Result |
|---|---|
| Does the SD track the real error? Spearman(HC SD mm, \|HC error\| mm) | **ρ = 0.27** (95 % bootstrap CI 0.11–0.41, p < 0.001) |
| Relative: Spearman(CV %, \|HC error\| %) | ρ = 0.27 (CI 0.11–0.42, p < 0.001) |
| Spearman(disagreement, \|HC error\|) | ρ = 0.15 (CI −0.02 to 0.31, p = 0.08): **not significant** |
| HC SD distribution | median 0.38 mm, 90th percentile 1.42 mm, max 14.2 mm |
| Flagged "low reliability" | **17 / 151 (11 %)** |
| MAE of flagged vs unflagged images | **3.68 mm vs 1.99 mm** |
| Largest 10 % of errors (≥ 4.66 mm) that were flagged | 6 / 16 |
| MAE single pass vs TTA mean | 2.183 vs 2.191 mm (TTA does not improve accuracy) |

**Honest reading.** The correlation is real but weak-to-moderate: the flag catches images that are, on average,
almost twice as wrong, but a low SD does not guarantee an accurate HC (10 of the 16 largest errors were not
flagged). The worst Phase-1 test image, `022_2HC` (error 11.6 mm), gets the second-highest SD (7.8 mm) and is
flagged. 11 of the 17 flagged test images are also rejected by the plane gate (mostly early-gestation heads),
so the two checks overlap but are not redundant: e.g. `794_HC` passes the plane gate (P(TT) 0.91) and is
flagged by TTA (HC 301.4 ± 14.2 mm vs reference 308.5 mm).

Figures: `docs/screenshots/uncertainty_vs_error.png` (scatter, flagged in red),
`docs/screenshots/uncertainty_examples.png` (uncertainty maps, lowest to highest SD).

## Latency

| Setting | Without TTA | With TTA (8 passes) |
|---|---|---|
| Docker backend, CPU (Linux VM), API round trip | 0.22–0.24 s | **0.99–1.06 s** |
| Laptop GPU server (Windows), API round trip | 0.40–0.44 s | 1.21–1.28 s |
| Model only, RTX 4050, fresh process | 40–50 ms | 230–260 ms |

Notes: on the CPU the 8 passes run one at a time, because a batch of 8 was ~5× slower per image than single
passes on this machine. This Windows laptop throttles background processes after a few seconds of sustained
load, which inflates in-process timings (raw numbers in `outputs/uncertainty_metrics.json`,
`docs/evidence/docker_tta_latency.txt`). The API has `uncertainty=false` for a fast single-pass result.
Response PNGs are now encoded without `optimize` (about 7× faster, 5 % larger), which also sped up the Phase-1
path.

## Limitations

* TTA measures sensitivity to small input changes, not all sources of error (e.g. a consistently wrong
  boundary has a low SD). It is not a calibrated confidence interval.
* Thresholds come from 152 validation images of one dataset; they are not validated on other scanners.
* The transforms (flip, ±10 % zoom, gamma) are a design choice; other choices would give other SDs.

---

# Model card: CTG classifier and screening summary (Feature C)

> Same disclaimer: research prototype, not a medical device.

Owners: Yashwanth Gowda M N (CTG model and tests), Vishwas K (API and fusion endpoint), Rakshitha V (UI).

## CTG classifier (`ml/ctg.py`, `ml/train_ctg.py`)

| | |
|---|---|
| Task | Classify one CTG record as Normal / Suspect / Pathological (NSP, expert consensus label) |
| Input | The 21 SisPorto features of the UCI Cardiotocography dataset (AC…DP as events per second); API ranges in `ml/ctg.py` |
| Deployed model | XGBoost (`multi:softprob`, depth 4, learning rate 0.05, subsample 0.9, colsample 0.8), early-stopped on validation log-loss at iteration 359; saved truncated to that iteration (`outputs/ctg_xgb.json`, committed) |
| Imbalance | "Balanced" sample weights computed from the **train** split only; no resampling |
| Explanations | SHAP TreeExplainer on the same trees; the API returns the 5 largest contributions toward the predicted class |
| Latency | about 30 ms per record in the Docker CPU backend |

**Data and split.** UCI Cardiotocography (Ayres-de-Campos et al., 2000): 2,126 records, Normal 1,655 /
Suspect 295 / Pathological 176. 70/15/15 split stratified by NSP, seed 42, with the 10 groups of identical
records (22 rows) kept in one split (`data/splits/ctg_split.csv`). Hyper-parameters were fixed in advance; the
validation split is used only for XGBoost early stopping.

| Split | Normal | Suspect | Pathological | Total |
|---|---|---|---|---|
| train | 1,157 | 208 | 123 | 1,488 |
| val | 247 | 44 | 26 | 317 |
| test | 251 | 43 | 27 | 321 |

**Held-out test results** (`outputs/ctg_metrics.json`; macro-F1 95 % CI by bootstrap):

| Model | Accuracy | Macro-F1 (95 % CI) | ROC-AUC (macro OvR) | Suspect recall | Pathological recall |
|---|---|---|---|---|---|
| Logistic regression (standardised, balanced) | 0.857 | 0.778 (0.714–0.837) | 0.960 | 0.791 | 0.889 |
| Random forest (500 trees, balanced) | 0.944 | 0.910 (0.866–0.949) | 0.988 | 0.721 | 0.963 |
| **XGBoost (deployed)** | **0.975** | **0.963 (0.936–0.986)** | 0.987 | 0.884 | **1.000 (27/27)** |

XGBoost per class (precision / recall): Normal 0.980 / 0.988, Suspect 0.927 / 0.884, Pathological 1.000 / 1.000.
Confusion matrix (rows true, columns predicted; N, S, P): [248, 3, 0], [5, 38, 0], [0, 0, 27].

**Honest reading.** 27/27 Pathological recall has a Wilson 95 % CI of 0.875–1.000: the test set has only 27
pathological records. On the validation split XGBoost's macro-F1 was 0.918, so the test figure may be
somewhat optimistic. Suspect is the hardest class (5 of 43 called Normal). Random forest has the same ROC-AUC
but misses more Suspect records.

**SHAP** (mean |SHAP| on the test split): Pathological is driven by Median, ASTV, ALTV and Mean FHR; Normal by
accelerations (AC) and ASTV; Suspect by ALTV and AC. Figures: `docs/screenshots/ctg_confusion.png`,
`docs/screenshots/ctg_shap_pathological.png`.

## Fetal health summary (`ml/fusion.py`, brief 3: heart first)

Decision-level, **rule-based** fusion, organised in three sections shown in this order: **Heart** (CTG fetal
heart-rate class, ultrasound cardiothoracic ratio) → **Growth** (HC centile) → **Image quality** (view
recognised, plane check, measurement reliability). The most severe level wins; drivers of equal level are listed
heart first.

| Rule | Section | Condition | Level |
|---|---|---|---|
| R1 | Heart | CTG Pathological | **Urgent review** (always escalates) |
| R2 | Heart | CTG Suspect | Review recommended |
| R3 | Heart | Area ratio ≥ 0.34 on a reliable measurement (ASE 2023: normal < 0.34) | Review recommended (heart may be enlarged); diameter ratio information only |
| R4 | Heart | Heart image, but heart or thorax not found (no CTR) | Review recommended (re-acquire) |
| R5 | Heart | TTA flags the CTR as low reliability | Review recommended (re-scan) |
| R6 | Growth | HC below the 3rd or above the 97th INTERGROWTH-21st centile (\|z\| > 1.88) | Review recommended |
| R7 | Image quality | View not recognised by routing, or trans-thalamic plane not confirmed on a head image | Review recommended (re-acquire) |
| R8 | Image quality | TTA flags the HC as low reliability | Review recommended (re-scan) |
| R9 | all | Everything assessed is unremarkable | Routine |

Inputs that were not provided are listed as **not assessed** in their section, never assumed normal (a heart
image leaves the HC centile "not assessed"; a head image leaves the CTR "not assessed"); with no input at all the
level is "Insufficient data". The diameter CTR appears under `informational` ("no gestational-age-matched reference applied").
Rules R1, R2, R6–R9 are the brief-2 rules R1–R6 renumbered; R3–R5 are new (ADR-0011).

**Important limitation.** The heart dataset (FOCUS), the head datasets (HC18, FETAL_PLANES_DB) and the CTG dataset
(UCI) come from **different patients**. There is no paired record of a fetus's scans and CTG, so the fusion cannot
be learned or calibrated, and the combined level has no measured accuracy. The rules are illustrative, chosen to
be transparent and conservative (a pathological CTG can never be "reassured" by a normal scan). Learned
(feature-level) fusion and its calibration are Phase-2 work and need paired clinical data with ethics approval.

## Limitations of the CTG branch

* SisPorto features from one Portuguese hospital (1990s data); other CTG systems compute features differently.
* The NSP label is an expert consensus on the whole tracing, not an outcome (e.g. acidosis).
* Not validated on any external CTG dataset.
