# ADR-0010: Heart-first routing and the cardiothoracic ratio

* Status: accepted (4 Dec 2026)
* Module: heart model (Nachiketha K G), data (Pujari Varshitha), routing API (Vishwas K)

## Context

The faculty guide asked that the system first identify what an ultrasound image shows and lead with the fetal
heart and overall health, keeping the head (HC) as one part. The original brief is about cardiac and overall
fetal risk. A public, annotated fetal-heart dataset exists: FOCUS (Zenodo 14597550, CC BY 4.0, 300 four-chamber
images with heart and thorax ellipses), whose images all come from FETAL_PLANES_DB.

## Decision

* **Heart model:** the existing U-Net with two sigmoid output channels (heart, thorax), trained on a
  patient-disjoint FOCUS split (patients recovered by pixel-identical matching to FETAL_PLANES_DB; duplicates
  removed; official test set unchanged).
* **Measurement:** cardiothoracic **diameter** ratio as FOCUS defines it (minor axis of the heart ellipse / minor
  axis of the thorax ellipse, ellipses fitted to the predicted masks at original resolution), plus the area ratio.
  No accessible primary source gives a reference range for this ratio, so **no abnormal flag**: the value is
  reported with "reference range not established in this prototype".
* **Uncertainty:** the Feature-B TTA reused for CTR ± SD; low-reliability thresholds = validation P90.
* **Routing:** reuse the calibrated plane classifier (it already has a "Fetal thorax" class): TT head plane → head,
  else P(thorax) ≥ threshold → heart, else re-acquire. Threshold chosen on validation with the TT gate's rule
  (thorax recall ≥ 95 %). The user can override with an explicit choice.
* **API:** new `POST /api/v1/analyze` (auto-routing) and `POST /api/v1/heart/predict`; `/predict` unchanged for
  backwards compatibility.

## Consequences

* Held-out: Dice heart 0.920 / thorax 0.948, P_CTR 91.1 % (published U-Net 90.2 %), CTR MAE 0.038; 96.8 % of
  FOCUS images unseen by the plane model routed to heart, 0.4 % of non-thorax images.
* FETAL_PLANES_DB has no cardiac-view labels, so a non-four-chamber thorax view can reach the heart pipeline.
* 37 of the 50 FOCUS test images were training images of the plane classifier; routing is therefore reported
  on the unseen FOCUS images.
* Not done (Phase 2): four-chamber-specific view check, CTR reference range, a second heart dataset
  (first-trimester heart views were not used without a verified download and licence).

## Addendum (8 Dec 2026, Brief 4 #30): heart-size rule activated on the area ratio

A cited limit was found and checked at source: ASE 2023 fetal echocardiography guideline (Moon-Grady et al., J Am Soc
Echocardiogr 36:679-723, Table 3, p. 686), "cardiothoracic area ratio (normal <0.34)". Rule R3 now flags an area
ratio ≥ 0.34 on a measurement that TTA did not flag (Review recommended). The FOCUS annotations put 1 of 296 images at
or above 0.34; on the test set the rule gives no false flag (the one predicted value ≥ 0.34 is TTA-flagged). The
diameter ratio keeps "no gestational-age-matched reference" (Sirilert et al. 2019 needs GA and a confirmed
measurement method). CHD detection from images stays Phase-2. Details: MODEL_CARD, heart size reference.
