# ADR-0013: FHR signal analysis (FIGO 2015) from a raw CTG trace

* Status: accepted (7 Dec 2026)
* Module: M1a fetal heart rate (Nachiketha K G); data (Pujari Varshitha); tests (Yashwanth Gowda M N)
* Code: `ml/fhr.py` (loading, artefacts), `ml/figo.py` (FIGO features + category), `ml/ctu_features.py` (CTU-UHB run)
* Note: ADR-0011 is the fetal health summary; ADR-0012 is reserved for the pregnancy timeline and alert engine.

## Context

Brief 4 puts the fetal heart rate first. The existing CTG model (ADR-0008) needs the 21 SisPorto features
pre-computed; a hospital has a raw FHR trace. FIGO's 2015 intrapartum CTG consensus (Ayres-de-Campos, Spong,
Chandraharan, Int J Gynaecol Obstet 131:13-24, doi:10.1016/j.ijgo.2015.06.020) defines the features in words
and classifies a tracing as normal / suspicious / pathological (Table 1, p.22). It gives no algorithm.

## Decision

1. **Every clinical threshold is FIGO's, quoted in `ml/figo.py` with section and page and pinned by test A28**:
   baseline 110-160 bpm; tachy-/bradycardia > 160 / < 110 bpm for > 10 min; pathological baseline < 100 bpm;
   variability = bandwidth in 1-min segments, normal 5-25 bpm, reduced < 5 bpm for > 50 min (or > 3 min within
   a deceleration), increased > 25 bpm for > 30 min; acceleration > 15 bpm, > 15 s and < 10 min, onset to peak
   < 30 s (10 bpm / 10 s before 32 weeks); deceleration > 15 bpm for > 15 s; gradual = > 30 s between
   beginning/end and nadir; prolonged > 3 min; pathological single deceleration > 5 min; contractions 45-120 s;
   repetitive = associated with > 50 % of contractions; repetitive late or prolonged decelerations during
   30 min (20 min with reduced variability) = pathological; late decelerations also 10-15 bpm when there are no
   accelerations and variability is reduced; tachysystole > 5 contractions / 10 min.
2. **Implementation choices FIGO leaves open are engineering parameters** (`ArtefactConfig`, `AnalysisConfig`),
   never presented as clinical thresholds:
   * artefacts: 0 / NaN = signal loss; outside 50-240 bpm removed; jumps > 25 bpm from the last accepted sample
     rejected unless the new level stays within 10 bpm for 1.25 s; gaps ≤ 5 s interpolated (and excluded from
     variability), longer gaps never filled;
   * baseline: per 10-min window centred on each minute, start from the 30-min median (FIGO allows "evaluation
     of longer time periods"), remove events, keep the less oscillatory half of the 1-min segments, take the mean;
     iterate; no rounding;
   * events are timed on a 5-s moving median of the FHR and end when the FHR is back within 5 bpm of the baseline;
     onset/recovery are timed to the first/last sample at ≥ 90 % of the depth;
   * contractions: 10-s average, tone = rolling 20th percentile over 10 min, peaks with prominence ≥ 10 units and
     width 45-120 s at 85 % of the prominence; a deceleration is associated with a contraction it overlaps
     (contraction + 60 s); a repetitiveness window needs ≥ 3 contractions.
3. **Not assessed, said so in the output (`not_assessed`) and never shown as normal**: sinusoidal pattern;
   early decelerations (FIGO gives no numbers for "shallow, short-lasting"; a gradual early deceleration is called
   late-type, which can over-call but not under-call); repetitiveness without a usable UC signal (then the category
   is `None` = "not assessable" if decelerations are present).
4. **Category rule** (`classify`): pathological if any Table-1 pathological feature; normal only if every
   normality criterion is met and assessed; otherwise suspicious.

## How the engineering parameters were chosen (no outcome data used)

The first version timed events on the raw 4 Hz signal at baseline crossings. On CTU-UHB stage 1 it called 259 of
506 traces pathological (51 %), with a median 16 decelerations per hour and merged runs of decelerations into
"> 5 min" events (visual check of records 1004, 1005, 1007). Five variants of the event timing were compared on
80 records (every 6th) **using only plausibility, never pH**: decelerations per record, share of late-type, number
of > 5-min events, and the category split against the clinician split reported for this database in
Chudáček 2014, Table 1 (Chudáček 2011: normal 139 / suspicious 306 / pathological 107 of 552). The 5-s median with
a 5-bpm return margin gave pathological 18 / suspicious 32 / normal 29 / not assessable 1 of 80, closest to that
split, with the fewest merged events, and was kept. A first spike rule (median of the previous 5 s) removed real
decelerations (median 7.8 %, up to 89.9 % of a record flagged); it was replaced by the jump-and-settle rule above
(median 0.05 %, max 7.2 %).

## Consequences

* The FIGO features are validated against **synthetic traces with known answers** (tests A01-A29). CTU-UHB v1.0.0
  has no expert FIGO annotations, so the classifier is **not** validated against clinicians; the category split
  is only a plausibility check. This is stated in the model card and the UI.
* FIGO 2015 is an **intrapartum** guideline and CTU-UHB is labour data (≥ 37 weeks). Antenatal CTG earlier in
  pregnancy is outside both; the UI labels the analysis "intrapartum (labour) CTG".
* Contraction detection from a tocodynamometer is approximate (FIGO: only frequency is reliable); it undercounts
  on noisy UC, which makes "repetitive" under-assessed (fewer windows with ≥ 3 contractions), not over-called.
* The features table `outputs/ctu_features.csv` feeds the acidaemia model (M1b, ADR to follow in #28).

## Addendum (8 Dec 2026): acidaemia model (M1b) cut from the product

A model trained on the M1a features to predict umbilical artery pH ≤ 7.05 reached test AUC 0.73 (95 % CI
0.57-0.89; FIGO category alone 0.65). The confound check (`python -m ml.acidaemia_confound`, training CV only)
showed the signal comes from % signal loss, which mostly marks caesarean recordings that end with transfer to
theatre (median loss 33.5 % vs 13.0 %; acidaemia 26 % vs 6.5 %). With signal loss removed and only recordings with a
second stage, the FHR features give CV AUC 0.52 (logistic) / 0.48 (XGBoost), i.e. chance.

Decision: the FIGO 2015 analysis remains the intrapartum output; no acidaemia score is shown in the API or website.
The code, split and outputs stay as a reproducible negative result (`docs/MODEL_CARD.md`, M1b).
