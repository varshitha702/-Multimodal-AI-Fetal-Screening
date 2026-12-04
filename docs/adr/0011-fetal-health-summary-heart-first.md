# ADR-0011: Fetal health summary, heart first (fusion rules v2)

* Status: accepted (4 Dec 2026), supersedes the rule list of ADR-0008
* Module: fusion (Vishwas K), tests (Yashwanth Gowda M N)

## Context

Brief 3 renames the screening summary to "Fetal health summary" and asks for it to be organised heart first, with
rules for the new heart findings in the same documented style. The new heart output is the cardiothoracic ratio
(CTR) with its TTA reliability flag; no accessible primary source gives a reference range for this ratio.

## Decision

* Three sections in fixed order: **Heart** (CTG heart-rate class, ultrasound CTR) → **Growth** (HC centile) →
  **Image quality** (view recognised, plane check, reliability). Drivers of equal level are listed heart first.
* Rules R1–R9: R1/R2 CTG (a pathological CTG always escalates), R3 abnormal CTR **documented but not active**
  (no cited range; the CTR is reported under `informational` and never changes the level), R4 heart or thorax not
  found on a heart image, R5 CTR low reliability, R6 HC outside the 3rd–97th centile, R7 view not recognised or
  trans-thalamic plane not confirmed, R8 HC low reliability, R9 Routine.
* Missing inputs stay "not assessed" per section, never assumed normal.
* API: `/health-summary`; `/screening/summary` kept as an alias; new fields are optional, so older clients work.

## Consequences

* The brief-2 rule numbers changed (R3 → R6, R4 → R7, R5 → R8, R6 → R9); tests and docs were updated together.
* Once a cited CTR reference range exists, R3 can be activated by adding the range and its unit test; nothing
  else changes.
* The different-patients caveat now names all four datasets.
