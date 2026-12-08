# ADR-0012: Pregnancy timeline (patients, visits) and the alert engine

* Status: accepted (8 Dec 2026)
* Module: data model and alerts (Vishwas K), tests (Yashwanth Gowda M N)
* Issues: #32 (data model), #33 (alerts), #34 (API)

## Context

Brief 4 turns the single-analysis screening tool into a pregnancy-long monitor: one patient (pregnancy) has many
visits, each visit runs some of the modules (CTG trace → M1, heartbeat recording → M2, heart ultrasound, head
ultrasound, maternal vitals → M4), and the doctor needs alerts with a reason and a next step. There is no real
patient data; the demo must be built from public datasets only and be labelled as such.

## Decision

**Data model** (`backend/app/db/models.py`, SQLAlchemy 2.0, SQLite file `data/carmentaai.db`, gitignored,
`CARMENTAAI_DATABASE_URL`): Patient (LMP, EDD, `is_demo`, demo note) → Visit (date, GA in days) → ModuleResult
(module, source, headline numbers as columns, full response as JSON) and Alert (level, rule, module, reason, next
step, parent text, open / acknowledged / resolved). Create-all, no migrations yet (new schema). Foreign keys are
switched on for SQLite.

**Gestational age** (`ml/gestation.py`): GA in completed days from the first day of the LMP; EDD = LMP + 280 days
(Naegele's rule; ACOG Committee Opinion No. 700, 2017, doi:10.1097/AOG.0000000000002046; the abstract, checked on
PubMed, says GA and EDD are set from the LMP and/or the first accurate ultrasound; the 280-day sentence is in the
paywalled full text and is **not yet verified at source**). Dates before the LMP or beyond 45 weeks are refused.
Ultrasound re-dating is not implemented: the doctor enters the dates they have settled on.

**Alert engine** (`ml/alerts.py`, pure functions, unit-tested): rules A1-A10 evaluated on the latest visit, plus a
trend rule over all visits. Levels Urgent > Review > Re-scan; ordering by level, then heart first (CTG, heartbeat,
heart ultrasound, head ultrasound, maternal). Cited thresholds are reused from the modules (FIGO 2015 via
`ml/figo.py`, ASE 2023 via `ml/fusion.py`, INTERGROWTH-21st via `ml/fusion.py`); two rules are **design choices**
and say so in their text: A5 (recording estimate in < 50 % of windows → re-scan) and A6 (FHR fell ≥ 20 bpm between
two measurements ≤ 14 days apart → review; the window keeps the slow, expected fall of FHR over months from firing).
A4 compares a short recording with FIGO's 110-160 bpm baseline range and tells the doctor to confirm with a CTG,
because a FIGO baseline needs 10 minutes. Missing modules are listed as "not done at this visit", never normal.
Every alert carries a plain-language parent text from a fixed template per level, which never names a finding or
diagnosis (tested against a list of banned words).

The single-analysis Fetal health summary (`ml/fusion.py`, R1-R9, ADR-0011) stays for the existing endpoints; the
alert engine is the pregnancy-level layer on top of the module results.

**Demo data** (`python -m backend.app.db.seed`): four fictional pregnancies assembled from committed public-dataset
results (CTU-UHB, Matonia 2020, FOCUS, HC18, UCI Maternal Health Risk), each result naming its source and "(demo)".
Each demo shows one scenario: routine (no alert), pathological labour trace (Urgent), measurements to repeat
(Re-scan + maternal Review), falling heart rate and small head (two Reviews).

## Consequences

* A visit's modules come from different public subjects in the demo; the demo note says so.
* The trend rule and the recording rules are not clinical standards; changing them needs a new ADR.
* No authentication provider and no real data: the API (#34) has a demo login only.
* SQLite is enough for a prototype; PostgreSQL and migrations are Phase-2 (ROADMAP).

## Addendum (8 Dec 2026, #34): API behaviour

* **Alert sync after an upload** (`backend/app/db/alert_sync.py`): the visit that received the result (evaluated
  on the visits up to it) and the latest visit are re-evaluated. New alerts are stored open; stored ones keep their
  status (a doctor's acknowledge / resolve is never undone); an open or acknowledged alert of that visit whose
  condition no longer holds (the result was replaced) is resolved automatically. Alerts of other visits are left
  alone, so an unaddressed alert is never closed by a later, unrelated visit.
* **One result per module per visit**: a new upload replaces the previous one (a repeated scan is a new upload).
* **Demo login**: HMAC-signed role token, no passwords; the existing single-analysis endpoints stay token-free.

## Addendum (8 Dec 2026, #35): website

* The parent view shows the parent texts of active alerts only. With no alert it says that no follow-up was asked
  for, never "normal": the modules are not clinically validated, and an absent alert is not a normal result. The
  issue's example sentence ("baby's heart rate looked normal this visit") is therefore not used (ROADMAP item 11).
* Demo patient names carry the doctor's scenario after ":" ("Demo D: falling heart rate and small head"); the parent
  view shows only the part before it, so no finding reaches the parent through the name.
* The dashboard ranks by **open** alerts; an acknowledged alert stays active (listed, resolvable) but no longer
  raises the patient's rank, because the doctor has seen it.
