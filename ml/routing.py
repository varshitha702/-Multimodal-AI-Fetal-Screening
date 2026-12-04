"""Routing: "what does this ultrasound image show?" -> heart pipeline, head pipeline or re-acquire.

Uses the calibrated standard-plane classifier (FETAL_PLANES_DB, ``ml/planes.py``):

1. trans-thalamic head plane (the existing gate, P(brain) x P(TT | brain) >= its validation threshold) -> **head**;
2. otherwise P(Fetal thorax) >= the heart threshold -> **heart** (four-chamber pipeline, CTR);
3. otherwise -> **rejected** ("please re-acquire"), naming what the image looks like.

The heart threshold is chosen on the plane model's VALIDATION split with the same rule as the TT gate: the
highest threshold that keeps thorax recall >= 95 % (``ml/evaluate_routing.py`` ->
``outputs/routing_calibration.json``). The user can always override with an explicit choice.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
ROUTING_CALIBRATION_PATH = ROOT / "outputs" / "routing_calibration.json"
THORAX = "Fetal thorax"
TARGET_RECALL = 0.95

AnalysisType = Literal["heart", "head", "rejected"]
Requested = Literal["auto", "heart", "head"]


@dataclass(frozen=True)
class RouteDecision:
    analysis_type: AnalysisType
    detected: AnalysisType          # what the classifier alone would choose
    overridden: bool                # the user's explicit choice differs from the detection
    p_thorax: float
    tt_probability: float
    heart_threshold: float
    tt_threshold: float
    message: str


def choose_threshold(scores, is_positive, target_recall: float = TARGET_RECALL) -> float:
    """Highest threshold t such that recall(score >= t) >= target on the positives (same rule as the TT gate)."""
    pos = sorted((s for s, y in zip(scores, is_positive, strict=True) if y), reverse=True)
    if not pos:
        raise ValueError("no positive examples")
    k = max(1, math.ceil(target_recall * len(pos) - 1e-9))  # smallest k with k / n >= target
    return float(pos[k - 1])


def load_routing_calibration(path: Path = ROUTING_CALIBRATION_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def route(plane_probabilities: dict[str, float], tt_probability: float, tt_threshold: float,
          heart_threshold: float, requested: Requested = "auto") -> RouteDecision:
    """Decide the analysis for one image from the plane classifier's calibrated outputs."""
    if requested not in ("auto", "heart", "head"):
        raise ValueError(f"unknown requested analysis {requested!r}")
    p_thorax = float(plane_probabilities.get(THORAX, 0.0))
    if tt_probability >= tt_threshold:
        detected: AnalysisType = "head"
        msg = f"Fetal head, trans-thalamic plane (P = {tt_probability:.2f}): head biometry."
    elif p_thorax >= heart_threshold:
        detected = "heart"
        msg = f"Fetal thorax / heart view (P(thorax) = {p_thorax:.2f}): heart analysis."
    else:
        detected = "rejected"
        top = max(plane_probabilities, key=plane_probabilities.get)
        msg = (f"Looks like {top.lower()} ({plane_probabilities[top]:.0%}), not a four-chamber heart or a "
               "trans-thalamic head plane; please re-acquire, or choose the analysis yourself.")
    if requested == "auto" or requested == detected:
        return RouteDecision(detected, detected, False, p_thorax, tt_probability, heart_threshold, tt_threshold, msg)
    msg = f"Analysed as {requested} because you chose it. Automatic detection: {msg}"
    return RouteDecision(requested, detected, True, p_thorax, tt_probability, heart_threshold, tt_threshold, msg)
