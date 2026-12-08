"""Loads the maternal risk model (M4) once and serves predictions with per-prediction explanations.

Model: temperature-scaled XGBoost on UCI Maternal Health Risk (ml/maternal_model.py, docs/MODEL_CARD.md M4).
Explanation: TreeSHAP contributions computed by XGBoost itself (`pred_contribs=True`, the same values as
`shap.TreeExplainer`), toward the predicted class, in log-odds. Context for the baby's risk, **not a diagnosis**.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from backend.app.core.config import Settings
from ml.maternal_model import apply_temperature, top_factors

log = logging.getLogger("carmentaai.maternal")

# Range of each feature in the training data (UCI Maternal Health Risk, all 1,014 rows; docs/DATASET.md).
# A value outside it is accepted (if plausible) but flagged: the model never saw such a value.
TRAINING_RANGE = {"Age": (10, 70), "SystolicBP": (70, 160), "DiastolicBP": (49, 100), "BS": (6.0, 19.0),
                  "BodyTemp": (98.0, 103.0), "HeartRate": (7, 90)}


class MaternalService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.meta: dict | None = None
        self.load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        path = Path(self.settings.maternal_model_path)
        meta_path = path.with_name("maternal_model.json")
        try:
            import xgboost as xgb

            if not path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(path if not path.is_file() else meta_path)
            m = xgb.XGBClassifier()
            m.load_model(path)
            self.meta = json.loads(meta_path.read_text())
            self.model = m
            log.info("maternal model loaded", extra={"model": str(path)})
        except FileNotFoundError as exc:
            self.load_error = f"Maternal model not found: {exc}"
            log.warning("maternal model not loaded", extra={"reason": self.load_error})
        except Exception as exc:  # broken file: the API still starts, the endpoint returns 503
            self.load_error = f"Maternal model failed to load: {exc}"
            log.warning("maternal model not loaded", extra={"reason": self.load_error})

    def predict(self, vitals: dict[str, float]) -> dict:
        import xgboost as xgb

        feats, classes = self.meta["features"], self.meta["classes"]
        x = np.array([[float(vitals[f]) for f in feats]])
        p = apply_temperature(self.model.predict_proba(x), self.meta["temperature"])[0]
        k = int(p.argmax())
        contribs = self.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
        shap_row = contribs[0, k, :-1]        # last column is the bias term
        outside = [f for f in feats if not TRAINING_RANGE[f][0] <= vitals[f] <= TRAINING_RANGE[f][1]]
        return {"risk": classes[k], "probabilities": {c: round(float(q), 4) for c, q in zip(classes, p, strict=True)},
                "p_high": float(p[classes.index("high risk")]),
                "top_factors": top_factors(shap_row, {f: float(vitals[f]) for f in feats}),
                "outside_training_range": outside, "temperature": self.meta["temperature"],
                "note": "Context for the baby's risk, not a diagnosis (UCI Maternal Health Risk labels)."}
