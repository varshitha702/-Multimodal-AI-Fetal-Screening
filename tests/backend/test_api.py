"""Backend API tests (numbered T1..T20, referenced in docs/TESTING.md).

A randomly initialised U-Net checkpoint is written to a temp dir so these tests do not need
the trained weights (they test the API contract, not segmentation accuracy).
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import Settings
from backend.app.main import create_app
from ml.model import UNet
from ml.planes import INPUT_SIZE, PlaneNet


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "test_unet.pth"
    torch.save({"model_state_dict": UNet().state_dict(), "image_size": 256, "epoch": 1,
                "best_val_dice": 0.5, "architecture": "UNet(base=32, in=1, out=1)"}, path)
    return path


def make_client(checkpoint_path, **overrides) -> TestClient:
    # By default no plane classifier (gate "unavailable"), so these contract tests never depend on whether a
    # trained plane checkpoint happens to exist in outputs/.
    overrides.setdefault("plane_checkpoint_path", checkpoint_path.parent / "no_plane_model.pth")
    overrides.setdefault("heart_checkpoint_path", checkpoint_path.parent / "no_heart_model.pth")
    settings = Settings(checkpoint_path=checkpoint_path, device="cpu", **overrides)
    return TestClient(create_app(settings))


def plane_checkpoint(directory, threshold: float):
    """Random-weight plane classifier; threshold 0 makes the gate always pass, > 1 always warn."""
    torch.manual_seed(0)
    path = directory / f"planes_t{threshold}.pth"
    torch.save({"model_state_dict": PlaneNet().state_dict(), "epoch": 3, "input_size": INPUT_SIZE,
                "temperature_plane": 1.0, "temperature_subplane": 1.0, "tt_threshold": threshold,
                "planes": [], "subplanes": [], "architecture": "test"}, path)
    return path


@pytest.fixture(scope="module")
def client(checkpoint):
    with make_client(checkpoint) as c:
        yield c


def png_bytes(w=320, h=240, mode="L", fmt="PNG") -> bytes:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (h, w) if mode == "L" else (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def post(client, data: bytes, content_type="image/png", name="scan.png", **form):
    # TTA (8 passes) is on by default in the API; the contract tests switch it off for speed, T33-T38 test it.
    form.setdefault("uncertainty", "false")
    return client.post("/api/v1/predict", files={"file": (name, data, content_type)},
                       data={k: str(v) for k, v in form.items()})


# --- system endpoints ---------------------------------------------------------------------------

def test_T01_health_ok_when_model_loaded(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "plane_model_loaded": False,
                        "ctg_model_loaded": True, "heart_model_loaded": False, "version": "1.0.0"}


def test_T02_model_info(client):
    r = client.get("/api/v1/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["input_size"] == 256 and body["checkpoint_epoch"] == 1
    assert "not a medical device" in body["disclaimer"]


def test_T03_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/v1/health", "/api/v1/model-info", "/api/v1/predict"} <= set(paths)


# --- /predict: normal cases -----------------------------------------------------------------------

def test_T04_predict_valid_png_with_pixel_size(client):
    r = post(client, png_bytes(), pixel_size_mm=0.1)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["image_width"] == 320 and body["image_height"] == 240
    assert body["pixel_size_mm"] == 0.1
    for key in ("mask_png_base64", "overlay_png_base64"):
        img = Image.open(io.BytesIO(base64.b64decode(body[key])))
        assert img.size == (320, 240)
    assert set(body["quality"]) >= {"mean_confidence", "uncertain_fraction", "flags", "touches_border"}
    assert "not a medical device" in body["disclaimer"]


def test_T05_predict_valid_jpeg_rgb(client):
    r = post(client, png_bytes(mode="RGB", fmt="JPEG"), content_type="image/jpeg", name="scan.jpg")
    assert r.status_code == 200, r.text


def test_T06_predict_without_pixel_size_reports_no_hc(client):
    body = post(client, png_bytes()).json()
    assert body["head_circumference_mm"] is None and body["head_area_mm2"] is None
    assert any("pixel spacing" in f for f in body["quality"]["flags"])


def test_T07_hc_is_consistent_with_ellipse_and_pixel_size(client):
    body = post(client, png_bytes(), pixel_size_mm=0.2).json()
    if body["ellipse"] is None:
        pytest.skip("random weights produced no ellipse")
    e = body["ellipse"]
    assert e["semi_major_mm"] == pytest.approx(e["semi_major_px"] * 0.2, abs=0.01)
    assert body["head_circumference_mm"] > 0


# --- /predict: boundary cases -------------------------------------------------------------------

def test_T08_minimum_size_image_accepted(client):
    assert post(client, png_bytes(64, 64)).status_code == 200


def test_T09_tiny_image_rejected_400(client):
    r = post(client, png_bytes(32, 32))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_image"


def test_T10_file_just_under_limit_accepted(checkpoint):
    data = png_bytes()
    with make_client(checkpoint, max_upload_mb=len(data) / (1024 * 1024) + 0.001) as c:
        assert post(c, data).status_code == 200


def test_T11_file_over_limit_rejected_413(checkpoint):
    data = png_bytes()
    with make_client(checkpoint, max_upload_mb=(len(data) - 1) / (1024 * 1024)) as c:
        r = post(c, data)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "file_too_large"


def test_T12_huge_11mb_file_rejected_413(client):
    r = post(client, b"\x89PNG\r\n\x1a\n" + b"\0" * (11 * 1024 * 1024))
    assert r.status_code == 413


# --- /predict: negative cases -------------------------------------------------------------------

def test_T13_corrupted_png_rejected_400(client):
    data = png_bytes()
    r = post(client, data[: len(data) // 2])  # truncated file
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_image"


def test_T14_random_bytes_with_png_type_rejected_400(client):
    assert post(client, b"this is not an image at all").status_code == 400


def test_T15_empty_file_rejected_400(client):
    assert post(client, b"").status_code == 400


def test_T16_wrong_content_type_rejected_415(client):
    r = post(client, b"%PDF-1.4 ...", content_type="application/pdf", name="report.pdf")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_T17_real_gif_disguised_as_png_rejected_415(client):
    buf = io.BytesIO()
    Image.new("L", (100, 100)).save(buf, format="GIF")
    assert post(client, buf.getvalue()).status_code == 415


@pytest.mark.parametrize("value", ["-0.1", "0", "5", "abc"])
def test_T18_invalid_pixel_size_rejected_422(client, value):
    r = client.post("/api/v1/predict", files={"file": ("a.png", png_bytes(), "image/png")},
                    data={"pixel_size_mm": value})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_T19_missing_file_rejected_422(client):
    assert client.post("/api/v1/predict", data={"pixel_size_mm": "0.1"}).status_code == 422


# --- missing model ------------------------------------------------------------------------------

def test_T20_missing_checkpoint_gives_503_and_degraded_health(tmp_path):
    with make_client(tmp_path / "does_not_exist.pth") as c:
        health = c.get("/api/v1/health").json()
        assert health["status"] == "degraded" and health["model_loaded"] is False
        r = post(c, png_bytes())
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "model_not_loaded"
        assert c.get("/api/v1/model-info").status_code == 503


# --- gestational age / INTERGROWTH-21st centile ----------------------------------------------------

def test_T21_ga_with_pixel_size_returns_growth_assessment(client):
    body = post(client, png_bytes(), pixel_size_mm=0.2, gestational_age_weeks=22.0).json()
    if body["head_circumference_mm"] is None:
        pytest.skip("random weights produced no ellipse")
    g = body["growth"]
    assert g["gestational_age_weeks"] == 22.0
    assert g["median_mm"] == 196.3  # published INTERGROWTH-21st median at 22 weeks
    assert 0 <= g["centile"] <= 100 and "INTERGROWTH-21st" in g["reference"]


def test_T22_no_ga_means_no_growth_block(client):
    assert post(client, png_bytes(), pixel_size_mm=0.2).json()["growth"] is None


def test_T23_ga_without_pixel_size_gives_flag_not_centile(client):
    body = post(client, png_bytes(), gestational_age_weeks=30).json()
    assert body["growth"] is None
    assert any("centile needs HC" in f for f in body["quality"]["flags"])


@pytest.mark.parametrize("value", ["13.9", "40.5", "-1", "abc"])
def test_T24_ga_outside_standard_range_rejected_422(client, value):
    r = client.post("/api/v1/predict", files={"file": ("a.png", png_bytes(), "image/png")},
                    data={"gestational_age_weeks": value})
    assert r.status_code == 422


def test_T25_centile_curves_endpoint(client):
    body = client.get("/api/v1/reference/hc-centiles").json()
    pts = body["points"]
    assert pts[0]["ga_weeks"] == 14 and pts[-1]["ga_weeks"] == 40 and len(pts) == 53
    assert round(pts[0]["p50"], 1) == 97.9  # published median at 14 weeks


# --- standard-plane quality gate (Feature A) -------------------------------------------------------

@pytest.fixture(scope="module")
def gate_pass_client(checkpoint):
    with make_client(checkpoint, plane_checkpoint_path=plane_checkpoint(checkpoint.parent, 0.0)) as c:
        yield c


@pytest.fixture(scope="module")
def gate_warn_client(checkpoint):
    with make_client(checkpoint, plane_checkpoint_path=plane_checkpoint(checkpoint.parent, 1.01)) as c:
        yield c


def test_T26_health_and_model_info_report_plane_model(gate_pass_client):
    assert gate_pass_client.get("/api/v1/health").json()["plane_model_loaded"] is True
    info = gate_pass_client.get("/api/v1/model-info").json()["plane_classifier"]
    assert info["tt_threshold"] == 0.0 and info["checkpoint_epoch"] == 3


def test_T27_gate_pass_reports_measurement(gate_pass_client):
    body = post(gate_pass_client, png_bytes(), pixel_size_mm=0.2).json()
    pc = body["plane_check"]
    assert pc["status"] == "pass" and body["measurement_withheld"] is False
    assert pc["plane"] in pc["plane_probabilities"]
    assert sum(pc["plane_probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert "Trans-thalamic plane confirmed" in pc["message"]
    if body["ellipse"] is not None:
        assert body["head_circumference_mm"] > 0


def test_T28_gate_warn_withholds_measurement(gate_warn_client):
    body = post(gate_warn_client, png_bytes(), pixel_size_mm=0.2, gestational_age_weeks=22).json()
    pc = body["plane_check"]
    assert pc["status"] == "warn" and pc["overridden"] is False
    assert "HC is defined on the trans-thalamic plane; please re-acquire" in pc["message"]
    assert body["measurement_withheld"] is True
    assert body["head_circumference_mm"] is None and body["head_area_mm2"] is None and body["growth"] is None
    assert body["quality"]["flags"][0].startswith("Measurement withheld")
    assert body["overlay_png_base64"]  # the outline is still shown


def test_T29_gate_warn_with_override_measures(gate_warn_client):
    body = post(gate_warn_client, png_bytes(), pixel_size_mm=0.2, override_plane_check="true").json()
    pc = body["plane_check"]
    assert pc["status"] == "warn" and pc["overridden"] is True and "Measured anyway" in pc["message"]
    assert body["measurement_withheld"] is False
    if body["ellipse"] is None:
        pytest.skip("random weights produced no ellipse")
    assert body["head_circumference_mm"] > 0


def test_T30_no_plane_model_means_unavailable_not_blocking(client):
    body = post(client, png_bytes(), pixel_size_mm=0.2).json()
    assert body["plane_check"]["status"] == "unavailable"
    assert body["measurement_withheld"] is False


def test_T31_plane_check_endpoint(gate_warn_client, client):
    r = gate_warn_client.post("/api/v1/plane-check", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["status"] == "warn" and r.json()["tt_probability"] is not None
    assert client.post("/api/v1/plane-check", files={"file": ("a.png", png_bytes(), "image/png")}
                       ).json()["status"] == "unavailable"
    bad = gate_warn_client.post("/api/v1/plane-check", files={"file": ("a.pdf", b"%PDF", "application/pdf")})
    assert bad.status_code == 415
    assert gate_warn_client.post("/api/v1/plane-check",
                                 files={"file": ("a.png", b"junk", "image/png")}).status_code == 400


def test_T32_invalid_override_flag_rejected_422(client):
    r = client.post("/api/v1/predict", files={"file": ("a.png", png_bytes(), "image/png")},
                    data={"override_plane_check": "maybe"})
    assert r.status_code == 422


# --- test-time-augmentation uncertainty (Feature B) -------------------------------------------------

def test_T33_default_predict_includes_tta_uncertainty(client):
    r = client.post("/api/v1/predict", files={"file": ("a.png", png_bytes(), "image/png")},
                    data={"pixel_size_mm": "0.2"})
    body = r.json()
    u = body["uncertainty"]
    assert r.status_code == 200 and u["n_passes"] == 8 and len(u["hc_passes_mm"]) == 8
    assert 0 <= u["disagreement_fraction"] <= 1 and u["tta_ms"] > 0
    assert set(u["thresholds"]) == {"hc_cv_percent", "disagreement_fraction"}   # committed calibration file
    assert Image.open(io.BytesIO(base64.b64decode(body["uncertainty_png_base64"]))).size == (320, 240)
    if u["hc_sd_mm"] is not None:
        assert u["hc_sd_mm"] >= 0 and u["hc_mean_mm"] > 0


def test_T34_uncertainty_false_skips_tta(client):
    body = post(client, png_bytes(), pixel_size_mm=0.2, uncertainty="false").json()
    assert body["uncertainty"] is None and body["uncertainty_png_base64"] is None


def test_T35_low_reliability_flag_and_quality_message(checkpoint):
    with make_client(checkpoint) as c:
        c.app.state.model_service.uncertainty_calibration = {
            "thresholds": {"hc_cv_percent": -1.0, "disagreement_fraction": -1.0}}   # everything is "unreliable"
        body = post(c, png_bytes(), pixel_size_mm=0.2, uncertainty="true").json()
    u = body["uncertainty"]
    assert u["low_reliability"] is True and u["reasons"]
    assert body["quality"]["flags"][0].startswith("Low reliability, re-scan recommended")


def test_T36_no_calibration_means_no_flag(checkpoint):
    with make_client(checkpoint) as c:
        c.app.state.model_service.uncertainty_calibration = None
        u = post(c, png_bytes(), pixel_size_mm=0.2, uncertainty="true").json()["uncertainty"]
    assert u["low_reliability"] is False and u["thresholds"] is None


def test_T37_withheld_measurement_hides_tta_hc(gate_warn_client):
    body = post(gate_warn_client, png_bytes(), pixel_size_mm=0.2, uncertainty="true").json()
    u = body["uncertainty"]
    assert body["measurement_withheld"] is True
    assert u["hc_mean_mm"] is None and u["hc_sd_mm"] is None and u["hc_passes_mm"] == []
    assert u["disagreement_fraction"] is not None


def test_T38_model_info_uncertainty_and_bad_flag(client):
    info = client.get("/api/v1/model-info").json()["uncertainty"]
    assert info["n_passes"] == 8 and info["primary_hc"] in ("single", "tta_mean")
    r = client.post("/api/v1/predict", files={"file": ("a.png", png_bytes(), "image/png")},
                    data={"uncertainty": "sometimes"})
    assert r.status_code == 422


# --- CTG branch and screening summary (Feature C) ---------------------------------------------------

def ctg_examples(c):
    return c.get("/api/v1/ctg/examples").json()


def test_T39_ctg_predict_examples(client):
    examples = ctg_examples(client)
    assert len(examples) == 6 and {e["label"] for e in examples} == {"Normal", "Suspect", "Pathological"}
    assert all(e["split"] == "test" for e in examples)
    for e in examples:
        r = client.post("/api/v1/ctg/predict", json=e["features"])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["predicted_class"] == e["label"]
        assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)
        assert len(body["top_factors"]) == 5 and "different patients" in body["note"]


@pytest.mark.parametrize("change", [
    {"drop": "LB"},                      # missing field
    {"set": ("extra_feature", 1.0)},     # unknown field
    {"set": ("LB", 300)},                # above range (50-240 bpm)
    {"set": ("AC", -0.1)},               # negative rate
    {"set": ("ASTV", 101)},              # percentage > 100
    {"set": ("Tendency", 2)},            # outside -1..1
    {"set": ("MSTV", "abc")},            # not a number
    {"set": ("Mean", "NaN")},            # NaN rejected
])
def test_T40_ctg_invalid_input_422(client, change):
    feats = dict(ctg_examples(client)[0]["features"])
    if "drop" in change:
        feats.pop(change["drop"])
    else:
        k, v = change["set"]
        feats[k] = v
    r = client.post("/api/v1/ctg/predict", json=feats)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_T41_ctg_model_missing_gives_503_but_summary_works(checkpoint, tmp_path):
    with make_client(checkpoint, ctg_model_path=tmp_path / "none.json") as c:
        assert c.get("/api/v1/health").json()["ctg_model_loaded"] is False
        feats = ctg_examples(c)[0]["features"]
        r = c.post("/api/v1/ctg/predict", json=feats)
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_loaded"
        assert c.post("/api/v1/screening/summary", json={"ctg_class": "Normal"}).status_code == 200


def test_T42_screening_summary_levels(client):
    def level(body):
        return client.post("/api/v1/screening/summary", json=body).json()["level"]

    normal = {"plane_status": "pass", "hc_z_score": 0.2, "hc_centile": 57.9, "low_reliability": False,
              "ctg_class": "Normal", "ctg_probability": 0.99}
    assert level(normal) == "Routine"
    assert level({**normal, "ctg_class": "Pathological"}) == "Urgent review"
    assert level({**normal, "ctg_class": "Suspect"}) == "Review recommended"
    assert level({**normal, "hc_z_score": -2.1}) == "Review recommended"
    assert level({**normal, "plane_status": "warn"}) == "Review recommended"
    assert level({**normal, "low_reliability": True}) == "Review recommended"
    assert level({}) == "Insufficient data"


def test_T43_screening_summary_explains_itself(client):
    body = client.post("/api/v1/screening/summary", json={
        "plane_status": "warn", "measurement_withheld": True, "ctg_class": "Pathological"}).json()
    assert [d["rule"] for d in body["drivers"]] == ["R1", "R7"]  # rules renumbered heart first in brief 3
    assert any("HC centile" in m for m in body["not_assessed"])
    assert len(body["rules"]) == 9 and any("different patients" in c for c in body["caveats"])
    assert "not a medical device" in body["disclaimer"]


@pytest.mark.parametrize("bad", [{"ctg_class": "Bad"}, {"plane_status": "maybe"}, {"hc_centile": 120},
                                 {"ctg_probability": 1.5}, {"unknown": 1}])
def test_T44_screening_summary_invalid_422(client, bad):
    assert client.post("/api/v1/screening/summary", json=bad).status_code == 422


def test_T45_model_info_and_openapi_include_ctg(client):
    info = client.get("/api/v1/model-info").json()["ctg_classifier"]
    assert info["test"]["macro_f1"] > 0.9 and set(info["comparison_test_macro_f1"]) == {
        "logistic_regression", "random_forest", "xgboost"}
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/v1/ctg/predict", "/api/v1/ctg/examples", "/api/v1/screening/summary"} <= set(paths)


# --- fetal heart and auto-routing (brief 3) -------------------------------------------------------

@pytest.fixture(scope="module")
def heart_checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("heart") / "heart_unet.pth"
    torch.save({"model_state_dict": UNet(out_channels=2).state_dict(), "image_size": 128, "epoch": 7,
                "architecture": "UNet(base=32, in=1, out=2)", "channels": ["cardiac", "thorax"]}, path)
    return path


@pytest.fixture(scope="module")
def heart_client(checkpoint, heart_checkpoint):
    with make_client(checkpoint, heart_checkpoint_path=heart_checkpoint) as c:
        yield c


def post_to(client, path, data: bytes | None = None, content_type="image/png", name="scan.png", **form):
    form.setdefault("uncertainty", "false")
    return client.post(path, files={"file": (name, data if data is not None else png_bytes(), content_type)},
                       data={k: str(v) for k, v in form.items()})


def test_T46_health_reports_heart_model(heart_client):
    assert heart_client.get("/api/v1/health").json()["heart_model_loaded"] is True


def test_T47_heart_predict_contract(heart_client):
    r = post_to(heart_client, "/api/v1/heart/predict")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["image_width"] == 320 and body["image_height"] == 240
    assert body["ctr_source"] == "single_pass" and body["uncertainty"] is None
    assert "ASE 2023" in body["reference_range"] and "0.34" in body["reference_range"]
    assert "minor axis" in body["ctr_definition"] and "Phase-2" in body["reference_range"]
    assert body["ctr"] is None or 0 < body["ctr"] < 2
    if body["ctr"] is None:  # random weights: no made-up ratio, and the reason is given
        assert any("detected" in f for f in body["flags"])
    assert Image.open(io.BytesIO(base64.b64decode(body["overlay_png_base64"]))).size == (320, 240)
    assert "not a medical device" in body["disclaimer"]


def test_T48_heart_predict_with_uncertainty(heart_client):
    body = post_to(heart_client, "/api/v1/heart/predict", uncertainty="true").json()
    u = body["uncertainty"]
    assert u["n_passes"] == 8 and len(u["ctr_passes"]) == 8
    assert 0 <= u["disagreement_fraction"] <= 1 and u["tta_ms"] > 0
    assert body["uncertainty_png_base64"]


def test_T49_heart_predict_503_without_heart_model(client):
    r = post_to(client, "/api/v1/heart/predict")
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_loaded"


def test_T50_heart_predict_rejects_bad_files(heart_client):
    assert post_to(heart_client, "/api/v1/heart/predict", b"hello", "text/plain", "x.txt").status_code == 415
    assert post_to(heart_client, "/api/v1/heart/predict", b"not really a png").status_code == 400


def test_T51_analyze_without_plane_classifier_asks_for_a_choice(heart_client):
    body = post_to(heart_client, "/api/v1/analyze").json()
    assert body["routing"]["analysis_type"] == "rejected" and body["routing"]["detected"] == "unavailable"
    assert body["heart"] is None and body["head"] is None
    assert "choose heart or head" in body["routing"]["message"]


def test_T52_analyze_explicit_heart_runs_heart_pipeline(heart_client):
    body = post_to(heart_client, "/api/v1/analyze", analysis="heart").json()
    assert body["routing"]["analysis_type"] == "heart" and body["routing"]["overridden"] is True
    assert body["heart"] is not None and body["head"] is None


def test_T53_analyze_explicit_head_runs_head_pipeline(heart_client):
    body = post_to(heart_client, "/api/v1/analyze", analysis="head", pixel_size_mm=0.1).json()
    assert body["routing"]["analysis_type"] == "head"
    assert body["head"]["pixel_size_mm"] == 0.1 and body["heart"] is None


def test_T54_analyze_auto_rejects_unrecognised_image(checkpoint, heart_checkpoint, tmp_path):
    # TT threshold > 1 never passes; a random classifier gives P(thorax) far below the validation heart threshold.
    with make_client(checkpoint, heart_checkpoint_path=heart_checkpoint,
                     plane_checkpoint_path=plane_checkpoint(tmp_path, 2.0)) as c:
        body = post_to(c, "/api/v1/analyze").json()
    assert body["routing"]["analysis_type"] == "rejected" and body["routing"]["detected"] == "rejected"
    assert "re-acquire" in body["routing"]["message"]
    assert body["routing"]["heart_threshold"] > 0.5 and body["plane_check"]["status"] == "warn"
    assert body["heart"] is None and body["head"] is None


def test_T55_analyze_auto_routes_confirmed_head_plane_to_head(checkpoint, heart_checkpoint, tmp_path):
    with make_client(checkpoint, heart_checkpoint_path=heart_checkpoint,
                     plane_checkpoint_path=plane_checkpoint(tmp_path, 0.0)) as c:
        body = post_to(c, "/api/v1/analyze", pixel_size_mm=0.1).json()
    assert body["routing"]["analysis_type"] == "head" and body["routing"]["overridden"] is False
    assert body["head"]["plane_check"]["status"] == "pass" and body["head"]["measurement_withheld"] is False


def test_T56_analyze_heart_choice_without_heart_model_gives_503(client):
    assert post_to(client, "/api/v1/analyze", analysis="heart").status_code == 503


@pytest.mark.parametrize("form", [{"analysis": "lung"}, {"pixel_size_mm": -1}, {"gestational_age_weeks": 50}])
def test_T57_analyze_invalid_parameters_422(heart_client, form):
    assert post_to(heart_client, "/api/v1/analyze", **form).status_code == 422


def test_T58_model_info_and_openapi_include_heart_and_routing(heart_client):
    info = heart_client.get("/api/v1/model-info").json()
    assert info["heart_model"]["channels"] == ["cardiac", "thorax"]
    assert info["heart_model"]["test_metrics"]["n"] == 50
    assert info["routing"]["heart_threshold"] > 0.5
    paths = heart_client.get("/openapi.json").json()["paths"]
    assert {"/api/v1/heart/predict", "/api/v1/analyze"} <= set(paths)


# --- Fetal health summary, heart first (brief 3) --------------------------------------------------

HEART_SUMMARY = {"analysis_type": "heart", "heart_detected": True, "ctr": 0.447, "ctr_sd": 0.037, "ctar": 0.205,
                 "heart_low_reliability": True, "ctg_class": "Normal", "ctg_probability": 0.99}


def test_T59_health_summary_is_heart_first(client):
    r = client.post("/api/v1/health-summary", json=HEART_SUMMARY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["title"] == "Fetal health summary" and body["level"] == "Review recommended"
    assert [s["name"] for s in body["sections"]] == ["Heart", "Growth", "Image quality"]
    assert body["drivers"][0]["rule"] == "R5" and body["drivers"][0]["section"] == "Heart"
    assert "0.447 ± 0.037" in body["sections"][0]["informational"][0]
    assert any("HC centile" in m for m in body["sections"][1]["not_assessed"])


def test_T60_old_screening_path_is_an_alias(client):
    a = client.post("/api/v1/health-summary", json=HEART_SUMMARY).json()
    b = client.post("/api/v1/screening/summary", json=HEART_SUMMARY).json()
    assert a == b


@pytest.mark.parametrize("bad", [{"analysis_type": "lung"}, {"ctr": 0}, {"ctr": 3}, {"ctr_sd": -0.1}])
def test_T61_health_summary_invalid_heart_fields_422(client, bad):
    assert client.post("/api/v1/health-summary", json=bad).status_code == 422

