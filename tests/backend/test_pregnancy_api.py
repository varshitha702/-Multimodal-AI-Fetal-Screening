"""Pregnancy API tests (T62-T77, docs/TESTING.md): demo login, patients, visits, per-module uploads, alerts,
timeline, parent view. Synthetic recordings with a known answer and a random-weight head U-Net (from test_api), so
no raw data or trained ultrasound weights are needed (runs in CI). The maternal model is the committed one.
"""
from __future__ import annotations

import io
import re
from datetime import date, timedelta

import numpy as np
import pytest
from scipy.io import wavfile
from sqlalchemy.orm import Session

from backend.app.core.auth import DemoUser, make_token, read_token
from backend.app.core.errors import NotAuthenticatedError
from backend.app.db.seed import seed
from backend.app.db.session import make_engine
from tests.backend.test_api import checkpoint, make_client, png_bytes  # noqa: F401  (checkpoint is a fixture)

TODAY = date.today()
RNG = np.random.default_rng(0)
HIGH_RISK = {"Age": 35, "SystolicBP": 140, "DiastolicBP": 100, "BS": 15, "BodyTemp": 98, "HeartRate": 90}
LOW_RISK = {"Age": 25, "SystolicBP": 120, "DiastolicBP": 80, "BS": 7.5, "BodyTemp": 98, "HeartRate": 76}


# ---------------------------------------------------------------- fixtures and synthetic recordings
def db_url(tmp_path) -> str:
    return f"sqlite:///{(tmp_path / 'preg.db').as_posix()}"


@pytest.fixture
def client(checkpoint, tmp_path):  # noqa: F811
    with make_client(checkpoint, database_url=db_url(tmp_path)) as c:
        yield c


@pytest.fixture
def seeded(checkpoint, tmp_path):  # noqa: F811
    url = db_url(tmp_path)
    with Session(make_engine(url)) as s:
        seed(s, today=TODAY)
    with make_client(checkpoint, database_url=url) as c:
        yield c


def login(c, role="doctor", patient_id=None) -> dict:
    r = c.post("/api/v1/auth/demo-login", json={"role": role, "patient_id": patient_id})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def new_visit(c, h, weeks_ago_lmp=30) -> tuple[int, int]:
    lmp = TODAY - timedelta(weeks=weeks_ago_lmp)
    pid = c.post("/api/v1/patients", headers=h, json={"display_name": "Test", "lmp": lmp.isoformat()}).json()["id"]
    vid = c.post(f"/api/v1/patients/{pid}/visits", headers=h, json={}).json()["id"]
    return pid, vid


def ctg_csv(base_bpm: float, minutes: float = 40, with_time=True) -> bytes:
    """4 Hz trace: baseline + 6 bpm oscillation + noise + a 30-s acceleration every 10 min."""
    fs = 4
    t = np.arange(int(minutes * 60 * fs)) / fs
    x = base_bpm + 6 * np.sin(2 * np.pi * t / 20) + RNG.normal(0, 1.0, t.size)
    for s in range(300, int(minutes * 60) - 60, 600):
        x[(t >= s) & (t < s + 30)] += 20
    rows = [f"{a:.2f},{b:.2f}" for a, b in zip(t, x, strict=True)] if with_time else [f"{b:.2f}" for b in x]
    return (("time_s,fhr\n" if with_time else "fhr\n") + "\n".join(rows)).encode()


def spikes(n: int, fs: float, bpm: float, width_s: float, phase_s: float = 0.0) -> np.ndarray:
    t = np.arange(n) / fs
    x = np.zeros(n)
    for b in np.arange(phase_s, n / fs, 60.0 / bpm):
        x += np.exp(-0.5 * ((t - b) / (width_s / 2)) ** 2)
    return x


def abdominal_csv(fhr: float, seconds=60, maternal=True) -> bytes:
    fs, n = 500.0, int(500 * seconds)
    m = 10 * spikes(n, fs, 80.0, 0.06, 0.13) if maternal else np.zeros(n)
    f = spikes(n, fs, fhr, 0.02, 0.05)
    x = np.stack([m * g + f + 0.05 * RNG.standard_normal(n) for g in (1.0, 0.7, 1.3, 0.9)], axis=1)
    return "\n".join(",".join(f"{v:.4f}" for v in row) for row in x).encode()


def pcg_wav(bpm=150.0, seconds=40, fs=4000) -> bytes:
    n = fs * seconds
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 150 * t) * spikes(n, fs, bpm, 0.04) + 0.05 * RNG.standard_normal(n)
    buf = io.BytesIO()
    wavfile.write(buf, fs, (x / np.abs(x).max() * 20000).astype(np.int16))
    return buf.getvalue()


def up(c, h, vid, module, name, data, ctype="text/csv", **form):
    return c.post(f"/api/v1/visits/{vid}/{module}", headers=h, files={"file": (name, data, ctype)},
                  data={k: str(v) for k, v in form.items()})


def alerts_of(resp) -> list[tuple[str, str, str]]:
    return [(a["level"], a["rule"], a["status"]) for a in resp.json()["evaluation"]["alerts"]]


# ---------------------------------------------------------------- T62-T63 demo login
def test_t62_demo_login_roles(client):
    h = login(client)
    assert client.get("/api/v1/auth/me", headers=h).json() == {"role": "doctor", "patient_id": None}
    pid, _ = new_visit(client, h)
    hp = login(client, "parent", pid)
    assert client.get("/api/v1/auth/me", headers=hp).json() == {"role": "parent", "patient_id": pid}
    assert client.post("/api/v1/auth/demo-login", json={"role": "parent"}).status_code == 422
    assert client.post("/api/v1/auth/demo-login", json={"role": "parent", "patient_id": 999}).status_code == 404
    assert client.post("/api/v1/auth/demo-login", json={"role": "admin"}).status_code == 422


def test_t63_token_required_and_checked(client):
    assert client.get("/api/v1/patients").status_code == 401
    assert client.get("/api/v1/patients", headers={"Authorization": "Bearer abc.def"}).status_code == 401
    token, _ = make_token(DemoUser("doctor"), "another-secret", 1)
    assert client.get("/api/v1/patients", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    with pytest.raises(NotAuthenticatedError, match="expired"):
        t, _ = make_token(DemoUser("doctor"), "s", hours=1, now=0)
        read_token(t, "s", now=3601)
    assert read_token(make_token(DemoUser("doctor"), "s", hours=1, now=0)[0], "s", now=3599).role == "doctor"
    pid, _ = new_visit(client, login(client))
    hp = login(client, "parent", pid)
    assert client.get("/api/v1/patients", headers=hp).status_code == 403
    assert client.get("/api/v1/alerts", headers=hp).status_code == 403
    assert client.get("/api/v1/health").status_code == 200        # existing endpoints need no token


# ---------------------------------------------------------------- T64-T65 patients and visits
def test_t64_create_patient_dates(client):
    h = login(client)
    lmp = TODAY - timedelta(days=100)
    r = client.post("/api/v1/patients", headers=h, json={"display_name": "P", "lmp": lmp.isoformat()})
    assert r.status_code == 201
    j = r.json()
    assert date.fromisoformat(j["edd"]) - lmp == timedelta(days=280)
    assert j["ga_days_today"] == 100 and j["ga_label_today"] == "14+2" and j["is_demo"] is False
    edd = TODAY + timedelta(days=50)
    j = client.post("/api/v1/patients", headers=h, json={"display_name": "Q", "edd": edd.isoformat()}).json()
    assert j["ga_days_today"] == 230
    bad = [{"display_name": "R"}, {"display_name": "", "lmp": lmp.isoformat()},
           {"display_name": "R", "lmp": lmp.isoformat(), "edd": (lmp + timedelta(days=290)).isoformat()},
           {"display_name": "R", "lmp": (TODAY + timedelta(days=1)).isoformat()}]
    for body in bad:
        assert client.post("/api/v1/patients", headers=h, json=body).status_code == 422, body
    # LMP and EDD one day apart is accepted (rounding)
    ok = {"display_name": "S", "lmp": lmp.isoformat(), "edd": (lmp + timedelta(days=281)).isoformat()}
    assert client.post("/api/v1/patients", headers=h, json=ok).status_code == 201


def test_t65_create_visit_ga_and_limits(client):
    h = login(client)
    lmp = TODAY - timedelta(days=200)
    pid = client.post("/api/v1/patients", headers=h, json={"display_name": "P", "lmp": lmp.isoformat()}).json()["id"]
    v = client.post(f"/api/v1/patients/{pid}/visits", headers=h, json={"note": "booking"})
    assert v.status_code == 201
    assert v.json()["ga_days"] == 200 and v.json()["ga_label"] == "28+4" and v.json()["trimester"] == 3
    assert len(v.json()["not_done"]) == 5
    v0 = client.post(f"/api/v1/patients/{pid}/visits", headers=h, json={"visit_date": lmp.isoformat()})
    assert v0.status_code == 201 and v0.json()["ga_days"] == 0
    for d in (lmp - timedelta(days=1), TODAY + timedelta(days=1)):
        assert client.post(f"/api/v1/patients/{pid}/visits", headers=h,
                           json={"visit_date": d.isoformat()}).status_code == 422
    old = client.post("/api/v1/patients", headers=h, json={"display_name": "Old",
                      "lmp": (TODAY - timedelta(days=316)).isoformat()}).json()
    assert old["ga_days_today"] is None
    assert client.post(f"/api/v1/patients/{old['id']}/visits", headers=h, json={}).status_code == 422
    assert client.post("/api/v1/patients/999/visits", headers=h, json={}).status_code == 404
    assert client.get("/api/v1/visits/999", headers=h).status_code == 404
    assert client.get(f"/api/v1/visits/{v.json()['id']}", headers=h).json()["note"] == "booking"


# ---------------------------------------------------------------- T66-T67 CTG upload
def test_t66_ctg_upload_normal_and_negative(client):
    h = login(client)
    _, vid = new_visit(client, h, 39)
    r = up(client, h, vid, "ctg", "trace.csv", ctg_csv(140))
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["module"] == "ctg" and res["figo_category"] == "normal"
    assert res["fhr_baseline_bpm"] == pytest.approx(140, abs=2)
    assert res["payload"]["uc_channel"] is False and r.json()["evaluation"]["alerts"] == []
    assert up(client, h, vid, "ctg", "t.csv", ctg_csv(140, with_time=False), fs_hz=4).status_code == 200
    short = up(client, h, vid, "ctg", "t.csv", ctg_csv(140, minutes=9.9))
    assert short.status_code == 400 and "10 minutes" in short.json()["error"]["message"]
    for data in (b"", b"fhr\nabc\n", b"a,b,c,d\n1,2,3,4\n", b"\xff\xfe\x00"):
        assert up(client, h, vid, "ctg", "t.csv", data).status_code == 400, data
    assert up(client, h, vid, "ctg", "t.csv", ctg_csv(140), fs_hz=0).status_code == 400
    assert up(client, h, 999, "ctg", "t.csv", ctg_csv(140)).status_code == 404


def test_t67_alert_opens_then_resolves_when_result_replaced(client):
    h = login(client)
    _, vid = new_visit(client, h, 39)
    r = up(client, h, vid, "ctg", "brady.csv", ctg_csv(95))       # FIGO 2015: baseline < 100 bpm -> pathological
    assert r.json()["result"]["figo_category"] == "pathological"
    assert alerts_of(r) == [("Urgent", "A1", "open")]
    assert r.json()["evaluation"]["level"] == "Urgent"
    r = up(client, h, vid, "ctg", "normal.csv", ctg_csv(140))       # replaced -> condition gone -> resolved
    assert alerts_of(r) == [] and r.json()["evaluation"]["level"] is None
    hist = client.get("/api/v1/alerts", headers=h, params={"status": "all"}).json()
    assert [(a["rule"], a["status"]) for a in hist] == [("A1", "resolved")] and hist[0]["resolved_at"]
    assert len(client.get(f"/api/v1/visits/{vid}", headers=h).json()["results"]) == 1   # one result per module


# ---------------------------------------------------------------- T68-T69 heartbeat upload
def test_t68_heartbeat_abdominal_and_pcg(client):
    h = login(client)
    _, vid = new_visit(client, h)
    r = up(client, h, vid, "heartbeat", "ab.csv", abdominal_csv(140), kind="abdominal_ecg", fs_hz=500)
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["fhr_bpm"] == pytest.approx(140, abs=2) and res["fhr_coverage"] >= 0.8
    assert res["payload"]["maternal_peaks"] == pytest.approx(80, abs=3)
    r = up(client, h, vid, "heartbeat", "s.wav", pcg_wav(150), "audio/wav", kind="pcg")
    assert r.status_code == 200, r.text
    assert r.json()["result"]["fhr_bpm"] == pytest.approx(150, abs=2)
    assert r.json()["result"]["payload"]["fs_hz"] == 2000      # 4 kHz -> 2 kHz as in the validation


def test_t69_heartbeat_negative(client):
    h = login(client)
    _, vid = new_visit(client, h)
    ab = abdominal_csv(140)
    assert up(client, h, vid, "heartbeat", "ab.csv", ab, kind="abdominal_ecg").status_code == 400     # no fs
    assert up(client, h, vid, "heartbeat", "ab.csv", ab, kind="ecg", fs_hz=500).status_code == 422
    assert up(client, h, vid, "heartbeat", "ab.csv", abdominal_csv(140, seconds=5), kind="abdominal_ecg",
              fs_hz=500).status_code == 400                                                       # < one window
    assert up(client, h, vid, "heartbeat", "x.wav", b"not a wav", "audio/wav", kind="pcg").status_code == 400
    assert up(client, h, vid, "heartbeat", "x.csv", b"1,2\n3,x\n", kind="abdominal_ecg", fs_hz=500).status_code == 400
    assert client.get(f"/api/v1/visits/{vid}", headers=h).json()["results"] == []


def test_t70_heartbeat_boundary_rules(client):
    """A4 at 100 bpm (< 110, FIGO 2015 normal baseline); none at 140; A5 when < 50 % of windows have a rate."""
    h = login(client)
    _, vid = new_visit(client, h)
    r = up(client, h, vid, "heartbeat", "ab.csv", abdominal_csv(100, maternal=False), kind="abdominal_ecg",
           fs_hz=500)
    assert r.json()["result"]["fhr_bpm"] == pytest.approx(100, abs=2)
    assert [(a, b) for a, b, _ in alerts_of(r)] == [("Review", "A4")]
    fs = 2000
    buf = io.BytesIO()
    wavfile.write(buf, fs, (RNG.standard_normal(fs * 60) * 3000).astype(np.int16))
    r = up(client, h, vid, "heartbeat", "noise.wav", buf.getvalue(), "audio/wav", kind="pcg")
    assert r.json()["result"]["fhr_coverage"] < 0.5
    assert [(a, b) for a, b, _ in alerts_of(r)] == [("Re-scan", "A5")]
    statuses = {a["rule"]: a["status"] for a in client.get("/api/v1/alerts", headers=h,
                                                             params={"status": "all"}).json()}
    assert statuses == {"A4": "resolved", "A5": "open"}


# ---------------------------------------------------------------- T71 ultrasound upload
def test_t71_ultrasound_routes_through_analyze(client):
    h = login(client)
    _, vid = new_visit(client, h, 22)
    img = png_bytes()
    # heart model missing in the test settings -> 503
    assert up(client, h, vid, "ultrasound", "s.png", img, "image/png", analysis="heart",
              uncertainty="false").status_code == 503
    # no plane classifier -> automatic detection unavailable -> not recognised, nothing stored
    r = up(client, h, vid, "ultrasound", "s.png", img, "image/png", uncertainty="false")
    assert r.status_code == 422 and "nothing stored" in r.json()["error"]["message"]
    # explicit head with the random-weight U-Net: stored as head_us, GA from the visit
    r = up(client, h, vid, "ultrasound", "s.png", img, "image/png", analysis="head", pixel_size_mm=0.15,
           uncertainty="false")
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["module"] == "head_us" and "overlay_png_base64" not in res["payload"]["head"]
    assert res["plane_ok"] is None                  # plane check unavailable: neither passed nor failed
    if res["payload"]["head"]["growth"]:
        assert res["payload"]["head"]["growth"]["gestational_age_weeks"] == pytest.approx(22.0)
    assert up(client, h, vid, "ultrasound", "s.gif", img, "image/gif").status_code == 415


# ---------------------------------------------------------------- T72-T73 maternal
def test_t72_maternal_vitals(client):
    h = login(client)
    _, vid = new_visit(client, h)
    r = client.post(f"/api/v1/visits/{vid}/maternal", headers=h, json=HIGH_RISK)
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["maternal_risk"] == "high risk" and res["maternal_p_high"] > 0.5
    p = res["payload"]
    assert len(p["top_factors"]) == 3 and abs(sum(p["probabilities"].values()) - 1) < 1e-3
    assert [(a, b) for a, b, _ in alerts_of(r)] == [("Review", "A10")]
    r = client.post(f"/api/v1/visits/{vid}/maternal", headers=h, json=LOW_RISK)
    assert r.json()["result"]["maternal_risk"] == "low risk" and alerts_of(r) == []
    edge = {**LOW_RISK, "HeartRate": 120}                           # plausible but above the training maximum 90
    assert client.post(f"/api/v1/visits/{vid}/maternal", headers=h,
                       json=edge).json()["result"]["payload"]["outside_training_range"] == ["HeartRate"]
    for bad in ({**LOW_RISK, "DiastolicBP": 120}, {**LOW_RISK, "BodyTemp": 37}, {"Age": 30}):
        assert client.post(f"/api/v1/visits/{vid}/maternal", headers=h, json=bad).status_code == 422, bad
    assert client.post("/api/v1/visits/999/maternal", headers=h, json=LOW_RISK).status_code == 404


def test_t73_maternal_model_missing_503(checkpoint, tmp_path):  # noqa: F811
    with make_client(checkpoint, database_url=db_url(tmp_path),
                     maternal_model_path=tmp_path / "missing.json") as c:
        h = login(c)
        _, vid = new_visit(c, h)
        r = c.post(f"/api/v1/visits/{vid}/maternal", headers=h, json=LOW_RISK)
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_loaded"
        assert up(c, h, vid, "ctg", "t.csv", ctg_csv(140)).status_code == 200    # other modules still work


# ---------------------------------------------------------------- T74 alerts
def test_t74_alert_acknowledge_resolve(seeded):
    h = login(seeded)
    active = seeded.get("/api/v1/alerts", headers=h).json()
    assert [a["level"] for a in active][:1] == ["Urgent"]
    levels = ["Re-scan", "Review", "Urgent"]
    assert [levels.index(a["level"]) for a in active] == sorted((levels.index(a["level"]) for a in active),
                                                                reverse=True)
    aid = active[0]["id"]
    r = seeded.post(f"/api/v1/alerts/{aid}/acknowledge", headers=h)
    assert r.json()["status"] == "acknowledged" and r.json()["acknowledged_at"]
    assert seeded.post(f"/api/v1/alerts/{aid}/acknowledge", headers=h).json()["status"] == "acknowledged"
    assert aid not in [a["id"] for a in seeded.get("/api/v1/alerts", headers=h, params={"status": "open"}).json()]
    assert seeded.post(f"/api/v1/alerts/{aid}/resolve", headers=h).json()["status"] == "resolved"
    assert seeded.post(f"/api/v1/alerts/{aid}/resolve", headers=h).status_code == 409
    assert seeded.post(f"/api/v1/alerts/{aid}/acknowledge", headers=h).status_code == 409
    assert seeded.post("/api/v1/alerts/9999/resolve", headers=h).status_code == 404
    assert seeded.get("/api/v1/alerts", headers=h, params={"status": "bogus"}).status_code == 422


# ---------------------------------------------------------------- T75 patient list order
def test_t75_patients_sorted_by_alert_level(seeded):
    h = login(seeded)
    pts = seeded.get("/api/v1/patients", headers=h).json()
    assert [p["display_name"][:6] for p in pts] == ["Demo B", "Demo C", "Demo D", "Demo A"]
    assert [p["highest_open_level"] for p in pts] == ["Urgent", "Review", "Review", None]
    assert all(p["is_demo"] and "public research datasets" in p["demo_note"] for p in pts)
    detail = seeded.get(f"/api/v1/patients/{pts[0]['id']}", headers=h).json()
    assert detail["evaluation"]["level"] == "Urgent" and len(detail["visits"]) == 3
    assert "academic research prototype" in detail["disclaimer"].lower()
    assert seeded.get("/api/v1/patients/999", headers=h).status_code == 404


# ---------------------------------------------------------------- T76 timeline
def test_t76_timeline_series_and_bands(seeded):
    h = login(seeded)
    pts = seeded.get("/api/v1/patients", headers=h).json()
    pid = next(p["id"] for p in pts if p["display_name"].startswith("Demo D"))
    t = seeded.get(f"/api/v1/patients/{pid}/timeline", headers=h).json()
    s = {x["key"]: x for x in t["series"]}
    assert list(s) == ["fhr", "ctar", "ctr", "hc_centile", "maternal_p_high"]
    assert s["fhr"]["band"] == [110.0, 160.0] and s["ctar"]["band"] == [0.0, 0.34]
    assert s["hc_centile"]["band"] == [3, 97]
    fhr = s["fhr"]["points"]
    assert len(fhr) == 2 and fhr[0]["ga_days"] < fhr[1]["ga_days"] and fhr[0]["value"] - fhr[1]["value"] >= 20
    assert s["hc_centile"]["points"][0]["flagged"] is True                 # Demo D: HC below the 3rd centile
    assert s["ctr"]["band"] is None and "FIGO 2015" in s["fhr"]["reference"]
    assert seeded.get("/api/v1/patients/999/timeline", headers=h).status_code == 404


# ---------------------------------------------------------------- T77 parent view
BANNED = re.compile(r"\b(pathological|suspicious|bradycardia|tachycardia|enlarged|abnormal|risk|ratio|centile|"
                    r"FIGO|bpm|diagnos(is|ed) of)\b", re.IGNORECASE)


def test_t77_parent_view_is_plain_and_scoped(seeded):
    h = login(seeded)
    pts = {p["display_name"][:6]: p["id"] for p in seeded.get("/api/v1/patients", headers=h).json()}
    hp = login(seeded, "parent", pts["Demo B"])
    v = seeded.get(f"/api/v1/patients/{pts['Demo B']}/parent", headers=hp)
    assert v.status_code == 200
    j = v.json()
    assert j["messages"] and all(not BANNED.search(m) for m in j["messages"])
    assert j["display_name"] == "Demo B"                                 # the doctor's scenario label is cut
    assert "today" in j["messages"][0]                                   # Urgent template first
    assert [x["checks"] for x in j["visits"]][-1] == ["heart-rate tracing"]
    assert not any(k in j for k in ("alerts", "results", "reason"))
    assert seeded.get(f"/api/v1/patients/{pts['Demo A']}/parent", headers=hp).status_code == 403
    assert seeded.get(f"/api/v1/patients/{pts['Demo A']}/parent", headers=h).json()["messages"] == []
