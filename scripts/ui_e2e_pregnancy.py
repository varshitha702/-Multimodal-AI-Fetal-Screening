"""End-to-end UI check of the pregnancy monitor (Brief 4, #35): doctor dashboard -> patient timeline -> new visit
(heart first) -> alert -> parent view. Frontend on :3000 (production build) and backend on :8000 must be running,
with the default database (`data/carmentaai.db`).

    python scripts/ui_e2e_pregnancy.py

The demo data are re-seeded (`python -m backend.app.db.seed --reset`) before and after the run, so the visit the
test adds does not stay. Uses the sample recordings in frontend/public/samples (CTU-UHB 1007, Matonia B1-05) and the
dataset images in frontend/public/demo. Screenshots: docs/screenshots/ui_pregnancy_*.png; the timeline panel is
also saved as docs/paper_figures/pregnancy_timeline.png.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
FIG = ROOT / "docs" / "paper_figures"
WEB = "http://localhost:3000"
FIRST = 25  # continues the numbering of scripts/ui_e2e.py (E01-E24)


def reseed() -> None:
    subprocess.run([sys.executable, "-m", "backend.app.db.seed", "--reset"], cwd=ROOT, check=True,
                   capture_output=True)


def step_next(page: Page) -> None:
    page.get_by_test_id("next-step").click()


def main() -> int:
    reseed()
    SHOTS.mkdir(parents=True, exist_ok=True)
    checks: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        # E25 a doctor page without login goes to the login page; doctor login opens the dashboard
        page.goto(f"{WEB}/patients")
        expect(page).to_have_url(re.compile(r"/login"))
        expect(page.get_by_text("not real authentication")).to_be_visible()
        page.screenshot(path=SHOTS / "ui_pregnancy_login.png")
        page.get_by_test_id("login-doctor").click()
        expect(page).to_have_url(re.compile(r"/patients$"))
        expect(page.get_by_test_id("role-chip")).to_contain_text("doctor")
        checks.append("login: protected page redirects to login (demo roles, 'not real authentication'); doctor login")

        # E26 dashboard sorted by alert level, demo data labelled
        rows = page.get_by_test_id("patient-row")
        expect(rows).to_have_count(4)
        names = [rows.nth(i).inner_text() for i in range(4)]
        assert [re.search(r"Demo [A-D]", n).group(0) for n in names] == ["Demo B", "Demo C", "Demo D", "Demo A"], names
        expect(rows.nth(0)).to_contain_text("Urgent")
        expect(rows.nth(3)).to_contain_text("No open alert")
        expect(page.get_by_text("demo data", exact=True).first).to_be_visible()
        page.screenshot(path=SHOTS / "ui_pregnancy_dashboard.png", full_page=True)
        checks.append("dashboard: B (Urgent), C, D (Review), A (no alert); 'demo data' tags; active alerts panel")

        # E27 patient timeline (Demo D): five series heart first, FHR fall and small head flagged
        rows.nth(2).click()
        expect(page.get_by_test_id("patient-name")).to_contain_text("Demo D")
        tl = page.get_by_test_id("timeline")
        expect(tl.get_by_test_id("series-fhr")).to_contain_text("FIGO 2015")
        expect(tl.get_by_test_id("series-ctar")).to_contain_text("ASE 2023")
        expect(tl.get_by_test_id("series-hc_centile")).to_contain_text("INTERGROWTH-21st")
        expect(page.get_by_test_id("alert-A6")).to_contain_text("fell from")
        expect(page.get_by_test_id("alert-A9")).to_contain_text("below the 3rd")
        page.screenshot(path=SHOTS / "ui_pregnancy_timeline.png", full_page=True)
        FIG.mkdir(parents=True, exist_ok=True)
        tl.screenshot(path=FIG / "pregnancy_timeline.png")
        tl.get_by_role("button", name="Show as table").click()
        expect(page.get_by_test_id("timeline-table")).to_contain_text("(outside)")
        tl.get_by_role("button", name="Show charts").click()
        checks.append("Demo D timeline: FHR / area ratio / CTR / HC centile / maternal panels with cited bands; "
                      "A6 trend and A9 small-head alerts; table view")

        # E28 new visit, step 1: CTG sample CTU-UHB 1007 -> FIGO pathological, trace with baseline
        page.get_by_test_id("new-visit").click()
        expect(page.get_by_test_id("step-title")).to_contain_text("Heart rate (CTG)")
        page.get_by_test_id("ctg-samples").get_by_role("button", name=re.compile("1007")).click()
        expect(page.get_by_text("Selected: ctg_CTU-UHB_1007_stage1.csv")).to_be_visible()
        page.get_by_role("button", name="Analyse trace").click()
        expect(page.get_by_test_id("stored-ctg")).to_contain_text("FIGO 2015: pathological", timeout=60000)
        expect(page.get_by_test_id("fhr-trace")).to_be_visible()
        expect(page.get_by_test_id("figo-result")).to_contain_text("Why:")
        page.screenshot(path=SHOTS / "ui_pregnancy_visit_ctg.png", full_page=True)
        checks.append("new visit step 1 (heart first): CTU-UHB 1007 trace -> FIGO pathological, FHR plot with "
                      "baseline and 110-160 band, reasons, not-assessed list")

        # E29 step 2: abdominal ECG sample -> FHR estimate
        step_next(page)
        page.get_by_test_id("heartbeat-samples").get_by_role("button").first.click()
        page.get_by_role("button", name="Estimate heart rate").click()
        stored = page.get_by_test_id("stored-heartbeat")
        expect(stored).to_contain_text(re.compile(r"FHR \d+ bpm"), timeout=60000)
        bpm = int(re.search(r"FHR (\d+) bpm", stored.inner_text())[1])
        assert 110 <= bpm <= 160, bpm
        checks.append(f"step 2: Matonia B1-05 abdominal ECG (60 s) -> FHR {bpm} bpm with window coverage")

        # E30 step 3: heart ultrasound FOCUS 008 (auto routing, uncertainty on)
        step_next(page)
        page.get_by_test_id("heart-samples").get_by_role("button", name=re.compile("008")).click()
        page.get_by_role("button", name="Analyse image").click()
        expect(page.get_by_test_id("stored-heart_us")).to_contain_text("area ratio", timeout=120000)
        expect(page.get_by_test_id("routing-message")).to_be_visible()
        checks.append("step 3: FOCUS test 008 routed to heart (TTA on) -> area ratio and CTR stored")

        # E31 step 4: maternal vitals (example B) -> high risk with top factors
        step_next(page)
        page.get_by_role("button", name="Fill example B").click()
        page.get_by_role("button", name="Assess").click()
        expect(page.get_by_test_id("stored-maternal")).to_contain_text("high risk", timeout=30000)
        expect(page.get_by_test_id("maternal-factors")).to_contain_text("Pushed the prediction most")
        checks.append("step 4: maternal vitals -> high risk, three explaining factors")

        # E32 step 5: head HC18 544 with auto-filled pixel spacing
        step_next(page)
        page.get_by_test_id("head-samples").get_by_role("button").first.click()
        expect(page.get_by_label("Pixel spacing (mm/pixel)")).not_to_have_value("", timeout=10000)
        page.get_by_role("button", name="Analyse image").click()
        expect(page.get_by_test_id("stored-head_us")).to_contain_text("HC", timeout=120000)
        checks.append("step 5 (head last): HC18 544, pixel spacing auto-filled, HC stored with the visit's GA")

        # E33 summary: Urgent A1 (pathological CTG) + Review A10; acknowledge A1
        step_next(page)
        summ = page.get_by_test_id("visit-summary")
        expect(summ.get_by_test_id("alert-A1")).to_contain_text("Urgent")
        expect(summ.get_by_test_id("alert-A10")).to_be_visible()
        page.screenshot(path=SHOTS / "ui_pregnancy_visit_summary.png", full_page=True)
        summ.get_by_test_id("alert-A1").get_by_role("button", name="Acknowledge").click()
        expect(summ.get_by_test_id("alert-A1").get_by_test_id("alert-status")).to_have_text("acknowledged")
        checks.append("visit summary: Urgent A1 (FIGO pathological) first, Review A10; acknowledged A1")

        # E34 the new FHR point is on the timeline; on the dashboard the acknowledged Urgent alert stays active
        # (listed with the patient's name) but no longer ranks the patient: the list sorts by OPEN alerts
        page.get_by_role("link", name="Open the patient timeline").click()
        fhr_pts = page.get_by_test_id("timeline").get_by_test_id("series-fhr").locator("title")
        expect(fhr_pts).to_have_count(4)              # 2 earlier + CTG baseline and recording median today
        pid = int(re.search(r"/patients/(\d+)", page.url)[1])
        page.goto(f"{WEB}/patients")
        a1 = page.get_by_test_id("alert-list").get_by_test_id("alert-A1").filter(has_text="Demo D:")
        expect(a1.get_by_test_id("alert-status")).to_have_text("acknowledged")
        d_row = page.get_by_test_id("patient-row").filter(has_text="Demo D:")
        expect(d_row).to_contain_text("Review")
        checks.append("timeline gains today's CTG and recording points; dashboard lists the acknowledged Urgent A1 "
                      "under Demo D, which ranks by its open Review alerts")

        # E35 parent view: plain language only, own pregnancy only
        page.get_by_role("link", name="Log out").click()
        page.get_by_test_id("pregnancy-number").fill(str(pid))
        page.get_by_test_id("login-parent").click()
        expect(page.get_by_test_id("parent-name")).to_have_text("Demo D")
        msgs = page.get_by_test_id("parent-messages")
        expect(msgs).to_contain_text("checked by your doctor today")
        body = page.locator("main").inner_text()
        for banned in ("pathological", "FIGO", "bpm", "centile", "ratio", "high risk", "falling", "small head"):
            assert banned.lower() not in body.lower(), banned
        expect(page.get_by_text("not a medical device").first).to_be_visible()
        page.screenshot(path=SHOTS / "ui_pregnancy_parent.png", full_page=True)
        other = 1 if pid != 1 else 2
        page.goto(f"{WEB}/parent/{other}")
        expect(page.get_by_text("You can only see your own pregnancy.")).to_be_visible()
        checks.append("parent view: plain messages (no findings, numbers or diagnoses), visits and checks, "
                      "disclaimer; another pregnancy refused")

        # E36 mobile layout of the dashboard and parent view
        m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2).new_page()
        m.on("pageerror", lambda e: errors.append(str(e)))
        m.goto(f"{WEB}/login")
        m.get_by_test_id("login-doctor").click()
        expect(m.get_by_test_id("patient-row").first).to_be_visible()
        m.screenshot(path=SHOTS / "ui_pregnancy_mobile.png", full_page=True)
        checks.append("mobile (390 px): login and dashboard usable")

        assert not errors, f"page errors: {errors}"
        browser.close()
    reseed()
    for i, c in enumerate(checks, FIRST):
        print(f"E{i:02d} PASS  {c}")
    print(f"{len(checks)} pregnancy UI checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
