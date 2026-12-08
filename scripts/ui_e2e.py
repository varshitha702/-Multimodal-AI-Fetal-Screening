"""End-to-end UI check + screenshots (frontend on :3000, backend on :8000 must be running).

    python scripts/ui_e2e.py

Drives the installed Google Chrome with Playwright through the real heart-first UI (Overview, Ultrasound, Heart
rate, Health summary, Evidence) and the real models, asserts the key behaviour, and writes screenshots to
docs/screenshots/ui_*.png and docs/screenshots/swagger_docs.png. Navigation between workspace pages uses the in-app
links, so the shared analysis session (ultrasound -> CTG -> summary) is exercised the way a user would.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
WEB = "http://localhost:3000"
API = "http://localhost:8000"
TRAIN_DIR = ROOT / "data" / "raw" / "HC18" / "training_set"
REJECT_IMAGE = "006_HC.png"  # HC18 TEST split, reference HC 67.84 mm; early gestation -> routed to re-acquire
GA_DEMO_IMAGE = "544_HC.png"  # HC18 TEST split, reference HC 171.4 mm
LOW_RELIABILITY_IMAGE = "794_HC.png"  # HC18 TEST split; routed to head, TTA flags it (HC SD 14 mm)


def nav(page: Page, label: str) -> None:
    """Client-side navigation through the header (keeps the in-memory session)."""
    page.get_by_role("navigation", name="Main").get_by_role("link", name=re.compile(rf"{label}$")).click()


def demo(page: Page, note: str) -> None:
    """Load one of the bundled dataset images with the 'Try a dataset image' buttons."""
    page.get_by_test_id("demo-images").get_by_role("button", name=re.compile(note)).click()


def main() -> int:
    split = pd.read_csv(ROOT / "data" / "splits" / "hc18_split.csv").set_index("filename")
    for f in (REJECT_IMAGE, GA_DEMO_IMAGE, LOW_RELIABILITY_IMAGE):
        assert split.loc[f, "split"] == "test", f
    ref_hc = float(split.loc[REJECT_IMAGE, "head circumference (mm)"])
    focus = pd.read_csv(ROOT / "data" / "splits" / "focus_split.csv").set_index("image")
    ref_ctr_008 = float(focus.loc["testing/images/008.png", "ctr"])
    tmp = ROOT / "outputs" / "e2e_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    corrupt = tmp / "corrupted_scan.png"
    corrupt.write_bytes((TRAIN_DIR / REJECT_IMAGE).read_bytes()[:4000])
    SHOTS.mkdir(parents=True, exist_ok=True)
    checks: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        # 1. Landing page, heart first
        page.goto(WEB)
        expect(page.get_by_test_id("hero-scan")).to_contain_text("four-chamber view")
        expect(page.get_by_text("Fetal Heart & Health Screening · research prototype")).to_be_visible()
        expect(page.get_by_text("not a medical device").first).to_be_visible()
        expect(page.get_by_test_id("api-status")).to_have_text(re.compile("Model ready"), timeout=15000)
        expect(page.get_by_test_id("pipeline")).to_contain_text("Route")
        page.wait_for_timeout(5500)  # let the hero replay reach its finished state
        page.screenshot(path=SHOTS / "ui_landing.png")
        page.screenshot(path=SHOTS / "ui_landing_full.png", full_page=True)
        checks.append("landing: heart-first rebrand, four-chamber hero replay, pipeline, disclaimer, 'Model ready'")

        # 2. Ultrasound workstation: empty state, dataset samples
        page.get_by_role("link", name="Open the workstation").click()
        expect(page.get_by_test_id("empty-state")).to_be_visible()
        expect(page.get_by_test_id("demo-images").get_by_role("button")).to_have_count(5)
        page.screenshot(path=SHOTS / "ui_upload_empty.png")
        checks.append("ultrasound workstation: empty state, Detect/Heart/Head choice, 5 dataset sample images")

        # 3. Heart: FOCUS test 008 -> routed to heart, CTR +- SD, reference note
        demo(page, "FOCUS test 008")
        page.get_by_role("button", name="Analyse image").click()
        badge = page.get_by_test_id("route-badge")
        expect(badge).to_have_attribute("data-route", "heart", timeout=60000)
        ctr_txt = page.get_by_test_id("metric-cardiothoracic-ratio").inner_text()
        ctr = float(re.search(r"[\d.]+", ctr_txt).group())
        assert "±" in ctr_txt and abs(ctr - ref_ctr_008) < 0.05, (ctr_txt, ref_ctr_008)
        expect(page.get_by_test_id("reference-note")).to_contain_text("ASE 2023")
        expect(page.get_by_test_id("metric-reliability")).to_have_text("OK")
        expect(page.get_by_test_id("stage-rail").locator("li").first).to_have_attribute("data-state", "done")
        page.screenshot(path=SHOTS / "ui_heart_result.png", full_page=True)
        badge.screenshot(path=SHOTS / "ui_route_heart.png")
        checks.append(f"FOCUS test 008: routed to HEART, CTR {ctr_txt.strip()} vs reference {ref_ctr_008:.3f}, "
                      "reliability OK, reference note cites ASE 2023 (area ratio < 0.34)")

        # 4. Heart uncertainty map
        page.get_by_role("button", name="Uncertainty map").click()
        expect(page.get_by_alt_text(re.compile("Uncertainty map"))).to_be_visible()
        page.screenshot(path=SHOTS / "ui_heart_uncertainty.png")
        checks.append("heart viewport switches to the TTA uncertainty map")

        # 5. Printable report (heart first)
        page.emulate_media(media="print")
        report = page.get_by_test_id("print-report")
        expect(report).to_contain_text("Heart ultrasound")
        expect(report).to_contain_text("Cardiothoracic ratio")
        page.screenshot(path=SHOTS / "ui_report_print.png", full_page=True)
        page.pdf(path=str(SHOTS / "ui_report_example.pdf"), format="A4", print_background=True)
        page.emulate_media(media="screen")
        checks.append("print report for the heart result renders (screenshot + PDF)")

        # 6. Theme
        expect(page.locator("html")).not_to_have_class(re.compile("dark"))
        page.get_by_role("button", name="Toggle light/dark theme").click()
        expect(page.locator("html")).to_have_class(re.compile("dark"))
        page.screenshot(path=SHOTS / "ui_results_dark.png", full_page=True)
        page.get_by_role("button", name="Toggle light/dark theme").click()
        expect(page.locator("html")).not_to_have_class(re.compile("dark"))
        checks.append("light chart-paper theme by default; dark (night shift) toggles and back")

        # 7. Hardest heart case: FOCUS test 044 -> low reliability flag
        demo(page, "FOCUS test 044")
        page.get_by_role("button", name="Analyse image").click()
        expect(page.get_by_test_id("metric-reliability")).to_have_text("Low: re-scan", timeout=60000)
        expect(page.get_by_label("Findings").get_by_text("Low reliability, re-scan recommended")).to_be_visible()
        page.screenshot(path=SHOTS / "ui_heart_low_reliability.png", full_page=True)
        checks.append("FOCUS test 044 (worst test case): heart route, 'Low: re-scan' flag shown")

        # 8. Head image that fails the trans-thalamic gate -> re-acquire; explicit head choice measures anyway
        page.get_by_role("button", name="Remove image").click()
        page.get_by_test_id("file-input").set_input_files(TRAIN_DIR / REJECT_IMAGE)
        expect(page.get_by_text("HC18 auto-filled")).to_be_visible()
        page.get_by_role("button", name="Analyse image").click()
        expect(badge).to_have_attribute("data-route", "rejected", timeout=60000)
        expect(page.get_by_test_id("rejected")).to_contain_text("Please re-acquire")
        page.screenshot(path=SHOTS / "ui_route_reacquire.png", full_page=True)
        page.get_by_test_id("choose-head").click()
        expect(badge).to_have_attribute("data-route", "head", timeout=60000)
        expect(badge).to_contain_text("your choice")
        hc = float(re.search(r"[\d.]+", page.get_by_test_id("metric-head-circumference").inner_text()).group())
        assert abs(hc - ref_hc) < 5, (hc, ref_hc)
        expect(page.get_by_test_id("plane-check")).to_contain_text("Measured anyway")
        checks.append(f"{REJECT_IMAGE}: routed to RE-ACQUIRE; 'Analyse as head' measures HC {hc} mm "
                      f"(reference {ref_hc} mm) with the plane warning kept")

        # 9-10. Errors: corrupted file -> API 400; wrong type rejected in the browser
        page.get_by_role("button", name="Remove image").click()
        page.get_by_test_id("file-input").set_input_files(corrupt)
        page.get_by_role("button", name="Analyse image").click()
        expect(page.get_by_text("Could not analyse the image")).to_be_visible(timeout=15000)
        expect(page.get_by_text("not a valid image or is corrupted")).to_be_visible()
        page.screenshot(path=SHOTS / "ui_error_corrupted.png")
        checks.append("corrupted upload shows the API's 400 message")
        page.get_by_role("button", name="Remove image").click()
        txt = tmp / "notes.txt"
        txt.write_text("not an image")
        page.get_by_test_id("file-input").set_input_files(txt)
        expect(page.get_by_text("is not a PNG or JPEG image")).to_be_visible()
        checks.append("wrong file type rejected in the browser")

        # 11. Evidence: Heart (default), Routing, Head, Plane gate, CTG
        nav(page, "Evidence")
        expect(page.get_by_test_id("heart-info")).to_be_visible(timeout=15000)
        expect(page.get_by_test_id("metric-dice-heart")).to_have_text(re.compile(r"0\.9"), timeout=15000)
        page.screenshot(path=SHOTS / "ui_evidence.png", full_page=True)
        page.get_by_role("tab", name=re.compile("Routing")).click()
        expect(page.get_by_test_id("routing-info")).to_be_visible()
        expect(page.get_by_test_id("metric-heart-threshold")).to_have_text(re.compile(r"0\.9"))
        page.screenshot(path=SHOTS / "ui_evidence_routing.png", full_page=True)
        page.get_by_role("tab", name=re.compile("Head")).click()
        expect(page.get_by_test_id("metric-test-dice")).to_have_text(re.compile(r"0\.9"))
        page.get_by_role("tab", name=re.compile("Plane gate")).click()
        expect(page.get_by_test_id("metric-plane-accuracy")).to_have_text(re.compile("%"))
        page.get_by_role("tab", name=re.compile("CTG")).click()
        expect(page.get_by_test_id("ctg-info")).to_be_visible()
        checks.append("evidence locker: live heart, routing, head, plane-gate and CTG metrics with figures")

        # 12. Mobile layout
        mobile = browser.new_context(viewport={"width": 390, "height": 844})
        mpage = mobile.new_page()
        mpage.goto(WEB)
        assert not mpage.evaluate("document.documentElement.scrollWidth > window.innerWidth"), "landing overflows"
        mpage.screenshot(path=SHOTS / "ui_mobile_landing.png")
        mpage.goto(f"{WEB}/scan")
        demo(mpage, "FOCUS test 008")
        mpage.get_by_role("button", name="Analyse image").click()
        expect(mpage.get_by_test_id("heart-results")).to_be_visible(timeout=60000)
        assert not mpage.evaluate("document.documentElement.scrollWidth > window.innerWidth"), "scan overflows"
        mpage.screenshot(path=SHOTS / "ui_mobile.png", full_page=True)
        checks.append("mobile (390 px): landing and heart results render, no horizontal scroll")

        # 13-16. Head as one part: GA validation, PASS + centile, HC +- SD, uncertainty map
        gpage = ctx.new_page()
        gpage.on("pageerror", lambda e: errors.append(str(e)))
        gpage.goto(f"{WEB}/scan")
        gpage.locator("#ga-weeks").fill("12")
        gpage.get_by_test_id("file-input").set_input_files(TRAIN_DIR / GA_DEMO_IMAGE)
        expect(gpage.get_by_text("Enter whole weeks and 0–6 days")).to_be_visible()
        expect(gpage.get_by_role("button", name="Analyse image")).to_be_disabled()
        checks.append("GA outside 14-40 weeks rejected in the form (button disabled)")
        gpage.locator("#ga-weeks").fill("20")
        gpage.locator("#ga-days").fill("0")
        gpage.get_by_role("button", name="Analyse image").click()
        expect(gpage.get_by_test_id("route-badge")).to_have_attribute("data-route", "head", timeout=60000)
        expect(gpage.get_by_test_id("growth-panel")).to_be_visible(timeout=60000)
        expect(gpage.get_by_test_id("centile-chart").locator("svg path").first).to_be_visible(timeout=15000)
        centile = gpage.get_by_test_id("metric-centile").inner_text()
        expect(gpage.get_by_test_id("plane-check")).to_have_attribute("data-status", "pass")
        gpage.get_by_test_id("plane-check").screenshot(path=SHOTS / "ui_plane_check_pass.png")
        gpage.screenshot(path=SHOTS / "ui_results_centile.png", full_page=True)
        checks.append(f"{GA_DEMO_IMAGE} with GA 20+0: routed to HEAD, plane check PASS, centile {centile} and chart")
        hc_pm = gpage.get_by_test_id("metric-head-circumference").inner_text()
        assert "±" in hc_pm, hc_pm
        expect(gpage.get_by_test_id("metric-reliability")).to_have_text("OK")
        checks.append(f"{GA_DEMO_IMAGE}: HC shown as HC ± TTA SD ({hc_pm.strip()}), reliability OK")
        gpage.get_by_role("button", name="Uncertainty map").click()
        expect(gpage.get_by_alt_text(re.compile("Uncertainty map"))).to_be_visible()
        gpage.screenshot(path=SHOTS / "ui_uncertainty_map.png")
        checks.append("head viewport switches to the TTA uncertainty map")

        # 17-20. Fetal health summary and CTG through the shared session
        nav(gpage, "Health summary")
        summary = gpage.get_by_test_id("screening-summary")
        expect(summary).to_have_attribute("data-level", "Routine", timeout=15000)
        expect(summary).to_contain_text("Fetal heart rate (no CTG submitted)")
        expect(summary).to_contain_text("Heart ultrasound (no four-chamber image analysed)")
        checks.append("summary from a head image alone: Routine; heart rate and heart ultrasound listed as "
                      "not assessed")
        nav(gpage, "Heart rate")
        ctg = gpage.get_by_test_id("ctg-panel")
        expect(gpage.get_by_test_id("ctg-explainer")).to_contain_text("One recording gives one verdict")
        samples = gpage.get_by_test_id("ctg-samples").get_by_role("button")
        expect(samples).to_have_count(6)
        assert not any(w in " ".join(samples.all_inner_texts()) for w in ("Normal", "Suspect", "Pathological"))
        samples.get_by_text("Sample B", exact=True).click()
        expect(gpage.get_by_test_id("ctg-expert-check")).to_have_count(0)  # label hidden until classified
        ctg.get_by_role("button", name="Classify CTG").click()
        expect(gpage.get_by_test_id("ctg-result")).to_contain_text("NORMAL", timeout=15000)
        expect(gpage.get_by_test_id("ctg-expert-check")).to_contain_text("doctors said Normal")
        nav(gpage, "Health summary")
        expect(summary).to_have_attribute("data-level", "Routine", timeout=15000)
        expect(summary).not_to_contain_text("no CTG submitted")
        checks.append("CTG page: one-recording explainer, 6 neutral samples (no labels on the buttons); Sample B -> "
                      "NORMAL, doctors' label revealed only after classifying; summary Routine, heart rate assessed")
        nav(gpage, "Heart rate")
        gpage.get_by_test_id("ctg-samples").get_by_text("Sample C", exact=True).click()
        ctg.get_by_role("button", name="Classify CTG").click()
        result = gpage.get_by_test_id("ctg-result")
        expect(result).to_contain_text("PATHOLOGICAL", timeout=15000)
        expect(gpage.get_by_test_id("ctg-expert-check")).to_contain_text("doctors said Pathological")
        expect(gpage.get_by_test_id("shap-chart")).to_be_visible()
        gpage.wait_for_timeout(900)
        result.screenshot(path=SHOTS / "ui_ctg_result.png")
        gpage.screenshot(path=SHOTS / "ui_ctg_page.png", full_page=True)
        nav(gpage, "Health summary")
        expect(summary).to_have_attribute("data-level", "Urgent review", timeout=15000)
        expect(summary).to_contain_text("R1")
        expect(gpage.get_by_text("different patients").first).to_be_visible()
        expect(gpage.get_by_test_id("rule-ladder").locator("li[data-fired=true]").first).to_contain_text("R1")
        expect(gpage.get_by_test_id("session-tray")).to_contain_text("Urgent review")
        summary.screenshot(path=SHOTS / "ui_screening_summary_urgent.png")
        nav(gpage, "Ultrasound")
        gpage.emulate_media(media="print")
        expect(gpage.get_by_test_id("print-summary")).to_contain_text("Urgent review")
        gpage.emulate_media(media="screen")
        checks.append("Sample C -> PATHOLOGICAL (doctors agree) -> summary Urgent review (R1 lit, session tray, "
                      "printed report)")
        nav(gpage, "Heart rate")
        gpage.locator("#ctg-LB").fill("400")
        expect(ctg.get_by_text("Missing or out-of-range: LB")).to_be_visible()
        expect(ctg.get_by_role("button", name="Classify CTG")).to_be_disabled()
        checks.append("out-of-range CTG input (LB 400 bpm) rejected in the form")

        # 21. Heart-first summary: heart image + normal CTG in a fresh session
        hpage = ctx.new_page()
        hpage.on("pageerror", lambda e: errors.append(str(e)))
        hpage.goto(f"{WEB}/scan")
        demo(hpage, "FOCUS test 008")
        hpage.get_by_role("button", name="Analyse image").click()
        expect(hpage.get_by_test_id("heart-results")).to_be_visible(timeout=60000)
        nav(hpage, "Heart rate")
        hctg = hpage.get_by_test_id("ctg-panel")
        hpage.get_by_test_id("ctg-samples").get_by_text("Sample B", exact=True).click()
        hctg.get_by_role("button", name="Classify CTG").click()
        expect(hpage.get_by_test_id("ctg-result")).to_contain_text("NORMAL", timeout=15000)
        nav(hpage, "Health summary")
        hsum = hpage.get_by_test_id("screening-summary")
        expect(hsum).to_have_attribute("data-level", "Routine", timeout=15000)
        board = hpage.get_by_test_id("section-board")
        expect(board).to_contain_text(re.compile(r"Heart ultrasound \(CTR\)\s*0\.4"))
        labels = board.locator("p.readout").all_inner_texts()
        assert [x.strip().upper() for x in labels[:1]] == ["HEART"], labels
        expect(hsum).to_contain_text("HC centile")
        hpage.screenshot(path=SHOTS / "ui_health_summary_heart.png", full_page=True)
        hsum.screenshot(path=SHOTS / "ui_health_summary_heart_verdict.png")
        checks.append("heart image + Normal CTG: Fetal health summary Routine, Heart section first with the CTR, "
                      "HC centile listed as not assessed")

        # 22. Low-reliability head case
        upage = ctx.new_page()
        upage.on("pageerror", lambda e: errors.append(str(e)))
        upage.goto(f"{WEB}/scan")
        demo(upage, "HC18 794")
        expect(upage.get_by_text("HC18 auto-filled")).to_be_visible()
        upage.get_by_role("button", name="Analyse image").click()
        expect(upage.get_by_test_id("metric-reliability")).to_have_text("Low: re-scan", timeout=60000)
        upage.screenshot(path=SHOTS / "ui_low_reliability.png", full_page=True)
        checks.append(f"{LOW_RELIABILITY_IMAGE}: head route, 'Low: re-scan' reliability shown")

        # 23. Femur -> re-acquire; forcing heart reports no ratio instead of inventing one
        fpage = ctx.new_page()
        fpage.on("pageerror", lambda e: errors.append(str(e)))
        fpage.goto(f"{WEB}/scan")
        demo(fpage, "re-acquire")
        fpage.get_by_role("button", name="Analyse image").click()
        fbadge = fpage.get_by_test_id("route-badge")
        expect(fbadge).to_have_attribute("data-route", "rejected", timeout=60000)
        expect(fbadge).to_contain_text("fetal femur")
        fpage.screenshot(path=SHOTS / "ui_plane_check_warn.png", full_page=True)
        fpage.get_by_test_id("choose-heart").click()
        expect(fbadge).to_have_attribute("data-route", "heart", timeout=60000)
        expect(fpage.get_by_test_id("metric-cardiothoracic-ratio")).to_have_text("—")
        checks.append("femur image: routed to RE-ACQUIRE ('fetal femur'); forced heart analysis reports no CTR")

        # 24. Swagger docs list the heart-first endpoints
        page.goto(f"{API}/docs")
        # Swagger UI loads its JavaScript from a CDN, which can be slow
        expect(page.get_by_text("/api/v1/analyze").first).to_be_visible(timeout=60000)
        expect(page.get_by_text("/api/v1/heart/predict").first).to_be_visible()
        page.screenshot(path=SHOTS / "swagger_docs.png", full_page=True)
        checks.append("Swagger UI lists /analyze, /heart/predict and the other endpoints")

        assert not errors, f"page errors: {errors}"
        browser.close()

    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    for i, c in enumerate(checks, 1):
        print(f"E{i:02d} PASS  {c}")
    print(f"{len(checks)} UI checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
