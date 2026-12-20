"""Capture README screenshots of the running Streamlit app with Playwright.

Usage:
    streamlit run app/streamlit_app.py --server.headless true &
    python scripts/take_screenshots.py [--url http://localhost:8501] [--chrome /usr/bin/google-chrome]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--chrome", default=None, help="path to a Chrome binary (optional)")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome) if args.chrome else pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
        page.goto(args.url, wait_until="networkidle")
        page.get_by_text("Flagged for review").wait_for(timeout=120_000)
        page.wait_for_timeout(4000)
        page.screenshot(path=OUT / "dashboard.png", full_page=False)

        def open_tab(name: str, wait_text: str, file: str, extra=None):
            page.get_by_role("tab", name=name).click()
            page.get_by_text(wait_text).first.wait_for(timeout=60_000)
            if extra:
                extra()
            page.wait_for_timeout(3000)
            page.screenshot(path=OUT / file, full_page=False)

        def scroll_to_details():
            page.get_by_text("Reason codes").first.scroll_into_view_if_needed()

        open_tab("🔎 Investigate", "invoices match", "investigate.png", scroll_to_details)

        def score_form():
            qty = page.get_by_label("Quantity")
            qty.fill("5000")
            qty.press("Tab")
            page.get_by_text("Appears in buyer's GSTR-2B").click()
            page.wait_for_timeout(500)
            page.get_by_role("button", name="Score invoice").click()
            page.get_by_text("Risk score").first.wait_for(timeout=120_000)
            page.wait_for_timeout(2000)
            page.get_by_text("Decision").first.scroll_into_view_if_needed()

        open_tab("🧮 Check an invoice", "Score invoice", "check_invoice.png", score_form)
        sample = Path(__file__).resolve().parents[1] / "data" / "sample_upload_jan2026.csv"

        def upload_sample():
            page.locator("input[type=file]").set_input_files(str(sample))
            page.get_by_text("Download scored CSV").wait_for(timeout=120_000)

        open_tab("📤 Batch upload", "Upload a CSV", "batch_upload.png", upload_sample)
        open_tab("🪪 GSTIN validator", "mod-36", "gstin_validator.png")
        open_tab("📈 Model performance", "Temporal split", "model_performance.png")
        browser.close()
    print(f"Saved screenshots to {OUT}")


if __name__ == "__main__":
    main()
