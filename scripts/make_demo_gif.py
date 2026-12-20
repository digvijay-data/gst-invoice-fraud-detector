"""Record a short demo GIF of the running Streamlit app (one frame per screen).

Usage:
    streamlit run app/streamlit_app.py --server.headless true &
    python scripts/make_demo_gif.py [--url http://localhost:8501] [--chrome /usr/bin/google-chrome]
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo.gif"
WIDTH = 1100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--chrome", default=None)
    args = p.parse_args()
    frames: list[Image.Image] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome) if args.chrome else pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})

        def snap(wait=2500):
            page.wait_for_timeout(wait)
            img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            frames.append(img.resize((WIDTH, int(img.height * WIDTH / img.width)), Image.LANCZOS))

        page.goto(args.url, wait_until="networkidle")
        page.get_by_text("Flagged for review").wait_for(timeout=120_000)
        snap(4000)
        page.mouse.wheel(0, 700)
        snap()
        page.mouse.wheel(0, -2000)

        page.get_by_role("tab", name="🔎 Investigate").click()
        page.get_by_text("invoices match").wait_for()
        snap()
        page.get_by_text("Reason codes").first.scroll_into_view_if_needed()
        snap()
        page.mouse.wheel(0, -3000)

        page.get_by_role("tab", name="🧮 Check an invoice").click()
        page.get_by_role("button", name="Score invoice").wait_for()
        qty = page.get_by_label("Quantity")
        qty.fill("5000")
        qty.press("Tab")
        page.get_by_text("Appears in buyer's GSTR-2B").click()
        snap(1500)
        page.get_by_role("button", name="Score invoice").click()
        page.get_by_text("Decision").first.wait_for(timeout=120_000)
        page.get_by_text("Decision").first.scroll_into_view_if_needed()
        snap()
        page.mouse.wheel(0, -3000)

        page.get_by_role("tab", name="📤 Batch upload").click()
        page.locator("input[type=file]").set_input_files(str(ROOT / "data" / "sample_upload_jan2026.csv"))
        page.get_by_text("Download scored CSV").wait_for(timeout=120_000)
        snap()

        page.get_by_role("tab", name="🪪 GSTIN validator").click()
        snap()
        page.get_by_role("tab", name="📈 Model performance").click()
        page.get_by_text("Temporal split").wait_for()
        snap(3500)
        browser.close()

    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [2600] * len(pal)
    durations[0] = 3500
    pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(pal)} frames)")


if __name__ == "__main__":
    main()
