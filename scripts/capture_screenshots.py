"""
Capture full-page screenshots of every tab of the RoadScan AI dashboard for the README.

Usage (from project root, with the app already running):
    streamlit run app/streamlit_app.py --server.headless true &
    pip install playwright && python -m playwright install chromium
    python scripts/capture_screenshots.py

Not part of the data/model pipeline and not added to requirements.txt - only needed to
regenerate the screenshots in images/app/.
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "app"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501"
POTHOLE_PHOTO = ROOT / "samples" / "images" / "road_01_China_MotorBike_China_MotorBike_000692.jpg"


def wait_settled(page, text, timeout=90_000, extra=2.0):
    """Wait for the Streamlit 'running' spinner to clear and a known piece of text to appear,
    then wait a little longer for plots/images to finish drawing."""
    page.wait_for_selector(f"text={text}", timeout=timeout)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="hidden", timeout=timeout)
    time.sleep(extra)


def shoot(page, name):
    """Streamlit scrolls inside an inner container, not <body>, so Playwright's
    full_page screenshot misses content above/below the viewport. Instead: find the
    scrolling container, resize the viewport to its full height, then shoot it flat."""
    height = page.evaluate("""
        () => {
            const el = document.querySelector('[data-testid="stMain"]') || document.body;
            el.scrollTop = 0;
            return Math.max(el.scrollHeight, document.body.scrollHeight);
        }
    """)
    page.set_viewport_size({"width": 1440, "height": min(max(height + 40, 1000), 20000)})
    time.sleep(0.5)
    path = OUT / name
    page.screenshot(path=str(path))
    print("saved", path)
    check_not_blank(path)
    page.set_viewport_size({"width": 1440, "height": 1000})


def check_not_blank(path):
    im = np.array(Image.open(path).convert("L"))
    std = im.std()
    if std < 5:
        raise RuntimeError(f"{path.name} looks blank (pixel std={std:.2f}) - retake it")
    print(f"  ok (pixel std={std:.2f})")


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(URL)

        # ---- Tab 1: Live Detector, default test-image demo (with ground-truth comparison) ----
        wait_settled(page, "ROAD HEALTH SCORE", timeout=120_000)  # first load also loads the model
        shoot(page, "01_live_detector_test_image.png")

        # ---- Tab 1: Live Detector, a real photo uploaded by the user ----
        page.get_by_text("Upload your own photo", exact=False).click()
        page.set_input_files('input[type="file"]', str(POTHOLE_PHOTO))
        wait_settled(page, "What the model found")
        shoot(page, "02_live_detector_upload.png")

        # ---- Tab 2: Road Survey (batch) ----
        page.get_by_role("tab", name="Road Survey (batch)").click()
        time.sleep(1)
        page.get_by_role("button", name="Run survey").click()
        wait_settled(page, "Repair priority list")
        shoot(page, "03_road_survey.png")

        # ---- Tab 3: Dataset Explorer ----
        page.get_by_role("tab", name="Dataset Explorer").click()
        wait_settled(page, "What this tells us")
        page.get_by_text("Browse labelled photos", exact=False).click()
        time.sleep(1.5)
        shoot(page, "04_dataset_explorer.png")

        # ---- Tab 4: Model Arena ----
        page.get_by_role("tab", name="Model Arena").click()
        wait_settled(page, "Round 3 - Fixing close-up photos")
        shoot(page, "05_model_arena.png")

        # ---- Tab 5: About the Project ----
        page.get_by_role("tab", name="About the Project").click()
        wait_settled(page, "Example gauge for a road scoring 72")
        shoot(page, "06_about.png")

        browser.close()


if __name__ == "__main__":
    main()
