"""
Render poster/poster.html to a print-ready A4 PNG (300 dpi) and PDF with headless Chrome.

    python poster/render.py            # writes poster/KisanSathi_poster.png and .pdf

Needs Google Chrome (or set CHROME to another Chromium-based browser) and an internet
connection the first time, for the Google Fonts (Inter, Noto Nastaliq Urdu).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = (HERE / "poster.html").as_uri()
PNG, PDF = HERE / "KisanSathi_poster.png", HERE / "KisanSathi_poster.pdf"
A4_CSS_PX = (794, 1123)            # 210 x 297 mm at 96 css px per inch
SCALE = 300 / 96                   # -> 2481 x 3509 px = A4 at 300 dpi


def find_chrome() -> str:
    candidates = [os.environ.get("CHROME"),
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome")]
    for c in candidates:
        if c and Path(c).exists():
            return c
    sys.exit("Chrome/Edge not found: set the CHROME environment variable to its path.")


def run(chrome: str, *args: str) -> None:
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--virtual-time-budget=8000", *args, HTML], check=True, capture_output=True)


def main() -> None:
    chrome = find_chrome()
    w, h = A4_CSS_PX
    run(chrome, f"--window-size={w},{h}", f"--force-device-scale-factor={SCALE}", f"--screenshot={PNG}")
    run(chrome, "--no-pdf-header-footer", f"--print-to-pdf={PDF}")
    print("wrote", PNG.name, "and", PDF.name)


if __name__ == "__main__":
    main()
