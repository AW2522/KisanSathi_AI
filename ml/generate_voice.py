"""
Pre-generates the spoken advisory for every class in Urdu and English so the app
works offline (rural connectivity is poor, and live TTS needs the internet).

    python ml/generate_voice.py            # writes assets/voice/<lang>/<label>.mp3

The app plays these files first and only falls back to live synthesis when a file
is missing.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.knowledge import all_labels, voice_script  # noqa: E402
from utils.tts_engine import synthesize, voice_file_for  # noqa: E402


def main() -> int:
    failures = 0
    for lang in ("ur", "en"):
        for label in all_labels():
            target = voice_file_for(label, lang)
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(3):
                path = synthesize(voice_script(label, lang), lang)
                if path:
                    target.write_bytes(path.read_bytes())
                    print(f"ok   {lang} {label} ({target.stat().st_size // 1024} KB)", flush=True)
                    break
                time.sleep(2 * (attempt + 1))
            else:
                failures += 1
                print(f"FAIL {lang} {label}", flush=True)
    print(f"done, failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
