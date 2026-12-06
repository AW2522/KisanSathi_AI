"""
Neural text-to-speech for KisanSathi AI (Microsoft Edge neural voices via ``edge-tts``).

Audio is cached by a hash of (voice, text), so the same advisory is synthesised once
and replayed instantly afterwards. Synthesis needs an internet connection; on failure
``synthesize`` returns ``None`` and the UI shows the advisory text only.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

VOICES = {
    "ur": "ur-PK-UzmaNeural",    # Urdu (Pakistan), female
    "en": "en-IN-NeerjaNeural",  # South-Asian English, female
}
AUDIO_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio_outputs"   # runtime cache (git-ignored)
VOICE_DIR = Path(__file__).resolve().parent.parent / "assets" / "voice"           # pre-generated, shipped


def voice_file_for(label: str, lang: str) -> Path:
    """Location of the pre-generated advisory for a class label."""
    safe = "".join(c if c.isalnum() else "_" for c in label).strip("_")
    return VOICE_DIR / lang / f"{safe}.mp3"


def advisory_audio(label: str, text: str, lang: str) -> Path | None:
    """Pre-generated audio if available (offline), otherwise live synthesis."""
    pre = voice_file_for(label, lang)
    if pre.exists() and pre.stat().st_size > 0:
        return pre
    return synthesize(text, lang)


async def _save(text: str, voice: str, path: Path, rate: str) -> None:
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(str(path))


def _run(coro) -> None:
    try:
        asyncio.run(coro)
    except RuntimeError:  # an event loop is already running in this thread
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(coro)
        finally:
            loop.close()


def synthesize(text: str, lang: str = "ur", rate: str = "-5%", timeout_s: float = 45.0) -> Path | None:
    """Returns the path of an mp3 with ``text`` spoken in ``lang`` ('ur' or 'en'), or None on failure."""
    if not text or not text.strip():
        return None
    voice = VOICES.get(lang, VOICES["ur"])
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{voice}|{rate}|{text}".encode("utf-8")).hexdigest()[:16]
    path = AUDIO_DIR / f"{lang}_{digest}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(".part")
    try:
        _run(asyncio.wait_for(_save(text, voice, tmp, rate), timeout=timeout_s))
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(path)
            return path
        logger.warning("TTS produced an empty file")
    except Exception as exc:  # network errors, edge-tts service errors, timeouts
        logger.warning("TTS synthesis failed: %s", exc)
    tmp.unlink(missing_ok=True)
    return None
