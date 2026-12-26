"""Turns English text into the phoneme symbols that Kokoro was trained on."""

import re
import unicodedata
from typing import Any

# espeak-ng writes some sounds differently from the symbols of Kokoro. The replacements are those of
# misaki (Apache-2.0), the library that made the training data. The order matters.
_COMMON = (
    ("ɚɹ", "əɹ"),
    ("aɪ", "I"),
    ("aʊ", "W"),
    ("dʒ", "ʤ"),
    ("eɪ", "A"),
    ("tʃ", "ʧ"),
    ("ɔɪ", "Y"),
    ("ʲo", "jo"),
    ("ʲə", "jə"),
    ("ʲ", ""),
    ("ɚ", "əɹ"),
    ("r", "ɹ"),
    ("x", "k"),
    ("ç", "k"),
    ("ɐ", "ə"),
    ("ɬ", "l"),
    ("\u0303", ""),
    ("e", "A"),
)
_AMERICAN = (
    *_COMMON,
    ("oʊ", "O"),
    ("ɜːɹ", "ɜɹ"),
    ("ɜː", "ɜɹ"),
    ("ɪə", "iə"),
    ("ː", ""),
    ("o", "ɔ"),
    ("ɾ", "T"),
    ("ʔ", "t"),
)
_BRITISH = (
    ("eə", "ɛː"),
    *_COMMON,
    ("iə", "ɪə"),
    ("əʊ", "Q"),
    ("o", "ɔ"),
    ("ɾ", "T"),
    ("ʔ", "t"),
)
_SYLLABIC = re.compile("(\\S)\u0329")
# Without stress, Kokoro swallows the word "I", also in "I'm", "I'll", "I've" and "I'd".
_WEAK_I = re.compile(r"(?<!\S)I(?=[mlvd]?(?:[\s,.;:!?]|$))")


class Phonemizer:
    """Uses the espeak-ng that is part of the Piper package."""

    def __init__(self, british: bool) -> None:
        from piper_tts.phonemize_espeak import ESPEAK_LOCK, EspeakPhonemizer

        self._espeak: Any = EspeakPhonemizer()
        self._lock: Any = ESPEAK_LOCK
        self._language = "en" if british else "en-us"
        self._replacements = _BRITISH if british else _AMERICAN

    def sentences(self, text: str) -> list[str]:
        """The phonemes of each sentence."""
        with self._lock:
            sentences = self._espeak.phonemize(self._language, text)
        return [self._convert("".join(symbols)) for symbols in sentences]

    def _convert(self, phonemes: str) -> str:
        phonemes = unicodedata.normalize("NFC", phonemes).strip()
        phonemes = _SYLLABIC.sub("ᵊ\\1", phonemes)
        for espeak, kokoro in self._replacements:
            phonemes = phonemes.replace(espeak, kokoro)
        return _WEAK_I.sub("ˌI", phonemes)
