"""Text to speech with Piper."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from openassistant.contracts import AudioClip

_SENTENCE_PAUSE_SECONDS = 0.15


class PiperSynthesizer:
    """A `Synthesizer` backed by a local Piper voice."""

    def __init__(self, voice: str, voices_dir: Path) -> None:
        import piper_tts

        voices_dir.mkdir(parents=True, exist_ok=True)
        model_path = voices_dir / f"{voice}.onnx"
        config_path = voices_dir / f"{voice}.onnx.json"
        if not model_path.exists() or not config_path.exists():
            from piper_tts.download_voices import download_voice

            download_voice(voice, voices_dir)
        try:
            self._voice = piper_tts.PiperVoice.load(model_path)
        except Exception as error:  # a damaged file raises types that onnxruntime does not export
            raise OSError(
                f"{model_path} is not a working Piper voice. "
                "Delete it and its .json file and run: openassistant setup"
            ) from error

    def synthesize(self, text: str) -> Iterator[AudioClip]:
        """One clip per sentence, with a short pause at its end."""
        for chunk in self._voice.synthesize(text):
            pause = np.zeros(int(_SENTENCE_PAUSE_SECONDS * chunk.sample_rate), dtype=np.int16)
            samples = np.concatenate([chunk.audio_int16_array, pause])
            yield AudioClip(samples, chunk.sample_rate)
