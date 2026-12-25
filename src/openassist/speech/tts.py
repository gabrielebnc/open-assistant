"""Text to speech with Piper."""

from pathlib import Path

import numpy as np

from openassist.contracts import AudioClip

_SENTENCE_PAUSE_SECONDS = 0.15
_EMPTY_SAMPLE_RATE = 22_050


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
                "Delete it and its .json file and run: openassist setup"
            ) from error

    def synthesize(self, text: str) -> AudioClip:
        parts: list[np.ndarray] = []
        sample_rate = _EMPTY_SAMPLE_RATE
        for chunk in self._voice.synthesize(text):
            sample_rate = chunk.sample_rate
            if parts:
                pause = int(_SENTENCE_PAUSE_SECONDS * sample_rate)
                parts.append(np.zeros(pause, dtype=np.int16))
            parts.append(chunk.audio_int16_array)
        if not parts:
            return AudioClip(np.zeros(0, dtype=np.int16), sample_rate)
        return AudioClip(np.concatenate(parts).astype(np.int16), sample_rate)
