"""Voice activity detection with Silero."""

from openassistant.contracts import Pcm


class SileroVad:
    """A `VoiceActivityDetector` backed by `pysilero_vad`."""

    def __init__(self) -> None:
        from pysilero_vad import SileroVoiceActivityDetector

        self._detector = SileroVoiceActivityDetector()

    def speech_probability(self, frame: Pcm) -> float:
        return float(self._detector(frame.tobytes()))

    def reset(self) -> None:
        self._detector.reset()
