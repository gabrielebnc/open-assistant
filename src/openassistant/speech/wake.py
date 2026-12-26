"""Wake word detection with microWakeWord."""

from openassistant.contracts import Pcm


class MicroWakeWordDetector:
    """A `WakeWordDetector` for one of the models bundled with `pymicro_wakeword`."""

    def __init__(self, model: str, cutoff: float) -> None:
        from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures, Model

        self._wake_word = MicroWakeWord.from_builtin(Model(model))
        self._wake_word.probability_cutoff = cutoff
        self._features = MicroWakeWordFeatures()

    def detect(self, frame: Pcm) -> bool:
        # A list, not a generator: every result must be processed, even after a hit.
        results = [
            self._wake_word.process_streaming(features)
            for features in self._features.process_streaming(frame.tobytes())
        ]
        return any(results)

    def reset(self) -> None:
        self._wake_word.reset()
        self._features.reset()
