"""Speaker output and simple chimes."""

from collections.abc import Sequence

import numpy as np

from openassistant.contracts import AudioClip

_TONE_SAMPLE_RATE = 22_050
_TONE_AMPLITUDE = 0.2 * np.iinfo(np.int16).max
_FADE_SECONDS = 0.005


class SpeakerPlayer:
    """An `AudioPlayer` for the default output device."""

    def play(self, clip: AudioClip) -> None:
        """Play `clip` and return when it has finished."""
        if clip.samples.size == 0:
            return
        import sounddevice

        sounddevice.play(clip.samples, clip.sample_rate, blocking=True)


def tone(frequencies: Sequence[float], seconds: float = 0.12) -> AudioClip:
    """Consecutive sine tones, one per frequency, each lasting `seconds`."""
    length = round(seconds * _TONE_SAMPLE_RATE)
    fade_length = min(round(_FADE_SECONDS * _TONE_SAMPLE_RATE), length // 2)
    envelope = np.ones(length)
    fade = np.linspace(0.0, 1.0, fade_length)
    envelope[:fade_length] = fade
    envelope[length - fade_length :] = fade[::-1]
    time = np.arange(length) / _TONE_SAMPLE_RATE
    parts = [_TONE_AMPLITUDE * envelope * np.sin(2 * np.pi * f * time) for f in frequencies]
    samples = np.concatenate(parts) if parts else np.zeros(0)
    return AudioClip(samples.astype(np.int16), _TONE_SAMPLE_RATE)
