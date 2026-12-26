from collections.abc import Iterator

import numpy as np
import pytest

from openassist.contracts import AudioClip
from openassist.speech.spoken_text import SpokenText


class Engine:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> Iterator[AudioClip]:
        self.texts.append(text)
        yield AudioClip(np.zeros(1, dtype=np.int16), 24_000)


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("It's 3:05 PM.", "It's 3 oh 5 PM."),
        ("It's 3:00 PM.", "It's 3 PM."),
        ("Until 11:00 a.m. or 15:00.", "Until 11 a.m. or 15 o'clock."),
        ("At 10:30, 9:15 and 0:45.", "At 10:30, 9:15 and 0:45."),
        ("The ratio is 3:1.", "The ratio is 3:1."),
        ("It costs $3.50.", "It costs 3 dollars 50."),
        ("$1, $20, €5 and £1.05", "1 dollar, 20 dollars, 5 euros and 1 pound 5"),
        ("$1,250.00 or $0.5", "1,250 dollars or 0.5 dollars"),
        ("$1.5 billion, £2 million", "1.5 billion dollars, 2 million pounds"),
        ("Mr. Obama vs. Dr. Smith", "Mister Obama versus Doctor Smith"),
        ("In 1961, 1905 and 1900.", "In 19 61, 19 oh 5 and 1900."),
        ("From 1889–1961.", "From 18 89–19 61."),
        ("In 2009, 1066 and 2026.", "In 2009, 1066 and 2026."),
        ("1,961 or 1961.5 or 21961 or $1961", "1,961 or 1961.5 or 21961 or 1961 dollars"),
        ("Barack Obama said yes.", "Barack Obama said yes."),
    ],
)
def test_text_is_written_as_it_is_spoken(text: str, spoken: str) -> None:
    assert SpokenText(Engine(), {}).prepare(text) == spoken


def test_pronunciations_replace_whole_words_in_any_capitals() -> None:
    pronunciations = {
        "goethe": "Gurta",
        "Kanye": "Kahn yay",
        "Kanye West": "Mister West",
        "C++": "C",
    }

    spoken = SpokenText(Engine(), pronunciations).prepare(
        "GOETHE's friend Kanye West met Kanye, not Goethes, and wrote C++."
    )

    assert spoken == "Gurta's friend Mister West met Kahn yay, not Goethes, and wrote C."


def test_a_replacement_is_not_replaced_again() -> None:
    spoken = SpokenText(Engine(), {"one": "two", "two": r"\1"}).prepare("one two")
    assert spoken == r"two \1"


def test_the_engine_gets_the_prepared_text() -> None:
    engine = Engine()

    clips = list(SpokenText(engine, {"Goethe": "Gurta"}).synthesize("Goethe at 9:05"))

    assert engine.texts == ["Gurta at 9 oh 5"]
    assert len(clips) == 1
