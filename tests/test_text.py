import pytest

from openassistant.text import clean_for_speech


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Plain answer.", "Plain answer."),
        ("<think>\nLet me see.\n</think>\n\nParis.", "Paris."),
        ("<think>a</think>One <think>\nb\n</think> two.", "One two."),
        ("Read [the news](https://example.com/a) today.", "Read the news today."),
        ("See [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)).", "See Mercury."),
        ("The site is https://example.com/a?b=1 and more.", "The site is and more."),
        ("It is sunny (http://example.com).", "It is sunny ."),
        ("# Title\n## Other", "Title Other"),
        ("- one\n* two\n+ three\n  • four", "one two three four"),
        ("1. first\n2) second", "first second"),
        ("1969. That was the year.", "1969. That was the year."),
        ("It was -5 degrees.\n-3 tomorrow.", "It was -5 degrees. -3 tomorrow."),
        (
            "This is **bold**, *italic*, __strong__ and _soft_.",
            "This is bold, italic, strong and soft.",
        ),
        ("Run `ls` now.\n```\ncode\n```", "Run ls now. code"),
        ("2 * 3 is 6, and snake_case stays.", "2 * 3 is 6, and snake_case stays."),
        ("  Too   many\n\n spaces\t here.  ", "Too many spaces here."),
        ("<think>only thoughts</think>", ""),
        ("Paris. <think>Let me", "Paris."),
        ("<think>\nstill thinking", ""),
        ("", ""),
    ],
)
def test_clean_for_speech(text: str, expected: str) -> None:
    assert clean_for_speech(text) == expected
