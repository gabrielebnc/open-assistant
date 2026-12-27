import logging

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from openassistant.contracts import Examples, Exchange, Plugin, Responder, Tool, ToolError
from openassistant.light.router import LightRouter
from openassistant.registry import ToolRegistry


class Args(BaseModel):
    text: str


def reply(args: Args) -> str:
    if args.text == "break":
        raise ToolError("It is broken.")
    return f"did {args.text}"


def encode(sentence: str) -> NDArray[np.float32]:
    """Stands in for the model: one dimension for each of three words, and one for the rest."""
    words = sentence.split()
    vector = np.array([word in words for word in ("lamp", "door", "break")] + [0.0])
    vector[3] = not vector.any()
    return np.asarray(vector / np.linalg.norm(vector), dtype=np.float32)


def make_router(answers: list[Exchange], threshold: float = 0.6) -> LightRouter:
    def build_args(utterance: str) -> dict[str, str] | None:
        return None if "tomorrow" in utterance else {"text": utterance}

    registry = ToolRegistry()
    registry.add_plugin(
        Plugin(
            "house",
            (Tool("light", "Light", Args, reply), Tool("open", "Open", Args, reply)),
            examples=(
                Examples("light", ("lamp",) * 30, build_args),
                Examples("open", ("door", "break") * 30, build_args),
            ),
        )
    )
    return LightRouter(registry, encode, threshold=threshold, on_answer=answers.append)


def test_answers_what_resembles_an_example() -> None:
    answers: list[Exchange] = []
    router: Responder = make_router(answers)

    assert router.respond("Lamp, please!") == "did lamp"
    assert router.respond("the door") == "did the door"
    assert answers == [
        Exchange("Lamp, please!", "light", {"text": "lamp"}, "did lamp"),
        Exchange("the door", "open", {"text": "the door"}, "did the door"),
    ]


@pytest.mark.parametrize("text", ["who won the match", "the lamp tomorrow"])
def test_passes_on_what_it_cannot_answer(text: str) -> None:
    answers: list[Exchange] = []
    assert make_router(answers).respond(text) is None
    assert answers == []


def test_passes_on_when_not_sure() -> None:
    assert make_router([], threshold=0.6).respond("lamp door") is None
    assert make_router([], threshold=0.3).respond("lamp door") is not None


def test_tool_error_is_the_reply_and_is_not_reported() -> None:
    answers: list[Exchange] = []
    assert make_router(answers).respond("break") == "It is broken."
    assert answers == []


def test_router_logs_its_choice(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="openassistant.light.router"):
        make_router([]).respond("who won the match")
    assert "Light tier: other" in caplog.text
