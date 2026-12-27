import pytest

from openassistant.claude.connector import ErrorCode, Reply
from openassistant.claude.tier import FORGOTTEN, NO_ANSWER, REASONS, ClaudeTier
from openassistant.contracts import LLMUnavailableError


class FakeConnector:
    def __init__(self, *replies: str | ErrorCode) -> None:
        self.replies = list(replies)
        self.asked: list[str] = []
        self.resets = 0

    def ask(self, text: str) -> Reply:
        self.asked.append(text)
        reply = self.replies.pop(0)
        if isinstance(reply, ErrorCode):
            return Reply("", True, 0, reply)
        return Reply(reply, True, 0)

    def reset(self) -> None:
        self.resets += 1


class FakeLocalModel:
    def __init__(self, is_running: bool = True) -> None:
        self.is_running = is_running
        self.asked: list[str] = []
        self.resets = 0

    def respond(self, text: str) -> str:
        self.asked.append(text)
        if not self.is_running:
            raise LLMUnavailableError("connection refused")
        return "A local answer."

    def forget(self) -> None:
        self.resets += 1


def ignore(text: str) -> None:
    return None


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        ("**Etna** is about\n3,400 metres tall.", "Etna is about 3,400 metres tall."),
        ("I can't look up the weather.", "I can't look up the weather."),
        (" \n", NO_ANSWER),
    ],
)
def test_claude_answers_and_the_local_model_is_not_asked(reply: str, spoken: str) -> None:
    connector, local = FakeConnector(reply), FakeLocalModel()
    assert ClaudeTier(connector, local, on_notice=ignore).respond("How tall is Etna?") == spoken
    assert connector.asked == ["How tall is Etna?"]
    assert local.asked == []


@pytest.mark.parametrize("error", list(ErrorCode))
def test_the_reason_is_spoken_without_a_local_model(error: ErrorCode) -> None:
    notices: list[str] = []
    tier = ClaudeTier(FakeConnector(error), FakeLocalModel(False), on_notice=notices.append)
    assert tier.respond("question") == REASONS[error]
    assert notices == []


def test_a_running_local_model_answers_and_the_reason_is_shown_once() -> None:
    limit, auth = ErrorCode.RATE_LIMIT, ErrorCode.AUTH
    connector = FakeConnector(limit, limit, "Yes.", limit, auth)
    notices: list[str] = []
    tier = ClaudeTier(connector, FakeLocalModel(), on_notice=notices.append)

    replies = [tier.respond("question") for _ in range(5)]

    local = "A local answer."
    assert replies == [local, local, "Yes.", local, local]
    assert notices == [REASONS[limit], REASONS[limit], REASONS[auth]]


@pytest.mark.parametrize("text", ["New question.", "forget that", "Hey Jarvis, start over"])
def test_forgets_when_told(text: str) -> None:
    connector, local = FakeConnector(), FakeLocalModel()
    assert ClaudeTier(connector, local, on_notice=ignore).respond(text) == FORGOTTEN
    assert (connector.resets, local.resets, connector.asked) == (1, 1, [])
