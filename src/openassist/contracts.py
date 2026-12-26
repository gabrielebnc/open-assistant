"""Contracts shared by every module. Modules depend on this file, not on each other."""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512

Pcm = NDArray[np.int16]


class ToolError(Exception):
    """A tool failed. The message is a sentence that can be spoken to the user."""


class LLMUnavailableError(Exception):
    """The language model server cannot be reached or returned an invalid reply."""


@dataclass(frozen=True, slots=True)
class Tool:
    """An action. `handler` gets a validated `args_model` and returns speakable text.

    With `evidence`, the result is information that the answer of the LLM must agree with.
    """

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], str]
    slow: bool = False
    evidence: bool = False


@dataclass(frozen=True, slots=True)
class Intent:
    """A phrase that triggers a tool without the LLM.

    `pattern` must match the whole normalized utterance. `build_args` returns the
    tool arguments, or None when the phrase turns out not to fit.

    With `keep_text`, the utterance keeps its capitals and commas, so compile the
    pattern with re.IGNORECASE.
    """

    tool: str
    pattern: re.Pattern[str]
    build_args: Callable[[re.Match[str]], Mapping[str, Any] | None]
    keep_text: bool = False


@dataclass(frozen=True, slots=True)
class Examples:
    """Example requests for a tool. A small model recognizes other wordings of them.

    `build_args` gets the normalized utterance and returns the tool arguments, or None
    when the request asks for more than the tool can do.
    """

    tool: str
    phrases: tuple[str, ...]
    build_args: Callable[[str], Mapping[str, Any] | None]


@dataclass(frozen=True, slots=True)
class Exchange:
    """A request that a tier answered with one tool call."""

    request: str
    tool: str
    arguments: Mapping[str, Any]
    reply: str


@dataclass(frozen=True, slots=True)
class PanelAction:
    """Something the user can do in a panel. `handler` gets a validated `args_model`."""

    args_model: type[BaseModel]
    handler: Callable[[Any], None]


@dataclass(frozen=True, slots=True)
class Panel:
    """Information that a display can show. The display decides how a `kind` looks.

    `read` returns JSON values in the shape of the kind, see docs/display-protocol.md.
    It and the actions are called from any thread.
    """

    name: str
    title: str
    kind: Literal["clock", "list", "timers", "conversation", "listening"]
    read: Callable[[], Mapping[str, Any]]
    actions: Mapping[str, PanelAction] = field(default_factory=dict)


def _no_op() -> None:
    return None


@dataclass(frozen=True, slots=True)
class Plugin:
    name: str
    tools: tuple[Tool, ...]
    intents: tuple[Intent, ...] = ()
    close: Callable[[], None] = _no_op
    examples: tuple[Examples, ...] = ()
    panels: tuple[Panel, ...] = ()


@dataclass(frozen=True, slots=True)
class PluginContext:
    """What a plugin receives. `announce` speaks to the user later, from any thread.

    `data_dir` is where a plugin keeps its files. It may not exist yet.
    """

    announce: Callable[[str], None]
    data_dir: Path
    settings: Mapping[str, Any] = field(default_factory=dict)


PluginFactory = Callable[[PluginContext], Plugin]


@dataclass(frozen=True, slots=True)
class AudioClip:
    samples: Pcm
    sample_rate: int


class Responder(Protocol):
    """One tier of understanding. Returns None to pass the request to the next tier."""

    def respond(self, text: str) -> str | None: ...


class FrameSource(Protocol):
    """Produces mono 16 kHz frames of FRAME_SAMPLES samples."""

    def read(self, timeout: float) -> Pcm | None: ...

    def clear(self) -> None: ...


class WakeWordDetector(Protocol):
    def detect(self, frame: Pcm) -> bool: ...

    def reset(self) -> None: ...


class VoiceActivityDetector(Protocol):
    def speech_probability(self, frame: Pcm) -> float: ...

    def reset(self) -> None: ...


class Transcriber(Protocol):
    def transcribe(self, samples: Pcm) -> str: ...


class Synthesizer(Protocol):
    """Turns text into speech, in parts that are played one after the other."""

    def synthesize(self, text: str) -> Iterator[AudioClip]: ...


class AudioPlayer(Protocol):
    def play(self, clip: AudioClip) -> None: ...
