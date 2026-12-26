"""The tier that recognizes simple requests by meaning, with a small model instead of the LLM."""

import logging
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from openassistant.contracts import Exchange, ToolError
from openassistant.intents import normalize
from openassistant.light.other_requests import OTHER_REQUESTS
from openassistant.registry import ToolRegistry

logger = logging.getLogger(__name__)

_OTHER = ""  # the class of the requests that belong to the LLM
_PENALTY = 0.05
_STEPS = 500
_STEP_SIZE = 4.0


def _no_op(exchange: Exchange) -> None:
    return None


def _softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    exponentials = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return np.asarray(exponentials / exponentials.sum(axis=-1, keepdims=True))


class Classifier:
    """Logistic regression over sentence vectors, trained when it is created."""

    def __init__(self, vectors: NDArray[np.float64], labels: Sequence[str]) -> None:
        self._classes = sorted(set(labels))
        self._weights = np.zeros((vectors.shape[1] + 1, len(self._classes)))
        inputs = np.column_stack([vectors, np.ones(len(vectors))])
        targets = np.array([[label == name for name in self._classes] for label in labels], float)
        for _ in range(_STEPS):
            error = _softmax(inputs @ self._weights) - targets
            gradient = inputs.T @ error
            gradient[:-1] += _PENALTY * self._weights[:-1]
            self._weights -= _STEP_SIZE / len(vectors) * gradient

    def classify(self, vector: NDArray[np.float64]) -> tuple[str, float]:
        """Return the most likely label and its probability."""
        probabilities = _softmax(np.append(vector, 1.0) @ self._weights)
        best = int(np.argmax(probabilities))
        return self._classes[best], float(probabilities[best])


class LightRouter:
    """A Responder for requests that resemble the examples of the plugins.

    It answers only when it is sure. Everything else goes on to the LLM.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        encode: Callable[[str], NDArray[np.float32]],
        *,
        threshold: float = 0.6,
        on_answer: Callable[[Exchange], None] = _no_op,
    ) -> None:
        self._registry = registry
        self._encode = encode
        self._threshold = threshold
        self._on_answer = on_answer
        self._examples = {examples.tool: examples for examples in registry.examples}
        phrases = [
            *((phrase, item.tool) for item in registry.examples for phrase in item.phrases),
            *((phrase, _OTHER) for phrase in OTHER_REQUESTS),
        ]
        self._classifier = Classifier(
            np.array([encode(normalize(phrase)) for phrase, _ in phrases], dtype=np.float64),
            [tool for _, tool in phrases],
        )

    def respond(self, text: str) -> str | None:
        utterance = normalize(text)
        tool, probability = self._classifier.classify(self._encode(utterance).astype(np.float64))
        logger.debug("Light tier: %s with probability %.2f", tool or "other", probability)
        if tool == _OTHER or probability < self._threshold:
            return None
        arguments = self._examples[tool].build_args(utterance)
        if arguments is None:
            return None
        try:
            reply = self._registry.call(tool, arguments)
        except ToolError as error:
            return str(error)
        self._on_answer(Exchange(text, tool, arguments, reply))
        return reply
