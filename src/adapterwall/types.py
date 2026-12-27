from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Request:
    tenant: str
    adapter: str  # the model name the tenant asks for; "base" means no adapter
    prompt: str
    at: float = 0.0  # when to send it, counted from the start of the run
    max_tokens: int = 8
    reload: bool = False  # not a prompt: swap this adapter for new weights


@dataclass(frozen=True)
class Reply:
    text: str
    ttft: float  # time to first token, in the target's own unit
    scores: tuple[float, ...] = ()  # log probabilities, if the target reports them


class Target(Protocol):
    unit: str  # what ttft is measured in
    can_reset: bool

    def reset(self) -> None:
        """Start again with empty caches. Only called if ``can_reset``."""

    def run(self, requests: list[Request]) -> list[Reply]:
        """Send every request at its time and return the replies in the same order."""
