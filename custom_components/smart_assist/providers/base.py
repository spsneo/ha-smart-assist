"""Provider protocol and error hierarchy."""

from __future__ import annotations

from typing import Protocol

from ..core.schema import PlannerResponse


class ProviderError(Exception):
    """Base error raised when a planner provider cannot return a valid plan."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.reply = message


class ProviderAuthError(ProviderError):
    """Credentials were rejected by the provider."""


class ProviderUnavailableError(ProviderError):
    """Network error, timeout, HTTP 5xx, or invalid response payload."""


class PlannerProvider(Protocol):
    """Turns (static system prompt, dynamic user payload) into a PlannerResponse."""

    async def plan(self, system: str, user: str) -> PlannerResponse:
        """Run one structured planning call."""

    async def async_close(self) -> None:
        """Release resources owned by the provider."""
