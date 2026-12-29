"""Persistent daily token budget guard for Smart Assist.

Tracks total LLM tokens consumed per local calendar day in HA `.storage` and
reserves in-flight estimates so concurrent voice requests cannot blow past the
configured ceiling. Setting limit <= 0 disables enforcement (unlimited).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN

STORAGE_VERSION = 1
SAVE_DELAY_SECONDS = 5.0
DEFAULT_RESERVE_TOKENS = 1_500


class DailyTokenBudget:
    """Per-entry daily LLM token budget with midnight rollover and persistence."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry_id: str,
        *,
        daily_limit: int = 0,
    ) -> None:
        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{DOMAIN}.{entry_id}.budget"
        )
        self._daily_limit = max(0, int(daily_limit))
        self._day: str = self._today()
        self._used_tokens: int = 0
        self._in_flight: int = 0
        self._dirty: bool = False

    @staticmethod
    def _today() -> str:
        return dt_util.now().date().isoformat()

    def _rollover_if_needed(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._used_tokens = 0
            self._dirty = True

    @property
    def daily_limit(self) -> int:
        return self._daily_limit

    @daily_limit.setter
    def daily_limit(self, value: int) -> None:
        self._daily_limit = max(0, int(value))

    @property
    def used_tokens(self) -> int:
        self._rollover_if_needed()
        return self._used_tokens

    @property
    def remaining_tokens(self) -> int | None:
        self._rollover_if_needed()
        if self._daily_limit <= 0:
            return None
        return max(0, self._daily_limit - self._used_tokens)

    async def async_load(self) -> None:
        """Load persisted token counter from `.storage`."""
        data = await self._store.async_load()
        today = self._today()
        if isinstance(data, dict) and data.get("day") == today:
            raw_used = data.get("used_tokens", 0)
            self._day = today
            self._used_tokens = max(0, int(raw_used)) if isinstance(raw_used, int) else 0
        else:
            self._day = today
            self._used_tokens = 0

    def try_reserve(self, estimated_tokens: int = DEFAULT_RESERVE_TOKENS) -> bool:
        """Reserve budget for an in-flight LLM call. Returns False if exceeded."""
        self._rollover_if_needed()
        if self._daily_limit > 0 and (
            self._used_tokens + self._in_flight >= self._daily_limit
        ):
            return False
        self._in_flight += max(0, estimated_tokens)
        return True

    def release(
        self,
        actual_tokens: int,
        estimated_tokens: int = DEFAULT_RESERVE_TOKENS,
    ) -> None:
        """Release an in-flight reservation and record actual tokens used."""
        self._rollover_if_needed()
        self._in_flight = max(0, self._in_flight - max(0, estimated_tokens))
        added = max(0, int(actual_tokens))
        if added > 0:
            self._used_tokens += added
            self._dirty = True
            self._schedule_save()

    @contextmanager
    def reservation(
        self, estimated_tokens: int = DEFAULT_RESERVE_TOKENS
    ) -> Generator[list[int]]:
        """Context manager that guarantees in-flight tokens are always released."""
        recorded = [0]
        try:
            yield recorded
        finally:
            self.release(recorded[0], estimated_tokens)

    def _to_storage(self) -> dict[str, Any]:
        return {
            "day": self._day,
            "used_tokens": self._used_tokens,
        }

    def _schedule_save(self) -> None:
        self._store.async_delay_save(self._to_storage, SAVE_DELAY_SECONDS)

    async def async_flush(self) -> None:
        """Flush any unsaved usage to `.storage` (e.g. on config entry unload)."""
        if self._dirty:
            await self._store.async_save(self._to_storage())
            self._dirty = False
