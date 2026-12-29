"""Shared pytest fixtures for Smart Assist tests."""

from __future__ import annotations

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component


@pytest.fixture
async def ha_ready(
    hass: HomeAssistant,
    enable_custom_integrations: None,
) -> HomeAssistant:
    """Initialize core `homeassistant` (incl. exposed_entities) and custom_components."""
    assert await async_setup_component(hass, "homeassistant", {})
    return hass
