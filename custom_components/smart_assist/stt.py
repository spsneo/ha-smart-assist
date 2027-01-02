"""Speech-to-Text (STT) platform for Smart Assist.

Plugs into Home Assistant's standard Assist voice pipeline as `stt.smart_assist`
and automatically injects the live exposed Home Graph (floors, rooms, aliases,
and distinctive device names) as custom vocabulary for accurate recognition.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from typing import Final

from homeassistant.components.stt import (
    DEFAULT_AUDIO_PROCESSING,
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    PartialSpeechResult,
    SpeechAudioProcessing,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import SmartAssistConfigEntry
from .const import CONF_STT_VOCAB_ENABLED, DOMAIN
from .providers import ProviderAuthError, ProviderError

_LOGGER = logging.getLogger(__name__)

# BCP-47 tags matching Gemini Live Transcribe's multilingual support so HA's
# Assist pipeline language matcher (`language_util.matches`) accepts any common
# pipeline language while Gemini auto-detects spoken language and code-switching.
SUPPORTED_LANGUAGES: Final[list[str]] = [
    "af",
    "ar",
    "as",
    "az",
    "be",
    "bg",
    "bn",
    "bs",
    "ca",
    "cs",
    "cy",
    "da",
    "de",
    "de-AT",
    "de-CH",
    "de-DE",
    "el",
    "en",
    "en-AU",
    "en-CA",
    "en-GB",
    "en-IE",
    "en-IN",
    "en-NZ",
    "en-SG",
    "en-US",
    "es",
    "es-ES",
    "es-MX",
    "es-US",
    "et",
    "eu",
    "fa",
    "fi",
    "fil",
    "fr",
    "fr-BE",
    "fr-CA",
    "fr-CH",
    "fr-FR",
    "ga",
    "gl",
    "gu",
    "he",
    "hi",
    "hi-IN",
    "hr",
    "hu",
    "hy",
    "id",
    "is",
    "it",
    "it-IT",
    "ja",
    "jv",
    "ka",
    "kk",
    "km",
    "kn",
    "ko",
    "lo",
    "lt",
    "lv",
    "mk",
    "ml",
    "mn",
    "mr",
    "ms",
    "mt",
    "my",
    "nb",
    "ne",
    "nl",
    "nl-BE",
    "nl-NL",
    "no",
    "or",
    "pa",
    "pl",
    "pt",
    "pt-BR",
    "pt-PT",
    "ro",
    "ru",
    "si",
    "sk",
    "sl",
    "sq",
    "sr",
    "sv",
    "sw",
    "ta",
    "te",
    "th",
    "tr",
    "uk",
    "ur",
    "uz",
    "vi",
    "zh",
    "zh-CN",
    "zh-HK",
    "zh-TW",
]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: SmartAssistConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the optional Smart Assist Speech-to-Text entity."""
    if config_entry.runtime_data.stt is None:
        return
    async_add_entities([SmartAssistSttEntity(config_entry)])


class SmartAssistSttEntity(SpeechToTextEntity):
    """Smart Assist Home-Graph-aware real-time Speech-to-Text entity."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(self, entry: SmartAssistConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_stt"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Smart Assist",
            model="Hybrid Voice Pipeline",
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def supported_languages(self) -> list[str]:
        return SUPPORTED_LANGUAGES

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000, AudioSampleRates.SAMPLERATE_8000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    @property
    def audio_processing(self) -> SpeechAudioProcessing:
        return DEFAULT_AUDIO_PROCESSING

    async def _async_run_stt(
        self,
        metadata: SpeechMetadata,
        stream: AsyncIterable[bytes],
        *,
        on_partial: Callable[[str], None] | None = None,
    ) -> SpeechResult:
        runtime = self._entry.runtime_data
        provider = runtime.stt
        if provider is None:
            return SpeechResult(None, SpeechResultState.ERROR)

        vocab_enabled = bool(self._entry.options.get(CONF_STT_VOCAB_ENABLED, True))
        vocab = runtime.get_home_vocabulary(self.hass) if vocab_enabled else ()
        try:
            result = await provider.async_transcribe(
                stream,
                sample_rate=int(metadata.sample_rate),
                custom_vocabulary=vocab,
                on_partial=on_partial,
            )
        except ProviderAuthError as err:
            _LOGGER.error("Smart Assist STT authentication failed: %s", err)
            runtime.record_stt_trace(
                {
                    "provider": provider.provider_key,
                    "model": provider.model,
                    "outcome": "auth_error",
                    "vocab_count": len(vocab),
                }
            )
            return SpeechResult(None, SpeechResultState.ERROR)
        except ProviderError as err:
            _LOGGER.warning("Smart Assist STT failed: %s", err)
            runtime.record_stt_trace(
                {
                    "provider": provider.provider_key,
                    "model": provider.model,
                    "outcome": "error",
                    "error": str(err),
                    "vocab_count": len(vocab),
                }
            )
            return SpeechResult(None, SpeechResultState.ERROR)

        runtime.record_stt_trace(
            {
                "provider": provider.provider_key,
                "model": result.model or provider.model,
                "outcome": "ok" if result.text else "empty",
                "language": result.language,
                "connect_ms": result.connect_ms,
                "latency_ms": result.latency_ms,
                "vocab_count": result.vocab_count,
            }
        )
        return SpeechResult(result.text, SpeechResultState.SUCCESS)

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Process an audio stream and return the final transcript."""
        return await self._async_run_stt(metadata, stream)

    async def async_process_audio_stream_with_progress(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> AsyncGenerator[PartialSpeechResult | SpeechResult]:
        """Process an audio stream, yielding interim partials followed by final result."""
        queue: asyncio.Queue[PartialSpeechResult | SpeechResult | None] = asyncio.Queue()

        def _on_partial(text: str) -> None:
            queue.put_nowait(PartialSpeechResult(text=text))

        async def _runner() -> None:
            try:
                final = await self._async_run_stt(
                    metadata, stream, on_partial=_on_partial
                )
                queue.put_nowait(final)
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_runner())
        try:
            while (item := await queue.get()) is not None:
                yield item
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
