"""Unit and HA integration tests for Smart Assist Gemini Live STT."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    PartialSpeechResult,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    async_get_speech_to_text_entity,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.smart_assist import resolve_stt_api_key
from custom_components.smart_assist.const import (
    CONF_STT_API_KEY,
    CONF_STT_MODEL,
    CONF_STT_PROVIDER,
    CONF_STT_VOCAB_ENABLED,
    CONF_TIER1_API_KEY,
    CONF_TIER1_MODEL,
    CONF_TIER1_PROVIDER,
    CONF_TIER2_API_KEY,
    CONF_TIER2_MODE,
    CONF_TIER2_PROVIDER,
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_SARVAM_STT_MODEL,
    DOMAIN,
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_SARVAM,
    STT_DISABLED,
    STT_PROVIDER_GEMINI,
    STT_PROVIDER_SARVAM,
    TIER2_DISABLED,
    TIER2_SEPARATE,
)
from custom_components.smart_assist.core.home_tree import (
    DeviceSpec,
    FloorSpec,
    HomeInput,
    HomeTree,
    RoomSpec,
    SensorSpec,
    build_home_vocabulary,
)
from custom_components.smart_assist.diagnostics import (
    async_get_config_entry_diagnostics,
)
from custom_components.smart_assist.providers import (
    GeminiLiveSttProvider,
    ProviderAuthError,
    ProviderUnavailableError,
    SarvamLiveSttProvider,
    SttStreamResult,
)
from custom_components.smart_assist.providers.stt import (
    _sanitize_sarvam_keyterms,
    _WavHeaderStripper,
)


def _make_wav(pcm: bytes, *, extra_chunk: bytes = b"") -> bytes:
    """Build a minimal 16 kHz mono 16-bit WAV file around raw PCM bytes."""
    fmt_body = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    data_chunk = b"data" + struct.pack("<I", len(pcm)) + pcm
    body = b"WAVE" + fmt_chunk + extra_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _ws_bin(payload: dict[str, Any]) -> aiohttp.WSMessage:
    return aiohttp.WSMessage(
        aiohttp.WSMsgType.BINARY,
        json.dumps(payload).encode("utf-8"),
        "",
    )


def _ws_txt(payload: dict[str, Any]) -> aiohttp.WSMessage:
    return aiohttp.WSMessage(
        aiohttp.WSMsgType.TEXT,
        json.dumps(payload),
        "",
    )


def _ws_close(code: int, reason: str) -> aiohttp.WSMessage:
    return aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, code, reason)


class _FakeWebSocket:
    """Scripted async aiohttp WebSocket double for deterministic STT tests."""

    def __init__(
        self,
        *,
        setup_reply: aiohttp.WSMessage | None = None,
        initial_msg: aiohttp.WSMessage | None = None,
        on_send: Any = None,
    ) -> None:
        self.sent: list[dict[str, Any]] = []
        self.sent_bytes: list[bytes] = []
        self.closed = False
        self.close_code: int | None = None
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self._setup_reply = setup_reply or _ws_bin({"setupComplete": {}})
        self._on_send = on_send
        self._setup_seen = False
        if initial_msg is not None:
            self._incoming.put_nowait(initial_msg)

    def push(self, msg: aiohttp.WSMessage) -> None:
        self._incoming.put_nowait(msg)

    async def send_json(self, data: dict[str, Any]) -> None:
        if self.closed:
            raise aiohttp.ClientConnectionResetError("closed")
        self.sent.append(data)
        if not self._setup_seen and "setup" in data:
            self._setup_seen = True
            self._incoming.put_nowait(self._setup_reply)
        elif self._on_send is not None:
            self._on_send(self, data)

    async def send_bytes(self, data: bytes) -> None:
        if self.closed:
            raise aiohttp.ClientConnectionResetError("closed")
        self.sent_bytes.append(data)
        if self._on_send is not None:
            self._on_send(self, {"_binary": data})

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> _FakeWebSocket:
        return self

    async def __anext__(self) -> aiohttp.WSMessage:
        if self.closed and self._incoming.empty():
            raise StopAsyncIteration
        msg = await self._incoming.get()
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.ERROR,
        ):
            self.closed = True
            if isinstance(msg.data, int):
                self.close_code = msg.data
        return msg


async def _chunks(*items: bytes, delay: float = 0.0) -> AsyncIterator[bytes]:
    for item in items:
        if delay:
            await asyncio.sleep(delay)
        yield item


def _mock_session(ws: _FakeWebSocket) -> MagicMock:
    sess = MagicMock(spec=aiohttp.ClientSession)
    sess.ws_connect = AsyncMock(return_value=ws)
    return sess


def test_build_home_vocabulary_priority_and_filtering() -> None:
    """Vocabulary prioritizes floors/rooms/distinctive devices and skips generics."""
    tree = HomeTree.compile(
        HomeInput(
            floors=(FloorSpec("f_g", "Ground Floor", ("Downstairs",)),),
            rooms=(
                RoomSpec("r_study", "Study Room", ("Office",), floor_id="f_g"),
                RoomSpec("r_mandir", "Mandir", ("Pooja Room",), floor_id="f_g"),
            ),
            devices=(
                DeviceSpec("light.generic", "Light", "light", "r_study"),
                DeviceSpec("fan.generic", "Fan", "fan", "r_study"),
                DeviceSpec(
                    "cover.sheer",
                    "Study Room Sheer Curtain",
                    "cover",
                    "r_study",
                    aliases=("Sheer Blind",),
                ),
                DeviceSpec("light.cove", "Cove Light", "light", "r_study"),
                DeviceSpec("switch.geyser", "Geyser", "switch", "r_mandir"),
                DeviceSpec(
                    "light.too_long",
                    "X" * 70,
                    "light",
                    "r_study",
                ),
            ),
            sensors=(
                SensorSpec(
                    "sensor.pm25", "PM2.5 Sensor", "sensor", "air_quality", "r_study"
                ),
            ),
        )
    )

    vocab = build_home_vocabulary(tree)
    assert vocab[:6] == (
        "Ground Floor",
        "Downstairs",
        "Mandir",
        "Pooja Room",
        "Study Room",
        "Office",
    )
    assert (
        "Study Room Sheer Curtain" not in vocab
    )  # room prefix stripped -> 1x room weight
    assert "Sheer Curtain" in vocab
    assert "Sheer Blind" in vocab
    assert "Cove Light" in vocab
    assert "Geyser" in vocab
    assert "PM2.5 Sensor" in vocab
    assert "Light" not in vocab
    assert "Fan" not in vocab
    assert "X" * 70 not in vocab

    # Cap respected
    capped = build_home_vocabulary(tree, max_terms=4)
    assert len(capped) == 4
    assert capped == ("Ground Floor", "Downstairs", "Mandir", "Pooja Room")


def test_wav_header_stripper_raw_pcm_and_wav_variants() -> None:
    """Stripper passes raw PCM, strips WAV headers, and aligns 16-bit samples."""
    # 1. Raw PCM passes straight through with 2-byte alignment
    s1 = _WavHeaderStripper()
    assert s1.feed(b"\x01\x02\x03") == b"\x01\x02"
    assert s1.feed(b"\x04\x05\x06") == b"\x03\x04\x05\x06"
    assert s1.flush() == b""

    # 2. Standard 44-byte WAV split across tiny 3-byte chunks
    pcm = bytes(range(16))
    wav = _make_wav(pcm)
    s2 = _WavHeaderStripper()
    out = bytearray()
    for i in range(0, len(wav), 3):
        out.extend(s2.feed(wav[i : i + 3]))
    out.extend(s2.flush())
    assert bytes(out) == pcm

    # 3. Extended WAV with an extra LIST chunk before data
    extra = b"LIST" + struct.pack("<I", 4) + b"INFO"
    wav_ext = _make_wav(pcm, extra_chunk=extra)
    s3 = _WavHeaderStripper()
    assert s3.feed(wav_ext) + s3.flush() == pcm


async def test_gemini_stt_streaming_with_partials_and_vocab() -> None:
    """Streams PCM frames, sends customVocabulary, emits partials and final text."""
    partials: list[str] = []

    def on_send(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        ri = data.get("realtimeInput") or {}
        if "audio" in ri:
            ws.push(
                _ws_bin(
                    {
                        "serverContent": {
                            "interimInputTranscription": {
                                "text": "Close Study Room Sheer"
                            }
                        }
                    }
                )
            )
        if ri.get("audioStreamEnd"):
            ws.push(
                _ws_bin(
                    {
                        "serverContent": {
                            "inputTranscription": {
                                "text": "Close Study Room Sheer Curtain.",
                                "languageCode": "en",
                            },
                            "turnComplete": True,
                        }
                    }
                )
            )

    ws = _FakeWebSocket(on_send=on_send)
    sess = _mock_session(ws)
    provider = GeminiLiveSttProvider(sess, api_key="test-key")

    pcm = b"\x00\x01" * 2400  # 4800 bytes -> 1 full 3200B frame + 1600B tail
    result = await provider.async_transcribe(
        _chunks(pcm[:1000], pcm[1000:]),
        sample_rate=16000,
        custom_vocabulary=("Study Room", "Sheer Curtain", "Mandir"),
        on_partial=partials.append,
    )

    assert result.text == "Close Study Room Sheer Curtain."
    assert result.language == "en"
    assert result.vocab_count == 3
    assert result.model == DEFAULT_GEMINI_STT_MODEL
    assert partials == ["Close Study Room Sheer"]  # deduped consecutive identical
    assert ws.closed

    # Verify wire setup & header auth (key never in URL)
    ws_call = sess.ws_connect.await_args
    assert ws_call.kwargs["headers"] == {"x-goog-api-key": "test-key"}
    assert "test-key" not in ws_call.args[0]
    setup = ws.sent[0]["setup"]
    assert setup["model"] == f"models/{DEFAULT_GEMINI_STT_MODEL}"
    assert setup["inputAudioTranscription"]["customVocabulary"] == [
        "Study Room",
        "Sheer Curtain",
        "Mandir",
    ]
    assert ws.sent[-1] == {"realtimeInput": {"audioStreamEnd": True}}

    # Reconstruct sent PCM bytes to ensure exact fidelity
    sent_pcm = b"".join(
        base64.b64decode(m["realtimeInput"]["audio"]["data"])
        for m in ws.sent
        if "realtimeInput" in m and "audio" in m["realtimeInput"]
    )
    assert sent_pcm == pcm


async def test_gemini_stt_mid_sentence_pause_joins_both_segments() -> None:
    """Mid-stream turnComplete does not abort reading subsequent speech segments."""
    audio_frames_seen = 0

    def on_send(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        nonlocal audio_frames_seen
        ri = data.get("realtimeInput") or {}
        if "audio" in ri:
            audio_frames_seen += 1
            if audio_frames_seen == 1:
                ws.push(
                    _ws_txt(
                        {
                            "serverContent": {
                                "inputTranscription": {"text": "Turn off"},
                                "turnComplete": True,
                            }
                        }
                    )
                )
            elif audio_frames_seen == 2:
                ws.push(_ws_txt({"voiceActivity": {"type": "ACTIVITY_START"}}))
        if ri.get("audioStreamEnd"):
            ws.push(
                _ws_txt(
                    {
                        "serverContent": {
                            "inputTranscription": {
                                "text": "Mandir lights.",
                                "languageCode": "en",
                            },
                            "turnComplete": True,
                        }
                    }
                )
            )

    ws = _FakeWebSocket(on_send=on_send)
    provider = GeminiLiveSttProvider(_mock_session(ws), api_key="test-key")
    result = await provider.async_transcribe(
        _chunks(b"\x01\x02" * 1600, b"\x03\x04" * 1600, delay=0.01),
        sample_rate=16000,
    )
    assert result.text == "Turn off Mandir lights."


async def test_gemini_stt_empty_stream_returns_empty_immediately() -> None:
    """Empty audio stream exits cleanly without sending audioStreamEnd or timing out."""
    ws = _FakeWebSocket()
    provider = GeminiLiveSttProvider(
        _mock_session(ws), api_key="test-key", final_timeout_s=1.0
    )
    result = await provider.async_transcribe(_chunks(b"", b""))
    assert result.text == ""
    assert len(ws.sent) == 1  # setup only, no audioStreamEnd
    assert ws.closed


async def test_gemini_stt_strips_wav_header_before_sending() -> None:
    """WAV-formatted input (e.g. HTTP POST /api/stt) has its header stripped cleanly."""

    def on_send(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        if (data.get("realtimeInput") or {}).get("audioStreamEnd"):
            ws.push(
                _ws_bin(
                    {
                        "serverContent": {
                            "inputTranscription": {"text": "OK"},
                            "turnComplete": True,
                        }
                    }
                )
            )

    ws = _FakeWebSocket(on_send=on_send)
    provider = GeminiLiveSttProvider(_mock_session(ws), api_key="test-key")
    raw_pcm = b"\xaa\xbb" * 200
    result = await provider.async_transcribe(_chunks(_make_wav(raw_pcm)))
    assert result.text == "OK"
    sent_pcm = b"".join(
        base64.b64decode(m["realtimeInput"]["audio"]["data"])
        for m in ws.sent
        if "realtimeInput" in m and "audio" in m["realtimeInput"]
    )
    assert sent_pcm == raw_pcm


async def test_gemini_stt_error_mapping_and_timeouts() -> None:
    """Auth close 1007 -> ProviderAuthError; bad model 1008 / timeout -> Unavailable."""
    # 1. Invalid API key close on setup
    ws_bad_key = _FakeWebSocket(
        setup_reply=_ws_close(1007, "API key not valid. Please pass a valid API key.")
    )
    provider_bad = GeminiLiveSttProvider(_mock_session(ws_bad_key), api_key="bad")
    with pytest.raises(ProviderAuthError):
        await provider_bad.async_validate()

    # 2. Bad model close 1008 on setup
    ws_bad_model = _FakeWebSocket(
        setup_reply=_ws_close(1008, "models/nope is not found for API version v1beta")
    )
    provider_model = GeminiLiveSttProvider(
        _mock_session(ws_bad_model), api_key="good", model="nope"
    )
    with pytest.raises(ProviderUnavailableError):
        await provider_model.async_validate()

    # 3. Valid setup passes validation
    ws_ok = _FakeWebSocket()
    provider_ok = GeminiLiveSttProvider(_mock_session(ws_ok), api_key="good")
    await provider_ok.async_validate()
    assert ws_ok.closed

    # 4. Timeout waiting for final transcript AFTER speech started raises cleanly
    def start_speech_only(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        if "audio" in (data.get("realtimeInput") or {}):
            ws.push(_ws_bin({"voiceActivity": {"type": "ACTIVITY_START"}}))

    ws_stalled = _FakeWebSocket(on_send=start_speech_only)
    provider_timeout = GeminiLiveSttProvider(
        _mock_session(ws_stalled),
        api_key="good",
        final_timeout_s=0.1,
    )
    provider_timeout._final_timeout_s = 0.05
    with pytest.raises(ProviderUnavailableError, match="Timed out"):
        await provider_timeout.async_transcribe(_chunks(b"\x01\x02" * 1600))
    assert ws_stalled.closed

    # 4b. Pure silence (no ACTIVITY_START / no speech) returns "" cleanly after grace
    ws_pure_silence = _FakeWebSocket()
    provider_silence = GeminiLiveSttProvider(
        _mock_session(ws_pure_silence), api_key="good"
    )
    provider_silence._final_timeout_s = 0.05
    res_silence = await provider_silence.async_transcribe(_chunks(b"\x00\x00" * 1600))
    assert res_silence.text == ""
    assert ws_pure_silence.closed

    # 4c. Trailing silence after ACTIVITY_END / generationComplete returns immediately
    #     without waiting for final_timeout_s (regression test for 8s hang bug!)
    frames_sent = 0

    def finalize_before_eof(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        nonlocal frames_sent
        if "audio" in (data.get("realtimeInput") or {}):
            frames_sent += 1
            if frames_sent == 1:
                ws.push(_ws_bin({"voiceActivity": {"type": "ACTIVITY_START"}}))
                ws.push(
                    _ws_bin(
                        {
                            "serverContent": {
                                "inputTranscription": {
                                    "text": "Open Study Room sheer curtain",
                                    "languageCode": "en",
                                }
                            }
                        }
                    )
                )
                ws.push(_ws_bin({"serverContent": {"generationComplete": True}}))
                ws.push(_ws_bin({"voiceActivity": {"type": "ACTIVITY_END"}}))
        # Intentionally send NOTHING after audioStreamEnd (real Gemini behavior!)

    ws_trailing = _FakeWebSocket(on_send=finalize_before_eof)
    provider_trailing = GeminiLiveSttProvider(
        _mock_session(ws_trailing), api_key="good", final_timeout_s=8.0
    )
    res_trailing = await provider_trailing.async_transcribe(
        _chunks(b"\x01\x02" * 1600, b"\x00\x00" * 1600, delay=0.01)
    )
    assert res_trailing.text == "Open Study Room sheer curtain"
    assert res_trailing.latency_ms < 500.0
    assert ws_trailing.closed

    # 5. Mid-stream unexpected WS close stops cleanly without hanging
    def close_on_audio(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        if "audio" in (data.get("realtimeInput") or {}):
            ws.push(_ws_close(1011, "internal error"))

    ws_drop = _FakeWebSocket(on_send=close_on_audio)
    provider_drop = GeminiLiveSttProvider(_mock_session(ws_drop), api_key="good")
    with pytest.raises(ProviderUnavailableError, match="closed early"):
        await provider_drop.async_transcribe(
            _chunks(b"\x01\x02" * 1600, b"\x03\x04" * 1600, delay=0.01)
        )
    assert ws_drop.closed

    # 6. Cancellation mid-stream cleans up tasks and closes WS cleanly
    ws_cancel = _FakeWebSocket()
    provider_cancel = GeminiLiveSttProvider(_mock_session(ws_cancel), api_key="good")

    async def slow_stream() -> AsyncIterator[bytes]:
        yield b"\x01\x02" * 1600
        await asyncio.sleep(10.0)

    task = asyncio.create_task(provider_cancel.async_transcribe(slow_stream()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ws_cancel.closed


def test_resolve_stt_api_key_inheritance() -> None:
    """Explicit key wins; otherwise inherits Gemini key from Tier 1 or Tier 2."""
    assert (
        resolve_stt_api_key(
            {
                CONF_TIER1_PROVIDER: PROVIDER_GEMINI,
                CONF_TIER1_API_KEY: "t1-gem",
                CONF_STT_API_KEY: "stt-gem",
            },
            STT_PROVIDER_GEMINI,
        )
        == "stt-gem"
    )
    assert (
        resolve_stt_api_key(
            {
                CONF_TIER1_PROVIDER: PROVIDER_GEMINI,
                CONF_TIER1_API_KEY: "t1-gem",
                CONF_STT_API_KEY: "",
            },
            STT_PROVIDER_GEMINI,
        )
        == "t1-gem"
    )
    assert (
        resolve_stt_api_key(
            {
                CONF_TIER1_PROVIDER: PROVIDER_OPENROUTER,
                CONF_TIER1_API_KEY: "or-key",
                CONF_TIER2_MODE: TIER2_SEPARATE,
                CONF_TIER2_PROVIDER: PROVIDER_GEMINI,
                CONF_TIER2_API_KEY: "t2-gem",
                CONF_STT_API_KEY: "",
            },
            STT_PROVIDER_GEMINI,
        )
        == "t2-gem"
    )
    assert (
        resolve_stt_api_key(
            {
                CONF_TIER1_PROVIDER: PROVIDER_SARVAM,
                CONF_TIER1_API_KEY: "t1-sarvam",
                CONF_STT_API_KEY: "",
            },
            STT_PROVIDER_SARVAM,
        )
        == "t1-sarvam"
    )
    assert (
        resolve_stt_api_key(
            {
                CONF_TIER1_PROVIDER: PROVIDER_OPENROUTER,
                CONF_TIER1_API_KEY: "or-key",
                CONF_TIER2_MODE: TIER2_DISABLED,
                CONF_STT_API_KEY: "",
            },
            STT_PROVIDER_GEMINI,
        )
        == ""
    )


def test_sanitize_sarvam_keyterms_rules() -> None:
    """Sanitizer removes commas, dedupes case-insensitively, and caps at 50 terms."""
    terms = [f"Device {i}" for i in range(60)]
    sanitized = _sanitize_sarvam_keyterms(
        ["Study, Room", "study room", "a", "X" * 70, *terms]
    )
    assert sanitized[0] == "Study Room"
    assert len(sanitized) == 50
    assert all("," not in t for t in sanitized)
    assert all(2 <= len(t) <= 64 for t in sanitized)


async def test_sarvam_stt_streaming_partials_keyterms_and_errors() -> None:
    """Sarvam Saaras v4 streams binary PCM, sends keyterms, and maps WS errors."""
    partials: list[str] = []

    def on_send(ws: _FakeWebSocket, data: dict[str, Any]) -> None:
        if "_binary" in data:
            ws.push(
                _ws_txt(
                    {
                        "event": "transcript.partial",
                        "text": "Close study room share",
                        "language": "en-IN",
                    }
                )
            )
        elif data.get("event") == "flush":
            ws.push(
                _ws_txt(
                    {
                        "event": "transcript.final",
                        "text": "Close Study Room Sheer Curtain.",
                        "language": "en-IN",
                    }
                )
            )

    ws = _FakeWebSocket(
        initial_msg=_ws_txt({"event": "session.begin", "request_id": "req1"}),
        on_send=on_send,
    )
    sess = _mock_session(ws)
    provider = SarvamLiveSttProvider(sess, api_key="sarvam-secret")

    pcm = b"\x01\x02" * 2400
    res = await provider.async_transcribe(
        _chunks(_make_wav(pcm)),
        sample_rate=16000,
        custom_vocabulary=("Study Room", "Sheer Curtain", "Mandir"),
        on_partial=partials.append,
    )

    assert res.text == "Close Study Room Sheer Curtain."
    assert res.language == "en-IN"
    assert res.vocab_count == 3
    assert res.model == DEFAULT_SARVAM_STT_MODEL
    assert partials == ["Close study room share"]
    assert b"".join(ws.sent_bytes) == pcm
    assert ws.sent == [
        {"event": "speech_start"},
        {"event": "speech_end"},
        {"event": "flush"},
    ]
    assert ws.closed

    # Auth header used (never in URL); keyterms passed in URL query string
    ws_call = sess.ws_connect.await_args
    assert ws_call.kwargs["headers"] == {"api-subscription-key": "sarvam-secret"}
    assert "sarvam-secret" not in ws_call.args[0]
    assert "model=saaras%3Av4" in ws_call.args[0]
    assert "Sheer+Curtain" in ws_call.args[0] or "Sheer%20Curtain" in ws_call.args[0]

    # Empty stream returns "" without sending speech_start/flush
    ws_empty = _FakeWebSocket(initial_msg=_ws_txt({"event": "session.begin"}))
    res_empty = await SarvamLiveSttProvider(
        _mock_session(ws_empty), api_key="sarvam-secret"
    ).async_transcribe(_chunks(b""))
    assert res_empty.text == ""
    assert ws_empty.sent == []
    assert ws_empty.closed

    # Validation: invalid key -> ProviderAuthError
    ws_auth = _FakeWebSocket(
        initial_msg=_ws_txt(
            {
                "event": "error",
                "code": "invalid_subscription_key",
                "message": "Invalid subscription key.",
                "status_code": 401,
                "is_fatal": True,
            }
        )
    )
    with pytest.raises(ProviderAuthError):
        await SarvamLiveSttProvider(
            _mock_session(ws_auth), api_key="bad"
        ).async_validate()

    # Validation: invalid model -> ProviderUnavailableError
    ws_model = _FakeWebSocket(
        initial_msg=_ws_txt(
            {
                "event": "error",
                "code": "invalid_model",
                "message": "Invalid model 'saaras:v99'.",
                "status_code": 400,
                "is_fatal": True,
            }
        )
    )
    with pytest.raises(ProviderUnavailableError):
        await SarvamLiveSttProvider(
            _mock_session(ws_model), api_key="good", model="saaras:v99"
        ).async_validate()

    # Validation: session.begin succeeds
    ws_ok = _FakeWebSocket(initial_msg=_ws_txt({"event": "session.begin"}))
    await SarvamLiveSttProvider(_mock_session(ws_ok), api_key="good").async_validate()
    assert ws_ok.closed

    # Final timeout raises ProviderUnavailableError (never hangs)
    ws_to = _FakeWebSocket(initial_msg=_ws_txt({"event": "session.begin"}))
    p_to = SarvamLiveSttProvider(_mock_session(ws_to), api_key="good")
    p_to._final_timeout_s = 0.05
    with pytest.raises(ProviderUnavailableError, match="Timed out"):
        await p_to.async_transcribe(_chunks(b"\x01\x02" * 100))
    assert ws_to.closed


async def test_ha_stt_entity_lifecycle_progress_and_diagnostics(
    ha_ready: HomeAssistant,
) -> None:
    """End-to-end HA STT entity setup, streaming, diagnostics, and disable cleanup."""
    hass = ha_ready

    # Create an area and exposed light so HomeTree vocabulary is non-empty
    area_reg = ar.async_get(hass)
    study = area_reg.async_create("Study Room", aliases={"Office"})
    ent_reg = er.async_get(hass)
    reg_ent = ent_reg.async_get_or_create(
        "cover", "demo", "study_sheer", suggested_object_id="sheer_curtain"
    )
    ent_reg.async_update_entity(reg_ent.entity_id, area_id=study.id, name="Sheer Curtain")
    hass.states.async_set(reg_ent.entity_id, "open", {"friendly_name": "Sheer Curtain"})

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Smart Assist (deepseek)",
        data={
            CONF_TIER1_PROVIDER: PROVIDER_OPENROUTER,
            CONF_TIER1_API_KEY: "or-secret",
            CONF_TIER1_MODEL: "deepseek/deepseek-v4.1-flash-1214",
            CONF_TIER2_MODE: TIER2_DISABLED,
            CONF_STT_PROVIDER: STT_PROVIDER_GEMINI,
            CONF_STT_API_KEY: "gem-stt-secret",
            CONF_STT_MODEL: DEFAULT_GEMINI_STT_MODEL,
        },
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    stt_entity = async_get_speech_to_text_entity(hass, "stt.smart_assist_deepseek")
    assert stt_entity is not None
    assert "en-IN" in stt_entity.supported_languages
    assert "hi-IN" in stt_entity.supported_languages

    metadata = SpeechMetadata(
        language="en-IN",
        format=AudioFormats.WAV,
        codec=AudioCodecs.PCM,
        bit_rate=AudioBitRates.BITRATE_16,
        sample_rate=AudioSampleRates.SAMPLERATE_16000,
        channel=AudioChannels.CHANNEL_MONO,
    )
    assert stt_entity.check_metadata(metadata)

    captured_vocab: list[tuple[str, ...]] = []

    async def fake_transcribe(
        stream: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        custom_vocabulary: tuple[str, ...] = (),
        on_partial: Any = None,
    ) -> SttStreamResult:
        async for _ in stream:
            pass
        captured_vocab.append(tuple(custom_vocabulary))
        if on_partial:
            on_partial("Close Study Room")
        return SttStreamResult(
            text="Close Study Room Sheer Curtain.",
            language="en",
            latency_ms=145.0,
            connect_ms=210.0,
            vocab_count=len(custom_vocabulary),
            model=DEFAULT_GEMINI_STT_MODEL,
        )

    with patch.object(
        entry.runtime_data.stt, "async_transcribe", side_effect=fake_transcribe
    ):
        emitted: list[PartialSpeechResult | SpeechResult] = []
        async for item in stt_entity.internal_async_process_audio_stream_with_progress(
            metadata, _chunks(b"\x00\x01" * 1600)
        ):
            emitted.append(item)

    assert emitted == [
        PartialSpeechResult(text="Close Study Room"),
        SpeechResult(
            text="Close Study Room Sheer Curtain.",
            result=SpeechResultState.SUCCESS,
        ),
    ]
    assert captured_vocab
    assert "Study Room" in captured_vocab[0]
    assert "Sheer Curtain" in captured_vocab[0]

    # Diagnostics includes STT metrics and redacts stt_api_key
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert diag["entry"]["data"][CONF_STT_API_KEY] == "**REDACTED**"
    assert diag["stt"]["enabled"] is True
    assert diag["stt"]["provider"] == STT_PROVIDER_GEMINI
    assert diag["stt"]["model"] == DEFAULT_GEMINI_STT_MODEL
    assert diag["stt"]["vocabulary_enabled"] is True
    assert diag["stt"]["vocabulary_terms"] >= 2
    assert "Study Room" in diag["stt"]["vocabulary"]
    assert "Sheer Curtain" in diag["stt"]["vocabulary"]
    assert len(diag["stt"]["traces"]) == 1
    assert diag["stt"]["traces"][0]["outcome"] == "ok"

    # Disabling vocabulary biasing in options sends empty vocabulary to STT
    hass.config_entries.async_update_entry(entry, options={CONF_STT_VOCAB_ENABLED: False})
    await hass.async_block_till_done()
    stt_entity_novocab = async_get_speech_to_text_entity(
        hass, "stt.smart_assist_deepseek"
    )
    assert stt_entity_novocab is not None
    captured_vocab.clear()
    with patch.object(
        entry.runtime_data.stt, "async_transcribe", side_effect=fake_transcribe
    ):
        await stt_entity_novocab.async_process_audio_stream(
            metadata, _chunks(b"\x00\x01" * 1600)
        )
    assert captured_vocab == [()]
    diag_novocab = await async_get_config_entry_diagnostics(hass, entry)
    assert diag_novocab["stt"]["vocabulary_enabled"] is False
    assert diag_novocab["stt"]["vocabulary_terms"] == 0
    assert diag_novocab["stt"]["vocabulary"] == []

    # Auth error returns SpeechResultState.ERROR cleanly
    with patch.object(
        entry.runtime_data.stt,
        "async_transcribe",
        side_effect=ProviderAuthError("bad key"),
    ):
        err_res = await stt_entity_novocab.async_process_audio_stream(
            metadata, _chunks(b"\x00\x01" * 100)
        )
    assert err_res == SpeechResult(text=None, result=SpeechResultState.ERROR)
    assert entry.runtime_data.stt_traces[-1]["outcome"] == "auth_error"

    # Disabling STT and reloading removes the stale stt entity cleanly
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_STT_PROVIDER: STT_DISABLED}
    )
    await hass.async_block_till_done()
    assert entry.runtime_data.stt is None
    assert ent_reg.async_get_entity_id("stt", DOMAIN, f"{entry.entry_id}_stt") is None
