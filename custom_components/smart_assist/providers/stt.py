"""Pluggable real-time Speech-to-Text (STT) providers for Smart Assist.

Currently implements Google Gemini Live Transcribe (`gemini-transcribe-live-1`)
over the v1beta BidiGenerateContent WebSocket API using pure aiohttp (zero extra
runtime dependencies), with automatic Home Graph custom vocabulary biasing.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import struct
import time
from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol
from urllib.parse import urlencode

import aiohttp

from ..const import (
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_SARVAM_STT_MODEL,
    DEFAULT_STT_CONNECT_TIMEOUT,
    DEFAULT_STT_FINAL_TIMEOUT,
    DEFAULT_STT_MAX_DURATION,
    STT_PROVIDER_GEMINI,
    STT_PROVIDER_SARVAM,
)
from .base import ProviderAuthError, ProviderUnavailableError

_LOGGER = logging.getLogger(__name__)

GEMINI_LIVE_WS_URL: Final = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
SARVAM_LIVE_WS_URL: Final = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
SARVAM_MAX_KEYTERMS: Final = 50
SARVAM_MAX_KEYTERM_LEN: Final = 64

_SARVAM_AUTH_CODES: Final[frozenset[str]] = frozenset(
    {
        "invalid_subscription_key",
        "invalid_api_key",
        "unauthorized",
        "authentication_error",
    }
)

_AUTH_ERROR_MARKS: Final[tuple[str, ...]] = (
    "API_KEY_INVALID",
    "API key not valid",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "Invalid API key",
)

_MAX_WAV_HEADER_SCAN: Final = 4096
_AUDIO_QUEUE_MAXSIZE: Final = 512


@dataclass(frozen=True, slots=True)
class SttStreamResult:
    """Result of a single streaming STT transcription."""

    text: str
    language: str | None = None
    latency_ms: float = 0.0
    connect_ms: float = 0.0
    vocab_count: int = 0
    model: str = ""


class SttProvider(Protocol):
    """Protocol implemented by Smart Assist streaming STT backends."""

    @property
    def provider_key(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def async_transcribe(
        self,
        audio_stream: AsyncIterable[bytes],
        *,
        sample_rate: int = 16000,
        custom_vocabulary: Sequence[str] = (),
        on_partial: Callable[[str], None] | None = None,
    ) -> SttStreamResult: ...

    async def async_validate(self) -> None: ...

    async def async_close(self) -> None: ...


class _WavHeaderStripper:
    """Pass raw PCM through with zero delay, or strip a leading RIFF/WAVE header.

    Also preserves 2-byte (16-bit mono PCM) sample alignment across arbitrary
    chunk boundaries so base64 frames never split a sample in half.
    """

    def __init__(self) -> None:
        self._header_decided = False
        self._header_buf = bytearray()
        self._odd_byte = b""

    def feed(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""

        if not self._header_decided:
            self._header_buf.extend(chunk)
            if len(self._header_buf) < 4:
                if b"RIFF".startswith(bytes(self._header_buf)):
                    return b""
                self._header_decided = True
                pcm = bytes(self._header_buf)
                self._header_buf.clear()
                return self._align(pcm)

            if not self._header_buf.startswith(b"RIFF"):
                self._header_decided = True
                pcm = bytes(self._header_buf)
                self._header_buf.clear()
                return self._align(pcm)

            if len(self._header_buf) < 12:
                return b""

            if self._header_buf[8:12] != b"WAVE":
                self._header_decided = True
                pcm = bytes(self._header_buf)
                self._header_buf.clear()
                return self._align(pcm)

            # Walk RIFF subchunks until 'data' header (8 bytes) is complete.
            offset = 12
            buf_len = len(self._header_buf)
            while offset + 8 <= buf_len:
                chunk_id = bytes(self._header_buf[offset : offset + 4])
                (chunk_size,) = struct.unpack_from("<I", self._header_buf, offset + 4)
                if chunk_id == b"data":
                    self._header_decided = True
                    pcm = bytes(self._header_buf[offset + 8 :])
                    self._header_buf.clear()
                    return self._align(pcm)
                next_offset = offset + 8 + chunk_size + (chunk_size & 1)
                if next_offset > _MAX_WAV_HEADER_SCAN:
                    break
                offset = next_offset

            if buf_len >= _MAX_WAV_HEADER_SCAN:
                self._header_decided = True
                pcm = bytes(self._header_buf)
                self._header_buf.clear()
                return self._align(pcm)
            return b""

        return self._align(chunk)

    def flush(self) -> bytes:
        """Flush any buffered non-RIFF prefix bytes at end-of-stream."""
        out = b""
        if not self._header_decided and self._header_buf:
            self._header_decided = True
            if not self._header_buf.startswith(b"RIFF"):
                out = self._align(bytes(self._header_buf))
            self._header_buf.clear()
        self._odd_byte = b""
        return out

    def _align(self, data: bytes) -> bytes:
        if not data:
            return b""
        if self._odd_byte:
            data = self._odd_byte + data
            self._odd_byte = b""
        if len(data) & 1:
            self._odd_byte = data[-1:]
            data = data[:-1]
        return data


def _is_auth_close(code: int | None, reason: str) -> bool:
    if any(mark in reason for mark in _AUTH_ERROR_MARKS):
        return True
    return code == 1007 and "key" in reason.casefold()


def _decode_ws_json(msg: aiohttp.WSMessage) -> dict[str, Any] | None:
    if msg.type == aiohttp.WSMsgType.TEXT:
        raw = msg.data
    elif msg.type == aiohttp.WSMsgType.BINARY:
        try:
            raw = msg.data.decode("utf-8")
        except UnicodeDecodeError:
            return None
    else:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


class GeminiLiveSttProvider:
    """Real-time STT via Gemini Live Transcribe (`gemini-transcribe-live-1`)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = DEFAULT_GEMINI_STT_MODEL,
        connect_timeout_s: float = DEFAULT_STT_CONNECT_TIMEOUT,
        final_timeout_s: float = DEFAULT_STT_FINAL_TIMEOUT,
        max_duration_s: float = DEFAULT_STT_MAX_DURATION,
        ws_url: str = GEMINI_LIVE_WS_URL,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = (model or "").strip() or DEFAULT_GEMINI_STT_MODEL
        self._connect_timeout_s = max(1.0, float(connect_timeout_s))
        self._final_timeout_s = max(1.0, float(final_timeout_s))
        self._max_duration_s = max(5.0, float(max_duration_s))
        self._ws_url = ws_url

    @property
    def provider_key(self) -> str:
        return STT_PROVIDER_GEMINI

    @property
    def model(self) -> str:
        return self._model

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._api_key}

    def _setup_payload(self, custom_vocabulary: Sequence[str]) -> dict[str, Any]:
        transcription_cfg: dict[str, Any] = {
            "languageCodes": [],
            "mode": "VERBATIM",
        }
        if custom_vocabulary:
            transcription_cfg["customVocabulary"] = list(custom_vocabulary)
        return {
            "setup": {
                "model": f"models/{self._model}",
                "generationConfig": {"responseModalities": ["TEXT"]},
                "inputAudioTranscription": transcription_cfg,
            }
        }

    async def _connect_and_setup(
        self,
        custom_vocabulary: Sequence[str],
    ) -> tuple[aiohttp.ClientWebSocketResponse, float]:
        t0 = time.monotonic()
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    self._ws_url,
                    headers=self._headers(),
                    heartbeat=20.0,
                ),
                timeout=self._connect_timeout_s,
            )
        except TimeoutError as err:
            raise ProviderUnavailableError(
                "Timed out connecting to Gemini Live STT"
            ) from err
        except aiohttp.WSServerHandshakeError as err:
            if err.status in (401, 403):
                raise ProviderAuthError(
                    f"Gemini Live STT authentication failed (HTTP {err.status})"
                ) from err
            raise ProviderUnavailableError(
                f"Gemini Live STT handshake failed (HTTP {err.status})"
            ) from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(
                f"Gemini Live STT connection error: {err}"
            ) from err

        try:
            await ws.send_json(self._setup_payload(custom_vocabulary))
            remaining = max(0.5, self._connect_timeout_s - (time.monotonic() - t0))
            msg = await asyncio.wait_for(ws.receive(), timeout=remaining)
        except TimeoutError as err:
            await ws.close()
            raise ProviderUnavailableError(
                "Timed out waiting for Gemini Live STT setup confirmation"
            ) from err
        except aiohttp.ClientError as err:
            await ws.close()
            raise ProviderUnavailableError(
                f"Gemini Live STT setup failed: {err}"
            ) from err

        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.ERROR,
        ):
            code = msg.data if isinstance(msg.data, int) else ws.close_code
            reason = str(msg.extra or "")
            await ws.close()
            if _is_auth_close(code, reason):
                raise ProviderAuthError(reason or f"WebSocket closed ({code})")
            raise ProviderUnavailableError(
                f"Gemini Live STT rejected setup ({code}): {reason}"
            )

        data = _decode_ws_json(msg)
        if not data or "setupComplete" not in data:
            await ws.close()
            raise ProviderUnavailableError(
                f"Unexpected Gemini Live STT setup response: {data!r}"
            )

        connect_ms = round((time.monotonic() - t0) * 1000, 1)
        return ws, connect_ms

    async def async_validate(self) -> None:
        """Verify Gemini API key and Live Transcribe model availability."""
        if not self._api_key.strip():
            raise ProviderAuthError("Gemini API key is required for STT")
        ws, _ = await self._connect_and_setup(())
        await ws.close()

    async def async_transcribe(
        self,
        audio_stream: AsyncIterable[bytes],
        *,
        sample_rate: int = 16000,
        custom_vocabulary: Sequence[str] = (),
        on_partial: Callable[[str], None] | None = None,
    ) -> SttStreamResult:
        """Stream raw PCM (or WAV) audio to Gemini Live Transcribe."""
        if not self._api_key.strip():
            raise ProviderAuthError("Gemini API key is required for STT")

        vocab = tuple(custom_vocabulary)
        mime_type = f"audio/pcm;rate={sample_rate}"
        # ~100 ms per frame (3,200 bytes at 16 kHz / 1,600 bytes at 8 kHz).
        target_chunk_bytes = max(320, (sample_rate * 2) // 10)

        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=_AUDIO_QUEUE_MAXSIZE
        )
        reader_error: BaseException | None = None

        async def _drain_audio() -> None:
            nonlocal reader_error
            stripper = _WavHeaderStripper()
            try:
                async for raw_chunk in audio_stream:
                    pcm = stripper.feed(raw_chunk)
                    if pcm:
                        await audio_queue.put(pcm)
                tail = stripper.flush()
                if tail:
                    await audio_queue.put(tail)
            except asyncio.CancelledError:
                raise
            except Exception as err:
                reader_error = err
            finally:
                with contextlib.suppress(asyncio.QueueFull):
                    audio_queue.put_nowait(None)

        # Start draining audio concurrently so no opening syllables are dropped
        # during the WebSocket handshake + setup round-trip.
        reader_task = asyncio.create_task(_drain_audio())
        ws: aiohttp.ClientWebSocketResponse | None = None
        recv_task: asyncio.Task[None] | None = None

        try:
            ws, connect_ms = await self._connect_and_setup(vocab)

            finals: list[str] = []
            detected_language: str | None = None
            last_interim = ""
            audio_done = asyncio.Event()
            turn_done = asyncio.Event()
            speech_started = asyncio.Event()
            resumed_speech = asyncio.Event()
            stop_sending = asyncio.Event()
            pending_speech = False
            last_finalized_at: float | None = None
            ws_error: Exception | None = None

            async def _receive_loop() -> None:
                nonlocal detected_language, last_interim
                nonlocal last_finalized_at, pending_speech, ws_error
                assert ws is not None
                try:
                    async for msg in ws:
                        if msg.type in (
                            aiohttp.WSMsgType.TEXT,
                            aiohttp.WSMsgType.BINARY,
                        ):
                            data = _decode_ws_json(msg)
                            if not data:
                                continue

                            va = data.get("voiceActivity")
                            if isinstance(va, dict):
                                va_type = va.get("type")
                                if va_type == "ACTIVITY_START":
                                    pending_speech = True
                                    speech_started.set()
                                    if last_finalized_at is not None:
                                        resumed_speech.set()
                                elif va_type == "ACTIVITY_END":
                                    pending_speech = False
                                    last_finalized_at = time.monotonic()
                                    if audio_done.is_set() and finals:
                                        turn_done.set()
                                        break

                            sc = data.get("serverContent")
                            if not isinstance(sc, dict):
                                continue

                            interim = sc.get("interimInputTranscription")
                            if isinstance(interim, dict):
                                interim_text = str(interim.get("text") or "").strip()
                                if interim_text:
                                    pending_speech = True
                                    speech_started.set()
                                    if last_finalized_at is not None:
                                        resumed_speech.set()
                                    if interim_text != last_interim:
                                        last_interim = interim_text
                                        if on_partial is not None:
                                            on_partial(interim_text)

                            inp = sc.get("inputTranscription")
                            if isinstance(inp, dict):
                                seg = str(inp.get("text") or "").strip()
                                if seg:
                                    finals.append(seg)
                                    speech_started.set()
                                lang = inp.get("languageCode")
                                if isinstance(lang, str) and lang:
                                    detected_language = lang

                            if sc.get("turnComplete") or sc.get("generationComplete"):
                                pending_speech = False
                                last_finalized_at = time.monotonic()
                                if audio_done.is_set():
                                    turn_done.set()
                                    break
                        elif msg.type in (
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.CLOSING,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            code = (
                                msg.data if isinstance(msg.data, int) else ws.close_code
                            )
                            reason = str(msg.extra or "")
                            if _is_auth_close(code, reason):
                                ws_error = ProviderAuthError(
                                    reason or f"WebSocket closed ({code})"
                                )
                            elif not finals:
                                ws_error = ProviderUnavailableError(
                                    f"Gemini Live STT closed early ({code}): {reason}"
                                )
                            stop_sending.set()
                            turn_done.set()
                            break
                except asyncio.CancelledError:
                    raise
                except aiohttp.ClientError as err:
                    ws_error = ProviderUnavailableError(
                        f"Gemini Live STT receive error: {err}"
                    )
                    stop_sending.set()
                    turn_done.set()
                finally:
                    turn_done.set()

            recv_task = asyncio.create_task(_receive_loop())

            pending = bytearray()
            total_pcm_bytes = 0
            stream_started = time.monotonic()

            async def _send_pcm(buf: bytes) -> None:
                nonlocal total_pcm_bytes
                assert ws is not None
                if not buf or stop_sending.is_set() or ws.closed:
                    return
                total_pcm_bytes += len(buf)
                await ws.send_json(
                    {
                        "realtimeInput": {
                            "audio": {
                                "data": base64.b64encode(buf).decode("ascii"),
                                "mimeType": mime_type,
                            }
                        }
                    }
                )

            # Drain audio queue and stream ~100 ms PCM frames until EOF or cap.
            while not stop_sending.is_set():
                elapsed = time.monotonic() - stream_started
                remaining_budget = self._max_duration_s - elapsed
                if remaining_budget <= 0:
                    _LOGGER.warning(
                        "Gemini Live STT hit max stream duration (%.1fs); finalizing",
                        self._max_duration_s,
                    )
                    break

                try:
                    item = await asyncio.wait_for(
                        audio_queue.get(), timeout=min(remaining_budget, 1.0)
                    )
                except TimeoutError:
                    if reader_task.done() and audio_queue.empty():
                        break
                    continue

                if item is None:
                    break

                pending.extend(item)
                while len(pending) >= target_chunk_bytes and not stop_sending.is_set():
                    frame = bytes(pending[:target_chunk_bytes])
                    del pending[:target_chunk_bytes]
                    try:
                        await _send_pcm(frame)
                    except aiohttp.ClientError:
                        stop_sending.set()
                        break

            # Flush any trailing audio bytes before signaling end of stream.
            if pending and not stop_sending.is_set():
                with contextlib.suppress(aiohttp.ClientError):
                    await _send_pcm(bytes(pending))
                pending.clear()

            if reader_error is not None:
                raise ProviderUnavailableError(
                    f"Audio input stream failed: {reader_error}"
                ) from reader_error

            if total_pcm_bytes == 0:
                if ws_error is not None:
                    raise ws_error
                return SttStreamResult(
                    text="",
                    language=detected_language,
                    latency_ms=0.0,
                    connect_ms=connect_ms,
                    vocab_count=len(vocab),
                    model=self._model,
                )

            t_end_audio = time.monotonic()
            audio_done.set()

            if not stop_sending.is_set() and not ws.closed:
                with contextlib.suppress(aiohttp.ClientError):
                    await ws.send_json({"realtimeInput": {"audioStreamEnd": True}})

            # Wait for finalization smartly:
            # 1. If Gemini already finalized the utterance (ACTIVITY_END /
            #    generationComplete) >=400 ms ago during trailing silence and no
            #    new speech started, return immediately (0 ms wait!). If finalized
            #    very recently (<400 ms), allow a tiny 250 ms grace check in case a
            #    late resumed ACTIVITY_START/turnComplete is already in flight.
            # 2. If Gemini has active speech (pending_speech) or saw speech with
            #    no final yet, wait up to final_timeout_s for turnComplete.
            # 3. If no speech was ever detected (pure silence / accidental wake),
            #    wait a brief grace window for any late tail word, then return "".
            if finals and not pending_speech:
                since_final = (
                    time.monotonic() - last_finalized_at
                    if last_finalized_at is not None
                    else 1.0
                )
                if since_final < 0.4 and not turn_done.is_set():
                    turn_wait = asyncio.create_task(turn_done.wait())
                    resume_wait = asyncio.create_task(resumed_speech.wait())
                    try:
                        done, pending_tasks = await asyncio.wait(
                            {turn_wait, resume_wait},
                            timeout=min(self._final_timeout_s, 0.25),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for pt in pending_tasks:
                            pt.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await pt
                        if resume_wait in done and not turn_done.is_set():
                            remaining_s = max(
                                0.1,
                                self._final_timeout_s - (time.monotonic() - t_end_audio),
                            )
                            with contextlib.suppress(TimeoutError):
                                await asyncio.wait_for(
                                    turn_done.wait(), timeout=remaining_s
                                )
                    finally:
                        for t in (turn_wait, resume_wait):
                            if not t.done():
                                t.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await t
            elif pending_speech or speech_started.is_set():
                if not turn_done.is_set():
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            turn_done.wait(), timeout=self._final_timeout_s
                        )
            elif not turn_done.is_set():
                grace_s = min(self._final_timeout_s, 0.75)
                turn_wait = asyncio.create_task(turn_done.wait())
                speech_wait = asyncio.create_task(speech_started.wait())
                try:
                    done, pending_tasks = await asyncio.wait(
                        {turn_wait, speech_wait},
                        timeout=grace_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for pt in pending_tasks:
                        pt.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await pt
                    if speech_wait in done and not turn_done.is_set():
                        remaining_s = max(
                            0.1, self._final_timeout_s - (time.monotonic() - t_end_audio)
                        )
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(turn_done.wait(), timeout=remaining_s)
                finally:
                    for t in (turn_wait, speech_wait):
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await t

            if ws_error is not None and not finals:
                raise ws_error

            if (
                (pending_speech or speech_started.is_set())
                and not turn_done.is_set()
                and not finals
            ):
                raise ProviderUnavailableError(
                    "Timed out waiting for Gemini Live STT final transcript"
                )

            final_text = " ".join(finals).strip()
            latency_ms = round((time.monotonic() - t_end_audio) * 1000, 1)
            return SttStreamResult(
                text=final_text,
                language=detected_language,
                latency_ms=latency_ms,
                connect_ms=connect_ms,
                vocab_count=len(vocab),
                model=self._model,
            )
        finally:
            if not reader_task.done():
                reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader_task

            if recv_task is not None:
                if not recv_task.done():
                    recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await recv_task

            if ws is not None and not ws.closed:
                with contextlib.suppress(Exception):
                    await ws.close()

    async def async_close(self) -> None:
        return


def _sanitize_sarvam_keyterms(custom_vocabulary: Sequence[str]) -> list[str]:
    """Sanitize vocabulary for Sarvam keyterms (<=50 items, <=64 chars, no commas)."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in custom_vocabulary:
        if len(out) >= SARVAM_MAX_KEYTERMS:
            break
        cleaned = " ".join(raw.replace(",", " ").split()).strip()
        if len(cleaned) < 2 or len(cleaned) > SARVAM_MAX_KEYTERM_LEN:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


class SarvamLiveSttProvider:
    """Real-time STT via Sarvam Saaras v4 Realtime WebSocket (`saaras:v4`)."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        api_key: str,
        model: str = DEFAULT_SARVAM_STT_MODEL,
        connect_timeout_s: float = DEFAULT_STT_CONNECT_TIMEOUT,
        final_timeout_s: float = DEFAULT_STT_FINAL_TIMEOUT,
        max_duration_s: float = DEFAULT_STT_MAX_DURATION,
        ws_url: str = SARVAM_LIVE_WS_URL,
    ) -> None:
        self._session = session
        self._api_key = api_key
        self._model = (model or "").strip() or DEFAULT_SARVAM_STT_MODEL
        self._connect_timeout_s = max(1.0, float(connect_timeout_s))
        self._final_timeout_s = max(1.0, float(final_timeout_s))
        self._max_duration_s = max(5.0, float(max_duration_s))
        self._ws_url = ws_url

    @property
    def provider_key(self) -> str:
        return STT_PROVIDER_SARVAM

    @property
    def model(self) -> str:
        return self._model

    def _headers(self) -> dict[str, str]:
        return {"api-subscription-key": self._api_key}

    def _build_url(self, *, sample_rate: int, keyterms: Sequence[str]) -> str:
        params: dict[str, str] = {
            "model": self._model,
            "language_code": "auto",
            "mode": "codemix",
            "endpointing": "manual",
            "sample_rate": str(sample_rate),
        }
        if keyterms:
            params["keyterms"] = json.dumps(list(keyterms))
        return f"{self._ws_url}?{urlencode(params)}"

    def _raise_sarvam_error(self, data: dict[str, Any]) -> None:
        code = str(data.get("code") or "")
        status = data.get("status_code")
        message = str(data.get("message") or code or "Sarvam STT error")
        if status in (401, 403) or code in _SARVAM_AUTH_CODES:
            raise ProviderAuthError(message)
        raise ProviderUnavailableError(message)

    async def _connect_and_begin(
        self,
        *,
        sample_rate: int,
        keyterms: Sequence[str],
    ) -> tuple[aiohttp.ClientWebSocketResponse, float]:
        t0 = time.monotonic()
        url = self._build_url(sample_rate=sample_rate, keyterms=keyterms)
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    url,
                    headers=self._headers(),
                    heartbeat=20.0,
                ),
                timeout=self._connect_timeout_s,
            )
        except TimeoutError as err:
            raise ProviderUnavailableError(
                "Timed out connecting to Sarvam Live STT"
            ) from err
        except aiohttp.WSServerHandshakeError as err:
            if err.status in (401, 403):
                raise ProviderAuthError(
                    f"Sarvam Live STT authentication failed (HTTP {err.status})"
                ) from err
            raise ProviderUnavailableError(
                f"Sarvam Live STT handshake failed (HTTP {err.status})"
            ) from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(
                f"Sarvam Live STT connection error: {err}"
            ) from err

        try:
            remaining = max(0.5, self._connect_timeout_s - (time.monotonic() - t0))
            msg = await asyncio.wait_for(ws.receive(), timeout=remaining)
        except TimeoutError as err:
            await ws.close()
            raise ProviderUnavailableError(
                "Timed out waiting for Sarvam Live STT session.begin"
            ) from err
        except aiohttp.ClientError as err:
            await ws.close()
            raise ProviderUnavailableError(
                f"Sarvam Live STT session start failed: {err}"
            ) from err

        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.ERROR,
        ):
            code = msg.data if isinstance(msg.data, int) else ws.close_code
            reason = str(msg.extra or "")
            await ws.close()
            if _is_auth_close(code, reason):
                raise ProviderAuthError(reason or f"WebSocket closed ({code})")
            raise ProviderUnavailableError(
                f"Sarvam Live STT closed during setup ({code}): {reason}"
            )

        data = _decode_ws_json(msg)
        if not data:
            await ws.close()
            raise ProviderUnavailableError("Unexpected Sarvam Live STT setup payload")

        event = data.get("event")
        if event == "error":
            await ws.close()
            self._raise_sarvam_error(data)
        if event != "session.begin":
            await ws.close()
            raise ProviderUnavailableError(
                f"Unexpected Sarvam Live STT setup event: {event!r}"
            )

        connect_ms = round((time.monotonic() - t0) * 1000, 1)
        return ws, connect_ms

    async def async_validate(self) -> None:
        """Verify Sarvam API key and Realtime STT model availability."""
        if not self._api_key.strip():
            raise ProviderAuthError("Sarvam API key is required for STT")
        ws, _ = await self._connect_and_begin(sample_rate=16000, keyterms=())
        await ws.close()

    async def async_transcribe(
        self,
        audio_stream: AsyncIterable[bytes],
        *,
        sample_rate: int = 16000,
        custom_vocabulary: Sequence[str] = (),
        on_partial: Callable[[str], None] | None = None,
    ) -> SttStreamResult:
        """Stream raw binary PCM (or WAV) audio to Sarvam Saaras v4 Realtime."""
        if not self._api_key.strip():
            raise ProviderAuthError("Sarvam API key is required for STT")

        keyterms = _sanitize_sarvam_keyterms(custom_vocabulary)
        target_chunk_bytes = max(320, (sample_rate * 2) // 10)

        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(
            maxsize=_AUDIO_QUEUE_MAXSIZE
        )
        reader_error: BaseException | None = None

        async def _drain_audio() -> None:
            nonlocal reader_error
            stripper = _WavHeaderStripper()
            try:
                async for raw_chunk in audio_stream:
                    pcm = stripper.feed(raw_chunk)
                    if pcm:
                        await audio_queue.put(pcm)
                tail = stripper.flush()
                if tail:
                    await audio_queue.put(tail)
            except asyncio.CancelledError:
                raise
            except Exception as err:
                reader_error = err
            finally:
                with contextlib.suppress(asyncio.QueueFull):
                    audio_queue.put_nowait(None)

        reader_task = asyncio.create_task(_drain_audio())
        ws: aiohttp.ClientWebSocketResponse | None = None
        recv_task: asyncio.Task[None] | None = None

        try:
            ws, connect_ms = await self._connect_and_begin(
                sample_rate=sample_rate, keyterms=keyterms
            )

            finals: list[str] = []
            detected_language: str | None = None
            last_interim = ""
            audio_done = asyncio.Event()
            final_done = asyncio.Event()
            stop_sending = asyncio.Event()
            ws_error: Exception | None = None

            async def _receive_loop() -> None:
                nonlocal detected_language, last_interim, ws_error
                assert ws is not None
                try:
                    async for msg in ws:
                        if msg.type in (
                            aiohttp.WSMsgType.TEXT,
                            aiohttp.WSMsgType.BINARY,
                        ):
                            data = _decode_ws_json(msg)
                            if not data:
                                continue
                            event = data.get("event")
                            if event == "transcript.partial":
                                text = str(data.get("text") or "").strip()
                                if text and text != last_interim:
                                    last_interim = text
                                    if on_partial is not None:
                                        on_partial(text)
                            elif event == "transcript.final":
                                text = str(data.get("text") or "").strip()
                                if text:
                                    finals.append(text)
                                lang = data.get("language")
                                if isinstance(lang, str) and lang:
                                    detected_language = lang
                                if audio_done.is_set():
                                    final_done.set()
                                    break
                            elif event == "error":
                                try:
                                    self._raise_sarvam_error(data)
                                except Exception as err:
                                    ws_error = err
                                stop_sending.set()
                                final_done.set()
                                break
                        elif msg.type in (
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.CLOSING,
                            aiohttp.WSMsgType.ERROR,
                        ):
                            code = (
                                msg.data if isinstance(msg.data, int) else ws.close_code
                            )
                            reason = str(msg.extra or "")
                            if _is_auth_close(code, reason):
                                ws_error = ProviderAuthError(
                                    reason or f"WebSocket closed ({code})"
                                )
                            elif not finals:
                                ws_error = ProviderUnavailableError(
                                    f"Sarvam Live STT closed early ({code}): {reason}"
                                )
                            stop_sending.set()
                            final_done.set()
                            break
                except asyncio.CancelledError:
                    raise
                except aiohttp.ClientError as err:
                    ws_error = ProviderUnavailableError(
                        f"Sarvam Live STT receive error: {err}"
                    )
                    stop_sending.set()
                    final_done.set()
                finally:
                    final_done.set()

            recv_task = asyncio.create_task(_receive_loop())

            pending = bytearray()
            total_pcm_bytes = 0
            speech_started = False
            stream_started = time.monotonic()

            async def _send_pcm(buf: bytes) -> None:
                nonlocal total_pcm_bytes, speech_started
                assert ws is not None
                if not buf or stop_sending.is_set() or ws.closed:
                    return
                if not speech_started:
                    await ws.send_json({"event": "speech_start"})
                    speech_started = True
                total_pcm_bytes += len(buf)
                await ws.send_bytes(buf)

            while not stop_sending.is_set():
                elapsed = time.monotonic() - stream_started
                remaining_budget = self._max_duration_s - elapsed
                if remaining_budget <= 0:
                    _LOGGER.warning(
                        "Sarvam Live STT hit max stream duration (%.1fs); finalizing",
                        self._max_duration_s,
                    )
                    break

                try:
                    item = await asyncio.wait_for(
                        audio_queue.get(), timeout=min(remaining_budget, 1.0)
                    )
                except TimeoutError:
                    if reader_task.done() and audio_queue.empty():
                        break
                    continue

                if item is None:
                    break

                pending.extend(item)
                while len(pending) >= target_chunk_bytes and not stop_sending.is_set():
                    frame = bytes(pending[:target_chunk_bytes])
                    del pending[:target_chunk_bytes]
                    try:
                        await _send_pcm(frame)
                    except aiohttp.ClientError:
                        stop_sending.set()
                        break

            if pending and not stop_sending.is_set():
                with contextlib.suppress(aiohttp.ClientError):
                    await _send_pcm(bytes(pending))
                pending.clear()

            if reader_error is not None:
                raise ProviderUnavailableError(
                    f"Audio input stream failed: {reader_error}"
                ) from reader_error

            if total_pcm_bytes == 0:
                if ws_error is not None:
                    raise ws_error
                return SttStreamResult(
                    text="",
                    language=detected_language,
                    latency_ms=0.0,
                    connect_ms=connect_ms,
                    vocab_count=len(keyterms),
                    model=self._model,
                )

            t_end_audio = time.monotonic()
            audio_done.set()

            if not stop_sending.is_set() and not ws.closed:
                with contextlib.suppress(aiohttp.ClientError):
                    await ws.send_json({"event": "speech_end"})
                    await ws.send_json({"event": "flush"})

            if not final_done.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        final_done.wait(), timeout=self._final_timeout_s
                    )

            if ws_error is not None and not finals:
                raise ws_error

            if not final_done.is_set() and not finals:
                raise ProviderUnavailableError(
                    "Timed out waiting for Sarvam Live STT final transcript"
                )

            final_text = " ".join(finals).strip()
            latency_ms = round((time.monotonic() - t_end_audio) * 1000, 1)
            return SttStreamResult(
                text=final_text,
                language=detected_language,
                latency_ms=latency_ms,
                connect_ms=connect_ms,
                vocab_count=len(keyterms),
                model=self._model,
            )
        finally:
            if not reader_task.done():
                reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader_task

            if recv_task is not None:
                if not recv_task.done():
                    recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await recv_task

            if ws is not None and not ws.closed:
                with contextlib.suppress(Exception):
                    await ws.close()

    async def async_close(self) -> None:
        return


def default_stt_model(provider_key: str) -> str:
    """Return the default STT model ID for a provider."""
    if provider_key == STT_PROVIDER_SARVAM:
        return DEFAULT_SARVAM_STT_MODEL
    if provider_key == STT_PROVIDER_GEMINI:
        return DEFAULT_GEMINI_STT_MODEL
    return ""


def build_stt_provider(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    api_key: str,
    model: str | None = None,
) -> SttProvider:
    """Instantiate a configured Smart Assist STT provider."""
    if provider_key == STT_PROVIDER_SARVAM:
        return SarvamLiveSttProvider(
            session,
            api_key=api_key,
            model=(model or "").strip() or DEFAULT_SARVAM_STT_MODEL,
        )
    if provider_key == STT_PROVIDER_GEMINI:
        return GeminiLiveSttProvider(
            session,
            api_key=api_key,
            model=(model or "").strip() or DEFAULT_GEMINI_STT_MODEL,
        )
    raise ValueError(f"Unsupported STT provider: {provider_key}")


async def async_validate_stt(
    session: aiohttp.ClientSession,
    *,
    provider_key: str,
    api_key: str,
    model: str | None = None,
) -> None:
    """Validate STT credentials and model with a lightweight WS setup probe."""
    provider = build_stt_provider(
        session,
        provider_key=provider_key,
        api_key=api_key,
        model=model,
    )
    try:
        await provider.async_validate()
    finally:
        await provider.async_close()
