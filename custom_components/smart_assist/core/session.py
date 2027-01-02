"""Rolling multi-turn session memory and persisted Personal Phrase Cache.

The Personal Phrase Cache stores resolved real Home Assistant IDs (never short
handles d1/r1, which shift when entities are added or removed) and validates
every referenced entity/room/floor on lookup so renames or unexposures
auto-invalidate only the affected entry.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from .home_tree import HomeTree
from .schema import AskKind, PlannedOp, parse_planner_output

DEFAULT_SESSION_TTL = timedelta(minutes=5)
MAX_RECENT_TURNS = 4
DEFAULT_PHRASE_CACHE_SIZE = 256
MAX_CACHE_PHRASE_WORDS = 10

_IGNORED_CACHE_PHRASES: frozenset[str] = frozenset(
    {
        "okay nabu",
        "ok nabu",
        "hey nabu",
        "hey jarvis",
        "jarvis",
        "hey mycroft",
        "hey rhasspy",
        "alexa",
        "ok google",
        "hey google",
        "hey siri",
    }
)
_SPACE_RE = re.compile(r"\s+")
_POLITE_EDGE_RE = re.compile(
    r"^(?:(?:please|kindly|hey)\s+)+|(?:\s+(?:please|thanks|thank you))+$",
    re.IGNORECASE,
)


def normalize_utterance(text: str) -> str:
    """Case-fold and strip punctuation while preserving Indic/Unicode combining marks."""
    folded = unicodedata.normalize("NFC", text).casefold()
    cleaned = "".join(
        ch
        if ch.isalnum() or ch.isspace() or unicodedata.category(ch).startswith("M")
        else " "
        for ch in folded
    )
    return _SPACE_RE.sub(" ", cleaned).strip()


def cache_key_phrase(text: str) -> str:
    """Normalize for PhraseCache by also stripping safe leading/trailing polite words."""
    norm = normalize_utterance(text)
    stripped = _POLITE_EDGE_RE.sub("", norm).strip()
    return stripped or norm


@dataclass(frozen=True, slots=True)
class TurnRecord:
    user: str
    reply: str
    rooms: tuple[str, ...] = ()
    entity_ids: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PendingPlan:
    original_utterance: str
    ops: tuple[PlannedOp, ...]
    ask_kind: AskKind
    question: str
    candidates: tuple[str, ...] = ()
    expires_at: datetime = field(
        default_factory=lambda: datetime.now(UTC) + DEFAULT_SESSION_TTL
    )


@dataclass(frozen=True, slots=True)
class ActiveSchedule:
    id: str
    summary: str


@dataclass(slots=True)
class SessionState:
    recent_turns: list[TurnRecord] = field(default_factory=list)
    pending: PendingPlan | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dynamic_payload(
        self,
        *,
        utterance: str,
        heard_in: str | None = None,
        now_label: str | None = None,
        schedules: tuple[ActiveSchedule, ...] = (),
    ) -> dict[str, Any]:
        """Build the small dynamic suffix appended after the cached HomeTree."""
        payload: dict[str, Any] = {}
        if heard_in:
            payload["heard_in"] = heard_in
        if now_label:
            payload["now"] = now_label
        if schedules:
            payload["schedules"] = [{"id": s.id, "s": s.summary} for s in schedules]
        if self.recent_turns:
            payload["turns"] = [
                {
                    "u": t.user,
                    "r": t.reply,
                    **({"rooms": list(t.rooms)} if t.rooms else {}),
                    **({"ids": list(t.entity_ids)} if t.entity_ids else {}),
                }
                for t in self.recent_turns[-MAX_RECENT_TURNS:]
            ]
        if self.pending is not None:
            payload["pending"] = {
                "u": self.pending.original_utterance,
                "kind": self.pending.ask_kind,
                "q": self.pending.question,
                **(
                    {"candidates": list(self.pending.candidates)}
                    if self.pending.candidates
                    else {}
                ),
            }
        payload["utterance"] = utterance
        return payload


class SessionStore:
    """In-memory per-conversation rolling session store with TTL expiry."""

    def __init__(
        self,
        ttl: timedelta = DEFAULT_SESSION_TTL,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._ttl = ttl
        self._clock = clock
        self._sessions: dict[str, SessionState] = {}

    def get(self, conversation_id: str | None) -> SessionState:
        """Return active SessionState (or a fresh empty one if missing/expired)."""
        self._prune()
        if not conversation_id:
            return SessionState(updated_at=self._clock())
        state = self._sessions.get(conversation_id)
        if state is None:
            return SessionState(updated_at=self._clock())
        if state.pending is not None and state.pending.expires_at < self._clock():
            state.pending = None
        return state

    def record_turn(
        self,
        conversation_id: str | None,
        turn: TurnRecord,
        *,
        clear_pending: bool = True,
    ) -> None:
        if not conversation_id:
            return
        now = self._clock()
        state = self._sessions.setdefault(conversation_id, SessionState(updated_at=now))
        state.recent_turns.append(turn)
        if len(state.recent_turns) > MAX_RECENT_TURNS:
            state.recent_turns = state.recent_turns[-MAX_RECENT_TURNS:]
        if clear_pending:
            state.pending = None
        state.updated_at = now

    def set_pending(self, conversation_id: str | None, pending: PendingPlan) -> None:
        if not conversation_id:
            return
        now = self._clock()
        state = self._sessions.setdefault(conversation_id, SessionState(updated_at=now))
        state.pending = pending
        state.updated_at = now

    def clear_pending(self, conversation_id: str | None) -> None:
        if not conversation_id:
            return
        if state := self._sessions.get(conversation_id):
            state.pending = None
            state.updated_at = self._clock()

    def _prune(self) -> None:
        cutoff = self._clock() - self._ttl
        expired = [cid for cid, st in self._sessions.items() if st.updated_at < cutoff]
        for cid in expired:
            del self._sessions[cid]


@dataclass(frozen=True, slots=True)
class CachedEntry:
    """One learned household phrase with real HA IDs and validation metadata."""

    ops: tuple[PlannedOp, ...]
    fingerprint: str | None = None
    ok_reply: str | None = None
    fail_reply: str | None = None


class PhraseCache:
    """Self-accelerating Tier 0 cache of verified, self-contained household phrases.

    Stores resolved real HA IDs (entity_ids, room_ids, floor_ids) and checks
    every referenced ID against the live HomeTree on lookup so topology changes
    invalidate only affected entries. Supports clean JSON serialization for HA
    `.storage` persistence.
    """

    def __init__(self, max_size: int = DEFAULT_PHRASE_CACHE_SIZE) -> None:
        self._max_size = max_size
        self._entries: OrderedDict[tuple[str | None, str], CachedEntry] = OrderedDict()
        self._last_learned: tuple[tuple[str | None, str], float] | None = None

    def __len__(self) -> int:
        return len(self._entries)

    def lookup_entry(
        self,
        fingerprint: str,
        heard_in: str | None,
        utterance: str,
        tree: HomeTree | None = None,
    ) -> CachedEntry | None:
        phrase = cache_key_phrase(utterance)
        # Prefer room-scoped entry (for `heard_in` phrases), then fall back to
        # global (heard_in=None) so explicit phrases work from any satellite!
        keys: list[tuple[str | None, str]] = [(heard_in, phrase)]
        if heard_in is not None:
            keys.append((None, phrase))
        for key in keys:
            entry = self._entries.get(key)
            if entry is None:
                continue
            if tree is not None:
                if not _entry_valid_for_tree(entry.ops, tree):
                    del self._entries[key]
                    continue
            elif entry.fingerprint is not None and entry.fingerprint != fingerprint:
                continue
            self._entries.move_to_end(key)
            return entry
        return None

    def lookup(
        self,
        fingerprint: str,
        heard_in: str | None,
        utterance: str,
        tree: HomeTree | None = None,
    ) -> tuple[PlannedOp, ...] | None:
        entry = self.lookup_entry(fingerprint, heard_in, utterance, tree=tree)
        return entry.ops if entry is not None else None

    def learn(
        self,
        fingerprint: str,
        heard_in: str | None,
        utterance: str,
        ops: tuple[PlannedOp, ...],
        tree: HomeTree | None = None,
        *,
        ok_reply: str | None = None,
        fail_reply: str | None = None,
    ) -> bool:
        """Cache a verified plan only when it is self-contained and unambiguous."""
        phrase = cache_key_phrase(utterance)
        if (
            not phrase
            or phrase in _IGNORED_CACHE_PHRASES
            or len(phrase.split()) > MAX_CACHE_PHRASE_WORDS
            or not ops
            or not _is_cacheable(ops)
        ):
            return False
        canonical_ops = _canonicalize_ops(ops, tree) if tree is not None else ops
        if canonical_ops is None:
            return False
        # Only promote to cross-room (None) when the phrase explicitly names its
        # target or targets a different room than `heard_in`. Protects against
        # Tier 1 resolving `heard_in` into `rooms` while omitting match="heard_in".
        cache_room = (
            heard_in
            if _should_scope_to_heard_in(phrase, canonical_ops, tree, heard_in)
            else None
        )
        key = (cache_room, phrase)
        self._entries[key] = CachedEntry(
            ops=canonical_ops,
            fingerprint=fingerprint,
            ok_reply=ok_reply,
            fail_reply=fail_reply,
        )
        self._entries.move_to_end(key)
        self._last_learned = (key, time.monotonic())
        while len(self._entries) > self._max_size:
            self._entries.popitem(last=False)
        return True

    def forget_recent(self, *, max_age_s: float = 60.0) -> bool:
        """Evict the most recently learned phrase if learned within `max_age_s`."""
        if self._last_learned is None:
            return False
        key, learned_at = self._last_learned
        self._last_learned = None
        if time.monotonic() - learned_at > max_age_s:
            return False
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        self._entries.clear()

    def to_storage(self) -> list[dict[str, Any]]:
        """Serialize cache entries to JSON-safe dicts for HA `.storage`."""
        serialized: list[dict[str, Any]] = []
        for (heard_in, phrase), entry in self._entries.items():
            record: dict[str, Any] = {
                "heard_in": heard_in,
                "phrase": phrase,
                "fingerprint": entry.fingerprint,
                "ops": [_strip_empty(asdict(op)) for op in entry.ops],
            }
            if entry.ok_reply:
                record["ok_reply"] = entry.ok_reply
            if entry.fail_reply:
                record["fail_reply"] = entry.fail_reply
            serialized.append(record)
        return serialized

    def load_storage(self, raw: Any) -> int:
        """Restore valid entries from HA `.storage`, ignoring malformed records."""
        if not isinstance(raw, list):
            return 0
        loaded = 0
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            phrase = item.get("phrase")
            raw_ops = item.get("ops")
            if not isinstance(phrase, str) or not phrase or not isinstance(raw_ops, list):
                continue
            try:
                parsed = parse_planner_output({"lane": "home", "ops": raw_ops})
            except ValueError:
                continue
            if not parsed.ops or not _is_cacheable(parsed.ops):
                continue
            heard_in = item.get("heard_in")
            if heard_in is not None and not isinstance(heard_in, str):
                continue
            fp = item.get("fingerprint")
            ok_r = item.get("ok_reply")
            fail_r = item.get("fail_reply")
            self._entries[(heard_in, phrase)] = CachedEntry(
                ops=parsed.ops,
                fingerprint=fp if isinstance(fp, str) else None,
                ok_reply=ok_r if isinstance(ok_r, str) and ok_r.strip() else None,
                fail_reply=fail_r if isinstance(fail_r, str) and fail_r.strip() else None,
            )
            loaded += 1
        while len(self._entries) > self._max_size:
            self._entries.popitem(last=False)
        return loaded


def _strip_empty(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: cleaned
            for k, v in obj.items()
            if v is not None
            and v != ()
            and v != []
            and (cleaned := _strip_empty(v)) is not None
        }
    if isinstance(obj, list | tuple):
        return [_strip_empty(v) for v in obj]
    return obj


def _canonicalize_ops(
    ops: tuple[PlannedOp, ...], tree: HomeTree
) -> tuple[PlannedOp, ...] | None:
    """Convert ephemeral handles (d1, r1, f1) into stable HA IDs for persistence."""
    converted: list[PlannedOp] = []
    for op in ops:
        ids: list[str] = []
        for k in op.ids:
            ent = tree.resolve_any_entity(k)
            if ent is None:
                return None
            ids.append(ent.entity_id)
        rooms: list[str] = []
        for k in op.rooms:
            rm = tree.resolve_room(k)
            if rm is None:
                return None
            rooms.append(rm.id)
        floors: list[str] = []
        for k in op.floors:
            fl = tree.resolve_floor(k)
            if fl is None:
                return None
            floors.append(fl.id)
        excl_rooms: list[str] = []
        for k in op.excl_rooms:
            rm = tree.resolve_room(k)
            if rm is None:
                return None
            excl_rooms.append(rm.id)
        excl_ids: list[str] = []
        for k in op.excl_ids:
            ent = tree.resolve_any_entity(k)
            if ent is None:
                return None
            excl_ids.append(ent.entity_id)
        converted.append(
            PlannedOp(
                act=op.act,
                ids=tuple(ids),
                rooms=tuple(rooms),
                floors=tuple(floors),
                kinds=op.kinds,
                all_home=op.all_home,
                metric=op.metric,
                excl_rooms=tuple(excl_rooms),
                excl_ids=tuple(excl_ids),
                pct=op.pct,
                temp=op.temp,
                mode=op.mode,
                media=op.media,
                shape=op.shape,
                asked=op.asked,
                match=op.match,
            )
        )
    return tuple(converted)


def _entry_valid_for_tree(ops: tuple[PlannedOp, ...], tree: HomeTree) -> bool:
    """Confirm every referenced HA entity/room/floor is still exposed in HomeTree."""
    for op in ops:
        if any(tree.resolve_any_entity(k) is None for k in op.ids):
            return False
        if any(tree.resolve_room(k) is None for k in op.rooms):
            return False
        if any(tree.resolve_floor(k) is None for k in op.floors):
            return False
        if any(tree.resolve_room(k) is None for k in op.excl_rooms):
            return False
        if any(tree.resolve_any_entity(k) is None for k in op.excl_ids):
            return False
    return True


def _phrase_mentions(padded_phrase: str, name: str) -> bool:
    """Return True when normalized `name` appears as whole words in `padded_phrase`."""
    norm = normalize_utterance(name)
    return bool(norm) and f" {norm} " in padded_phrase


def _entity_has_unique_spoken_name(
    padded_phrase: str,
    entity_id: str,
    tree: HomeTree,
) -> bool:
    """Return True if `padded_phrase` names a globally unique name/alias for entity."""
    ent = tree.resolve_any_entity(entity_id)
    if ent is None:
        return False
    for name in ent.all_names:
        norm = normalize_utterance(name)
        if not norm or f" {norm} " not in padded_phrase:
            continue
        matches = sum(
            1
            for dev in tree.devices
            if any(normalize_utterance(cn) == norm for cn in dev.all_names)
        ) + sum(
            1
            for sen in tree.sensors
            if any(normalize_utterance(cn) == norm for cn in sen.all_names)
        )
        if matches == 1:
            return True
    return False


def _should_scope_to_heard_in(
    phrase: str,
    ops: tuple[PlannedOp, ...],
    tree: HomeTree | None,
    heard_in: str | None,
) -> bool:
    """Return True if a learned phrase must remain scoped to the `heard_in` room."""
    if heard_in is None:
        return False
    if any(op.match == "heard_in" for op in ops):
        return True
    if tree is None:
        return False

    padded_phrase = f" {phrase} "
    heard_room = tree.resolve_room(heard_in)
    heard_room_spoken = heard_room is not None and any(
        _phrase_mentions(padded_phrase, n) for n in heard_room.all_names
    )

    for op in ops:
        if op.all_home or op.floors:
            continue
        op_rooms = set(op.rooms)
        for eid in op.ids:
            if (ent := tree.resolve_any_entity(eid)) is not None and ent.room_id:
                op_rooms.add(ent.room_id)
            else:
                op_rooms.clear()
                break
        if op_rooms != {heard_in}:
            continue
        if heard_room_spoken:
            continue
        if (
            not op.rooms
            and op.ids
            and all(
                _entity_has_unique_spoken_name(padded_phrase, eid, tree) for eid in op.ids
            )
        ):
            continue
        return True

    return False


def _is_cacheable(ops: tuple[PlannedOp, ...]) -> bool:
    """Never cache memory-dependent, phonetic, scheduled, or timer-id ops."""
    for op in ops:
        if op.when is not None or op.timer_id is not None:
            return False
        if op.match in ("memory", "phonetic"):
            return False
        if op.act in ("list_timers", "cancel_timer"):
            return False
    return True
