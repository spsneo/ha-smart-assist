"""Conversation entity for Smart Assist."""

from __future__ import annotations

import logging
import re
import time
from typing import Literal

from homeassistant.components import conversation
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import SmartAssistConfigEntry, SmartAssistRuntimeData
from .const import (
    CONF_ALLOW_WHOLE_HOME,
    CONF_PHRASE_CACHE_ENABLED,
    CONF_TIER0_ENABLED,
    CONF_TIER2_WEB_SEARCH,
    DOMAIN,
)
from .core.policy import Decision, PolicyConfig, evaluate
from .core.schema import PlannerOutput, PlanUsage, SchemaError
from .core.session import PendingPlan, TurnRecord
from .core.tier0 import try_fast_path
from .executor import ExecutionReceipt
from .ha_bridge import (
    answer_local_ha_data,
    format_now_label,
    resolve_heard_in,
)
from .providers import (
    ProviderAuthError,
    ProviderError,
    ProviderUnavailableError,
    user_prompt,
)
from .responder import (
    async_respond_cloud_qa,
    async_respond_receipt,
    matched_state_targets,
)

_LOGGER = logging.getLogger(__name__)

# Phrases signaling the user is correcting the previous turn's action so we
# evict any freshly cached phrase from that mistaken turn.
_CORRECTION_RE = re.compile(
    r"\b(?:not the|only the|i (?:just )?asked|i said|i meant|no[, ]+i|wrong)\b",
    re.IGNORECASE,
)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: SmartAssistConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Smart Assist conversation entity."""
    async_add_entities([SmartAssistConversationEntity(config_entry)])


class SmartAssistConversationEntity(conversation.ConversationEntity):
    """Smart Assist Home Assistant conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    def __init__(self, entry: SmartAssistConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Smart Assist",
            model="Hybrid Voice Pipeline",
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return MATCH_ALL

    def _finish(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        *,
        reply: str,
        continue_conversation: bool = False,
        thinking: str | None = None,
    ) -> conversation.ConversationResult:
        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(
                agent_id=user_input.agent_id,
                content=reply,
                thinking_content=thinking,
            )
        )
        result = conversation.async_get_result_from_chat_log(user_input, chat_log)
        return conversation.ConversationResult(
            response=result.response,
            conversation_id=result.conversation_id,
            continue_conversation=continue_conversation or result.continue_conversation,
        )

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        started = time.monotonic()
        runtime: SmartAssistRuntimeData = self._entry.runtime_data
        opts = self._entry.options
        utterance = user_input.text.strip()

        if not utterance:
            return self._finish(
                user_input,
                chat_log,
                reply="How can I help?",
                continue_conversation=True,
            )

        tree, static_prompt = runtime.get_home_tree(self.hass)
        heard_in = resolve_heard_in(
            self.hass, user_input.satellite_id, user_input.device_id
        )
        conv_id = chat_log.conversation_id
        session = runtime.sessions.get(conv_id)
        had_pending = session.pending is not None

        tier0_enabled = bool(opts.get(CONF_TIER0_ENABLED, True))
        phrase_cache_enabled = bool(opts.get(CONF_PHRASE_CACHE_ENABLED, True))
        allow_whole_home = bool(opts.get(CONF_ALLOW_WHOLE_HOME, False))
        web_search = bool(opts.get(CONF_TIER2_WEB_SEARCH, True))

        tier_used = "tier0"
        planner_output: PlannerOutput | None = None
        plan_usage = PlanUsage()
        qa_usage = PlanUsage()
        model_used: str | None = None
        raw_plan: str | None = None

        # 1. Tier 0 conservative fast-path & Personal Phrase Cache
        if tier0_enabled:
            planner_output = try_fast_path(
                utterance,
                tree,
                session,
                phrase_cache=runtime.phrase_cache if phrase_cache_enabled else None,
                heard_in=heard_in,
            )

        # 2. Tier 1 structured planner
        if planner_output is None:
            tier_used = "tier1"
            if not runtime.budget.try_reserve():
                return self._finish(
                    user_input,
                    chat_log,
                    reply="Smart Assist has reached its daily token budget for today.",
                    thinking="Blocked by daily token budget",
                )
            with runtime.budget.reservation() as recorded:
                try:
                    heard_room = tree.resolve_room(heard_in) if heard_in else None
                    dynamic_payload = session.to_dynamic_payload(
                        utterance=utterance,
                        heard_in=heard_room.handle if heard_room is not None else None,
                        now_label=format_now_label(),
                        schedules=runtime.scheduler.to_active_schedules(),
                    )
                    plan_resp = await runtime.planner.plan(
                        static_prompt,
                        user_prompt(dynamic_payload),
                    )
                    planner_output = plan_resp.output
                    plan_usage = plan_resp.usage
                    model_used = plan_resp.model
                    raw_plan = plan_resp.raw_text
                    recorded[0] = plan_usage.input_tokens + plan_usage.output_tokens
                except ProviderAuthError:
                    _LOGGER.warning(
                        "Smart Assist Tier 1 authentication failed; triggering reauth"
                    )
                    self._entry.async_start_reauth(self.hass)
                    return self._finish(
                        user_input,
                        chat_log,
                        reply=(
                            "Smart Assist needs you to re-enter your API key in "
                            "Home Assistant settings."
                        ),
                        thinking="Tier 1 auth error",
                    )
                except (ProviderUnavailableError, ProviderError, SchemaError) as err:
                    _LOGGER.warning("Smart Assist Tier 1 failed: %s", err)
                    return self._finish(
                        user_input,
                        chat_log,
                        reply="I couldn't reach the planner right now. Please try again.",
                        thinking=f"Tier 1 error: {err}",
                    )

        # 3. Deterministic Policy & Verification Gate (ALWAYS runs, even for Tier 0)
        decision: Decision = evaluate(
            planner_output,
            tree,
            session,
            PolicyConfig(allow_whole_home=allow_whole_home),
            heard_in=heard_in,
            utterance=utterance,
        )

        reply = ""
        continue_conv = decision.continue_conversation
        learned_phrase = False
        receipt: ExecutionReceipt | None = None
        touched_rooms: list[str] = []
        touched_eids: list[str] = []
        touched_acts: list[str] = []

        # 4. Execute or respond per verified verdict
        if decision.outcome in ("refuse", "decline", "cancel"):
            reply = decision.reply or "Okay."
            if decision.outcome == "cancel":
                runtime.sessions.clear_pending(conv_id)

        elif decision.outcome == "ask":
            reply = decision.question or "Could you clarify what you meant?"
            continue_conv = True
            runtime.sessions.set_pending(
                conv_id,
                PendingPlan(
                    original_utterance=utterance,
                    ops=decision.pending_ops,
                    ask_kind=decision.ask_kind or "confirm",
                    question=reply,
                    candidates=decision.candidates,
                ),
            )

        elif decision.outcome == "qa":
            if decision.ha_data in ("time", "weather"):
                reply = answer_local_ha_data(self.hass, decision.ha_data)
            else:
                reply = decision.qa_answer or "I'm not sure about that."

        elif decision.outcome == "cloud_qa":
            if decision.ha_data in ("time", "weather"):
                reply = answer_local_ha_data(self.hass, decision.ha_data)
            else:
                qa_provider = runtime.qa
                if qa_provider is not None and runtime.budget.try_reserve(600):
                    with runtime.budget.reservation(600) as qa_rec:
                        reply, qa_usage = await async_respond_cloud_qa(
                            self.hass,
                            utterance,
                            ha_data=decision.ha_data,
                            fallback_answer=decision.qa_answer,
                            qa=qa_provider,
                            web_search=web_search,
                        )
                        qa_rec[0] = qa_usage.input_tokens + qa_usage.output_tokens
                else:
                    reply, qa_usage = await async_respond_cloud_qa(
                        self.hass,
                        utterance,
                        ha_data=decision.ha_data,
                        fallback_answer=decision.qa_answer,
                        qa=None,
                        web_search=False,
                    )

        else:  # "act" or "answer"
            receipt = await runtime.executor.async_execute_decision(
                decision, tree, context=user_input.context
            )
            # Grounded LLM synthesis for sensor summaries (always) and non-trivial
            # Tier 1 state queries (keeps Tier 0 hits at <30 ms / $0!).
            needs_grounded_summary = bool(receipt.readings) and (
                any(op.act == "sensors" and op.shape == "summary" for op in receipt.ops)
                or (tier_used == "tier1" and any(op.act == "state" for op in receipt.ops))
            )
            if needs_grounded_summary and runtime.budget.try_reserve(600):
                with runtime.budget.reservation(600) as qa_rec:
                    reply, continue_conv, qa_usage = await async_respond_receipt(
                        receipt,
                        tree,
                        utterance=utterance,
                        qa=runtime.local_summarizer,
                        ok_reply=decision.ok_reply,
                        fail_reply=decision.fail_reply,
                    )
                    qa_rec[0] = qa_usage.input_tokens + qa_usage.output_tokens
            else:
                reply, continue_conv, qa_usage = await async_respond_receipt(
                    receipt,
                    tree,
                    utterance=utterance,
                    qa=None,
                    ok_reply=decision.ok_reply,
                    fail_reply=decision.fail_reply,
                )

            if (active_state := matched_state_targets(receipt)) is not None:
                matched_eids, matched_rooms = active_state
                touched_eids.extend(matched_eids)
                touched_rooms.extend(matched_rooms)
                touched_acts.extend(op.act for op in decision.ops)
            else:
                for op in decision.ops:
                    touched_rooms.extend(op.rooms)
                    touched_eids.extend(op.entity_ids)
                    touched_acts.append(op.act)

            # If the user is correcting the previous turn, evict any freshly learned
            # phrase (even across a new wake-word conversation_id) so a mistaken
            # mapping never sticks in Personal Phrase Cache.
            if _CORRECTION_RE.search(utterance) and runtime.phrase_cache.forget_recent():
                runtime.schedule_phrase_cache_save()

            # Personal Phrase Cache: learn verified self-contained household phrases.
            if (
                tier_used == "tier1"
                and phrase_cache_enabled
                and not had_pending
                and not decision.skipped_unknown
                and not decision.phonetic_notes
                and not receipt.errors
                and not receipt.schedules_disabled
                and not receipt.cancel_ambiguous
                and all(o.status in ("ok", "already") for o in receipt.outcomes)
                and runtime.phrase_cache.learn(
                    tree.fingerprint,
                    heard_in,
                    utterance,
                    planner_output.ops,
                    tree=tree,
                    ok_reply=planner_output.ok_reply,
                    fail_reply=planner_output.fail_reply,
                )
            ):
                learned_phrase = True
                runtime.schedule_phrase_cache_save()

        # 5. Update rolling session memory & diagnostic trace
        runtime.sessions.record_turn(
            conv_id,
            TurnRecord(
                user=utterance,
                reply=reply,
                rooms=tuple(dict.fromkeys(touched_rooms)),
                entity_ids=tuple(dict.fromkeys(touched_eids)),
                actions=tuple(dict.fromkeys(touched_acts)),
            ),
            clear_pending=decision.outcome != "ask",
        )

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        thinking = f"{tier_used} | {decision.outcome} | {elapsed_ms:.0f} ms"
        if model_used:
            thinking += f" | {model_used}"

        trace_ops = [
            {
                "act": op.act,
                "match": op.match,
                "rooms": list(op.rooms),
                "kinds": list(op.kinds),
                "entity_ids": list(op.entity_ids),
                "temp": op.temp,
                "mode": op.mode,
                "shape": op.shape,
                "asked": op.asked,
                "scheduled": op.when.kind if op.when else None,
                "outcomes": [
                    {
                        "entity_id": o.entity_id,
                        "status": o.status,
                        **({"detail": o.detail} if o.detail else {}),
                    }
                    for o in (receipt.outcomes if receipt is not None else ())
                    if o.op_index == idx
                ],
            }
            for idx, op in enumerate(decision.ops)
        ]
        trace_record = {
            "utterance": utterance,
            "heard_in": heard_in,
            "tier": tier_used,
            "model": model_used,
            "outcome": decision.outcome,
            "reason": decision.reason,
            "learned_phrase": learned_phrase,
            "continue_conversation": continue_conv,
            "latency_ms": elapsed_ms,
            "raw_plan": raw_plan,
            "ops": trace_ops,
            "tokens": {
                "plan_in": plan_usage.input_tokens,
                "plan_out": plan_usage.output_tokens,
                "plan_cached": plan_usage.cached_tokens,
                "qa_in": qa_usage.input_tokens,
                "qa_out": qa_usage.output_tokens,
            },
            "reply": reply,
        }
        runtime.record_trace(trace_record)
        _LOGGER.debug(
            "Smart Assist turn: tier=%s model=%s outcome=%s latency_ms=%.1f "
            "tokens_in=%d cached=%d out=%d learned=%s utterance=%r reply=%r raw_plan=%s",
            tier_used,
            model_used,
            decision.outcome,
            elapsed_ms,
            plan_usage.input_tokens,
            plan_usage.cached_tokens,
            plan_usage.output_tokens,
            learned_phrase,
            utterance,
            reply,
            raw_plan,
        )

        return self._finish(
            user_input,
            chat_log,
            reply=reply,
            continue_conversation=continue_conv,
            thinking=thinking,
        )
