"""Cached PostgreSQL context with a bounded local fallback during outages."""

from collections import OrderedDict, deque
import logging

from backend.app.memory.short_term import memory_turn, turn_order

logger = logging.getLogger(__name__)


class ConversationContextManager:
    def __init__(self, persistence, settings, memory=None):
        self.persistence = persistence
        self.settings = settings
        self.windows = OrderedDict()
        self.memory = memory

    async def read(self, turn, fallback, *, trace=None):
        """Read durable context off the live audio task, with bounded fallbacks."""
        if trace is not None:
            trace["source"] = "in_process"
        if self.memory is not None:
            try:
                if trace is None:
                    turns = await self.memory.window(turn.session_id)
                else:
                    turns = await self.memory.window(turn.session_id, trace=trace)
                cutoff = turn_order(memory_turn(turn))
                prior = {
                    item["id"]: item for item in turns
                    if item["id"] != str(turn.utterance_id) and turn_order(item) < cutoff
                }
                # Still-queued turns are present in the local snapshot before the cache sees them.
                local = {item["id"]: item for item in fallback if "id" in item}
                local_only = local.keys() - prior.keys()
                prior.update(local)
                fallback = sorted(prior.values(), key=turn_order)[-self.settings.context_window_turns :]
                if trace is not None:
                    trace["local_only_count"] = sum(item["id"] in local_only for item in fallback)
            except Exception:
                if trace is not None:
                    trace["source"] = "in_process"
                    trace["fallback"] = True
                logger.warning("Memory and PostgreSQL unavailable; using bounded local context", exc_info=True)
        if trace is not None:
            trace["turn_ids"] = [item["id"] for item in fallback if "id" in item]
        return [{"mic_id": item["mic_id"], "text": item["text"]} for item in fallback]

    def receive(self, turn):
        """Queue the raw utterance immediately, before classification runs."""
        queued = self.persistence.submit(turn=turn)
        window = self.windows.setdefault(
            turn.session_id, deque(maxlen=self.settings.context_window_turns)
        )
        context = list(window)
        window.append(memory_turn(turn))
        self.windows.move_to_end(turn.session_id)
        while len(self.windows) > self.settings.context_max_sessions:
            self.windows.popitem(last=False)
        return context, queued
