from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence, Set
from enum import Enum
from threading import RLock
from typing import Any

DEFAULT_LIVE_REVIEW_TRACE_EVENT_LIMIT = 16
_MAX_JSON_DEPTH = 8


class LiveReviewLifecycleTrace:
    """Keep a small, dependency-free trace of Live Review lifecycle events.

    The trace deliberately stores only recent transitions. It is intended to be
    cheap enough to leave enabled and safe to snapshot while a session is being
    torn down. Values supplied as event details are copied into a JSON-safe form
    when they are recorded, so a diagnostic renderer cannot accidentally retain
    Anki or runtime objects.
    """

    def __init__(
        self,
        max_events: int = DEFAULT_LIVE_REVIEW_TRACE_EVENT_LIMIT,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        normalized_limit = int(max_events)
        if normalized_limit < 1:
            raise ValueError("max_events must be at least 1")
        self._max_events = normalized_limit
        self._clock = clock or time.monotonic
        self._lock = RLock()
        self._events: deque[dict[str, Any]] = deque(maxlen=normalized_limit)
        self._phase = "inactive"
        self._maximum_minimum_retention_extra = 0.0
        self._recorded_event_count = 0
        self._started_at = 0.0
        self.reset()

    def reset(self, *, phase: str = "inactive") -> None:
        """Clear the previous session and begin a new trace in ``phase``."""

        with self._lock:
            self._events.clear()
            self._phase = _normalized_label(phase, fallback="inactive")
            self._maximum_minimum_retention_extra = 0.0
            self._recorded_event_count = 0
            self._started_at = float(self._clock())

    def record(
        self,
        event: str,
        *,
        phase: str | None = None,
        minimum_retention_extra: float | None = None,
        **details: Any,
    ) -> None:
        """Record one transition and optionally update the current phase.

        Invalid or non-finite retention-extra values are ignored. This is
        diagnostic instrumentation, so malformed optional data must never be
        able to interrupt a review session.
        """

        with self._lock:
            if phase is not None:
                self._phase = _normalized_label(phase, fallback=self._phase)

            normalized_extra = _finite_nonnegative_float(minimum_retention_extra)
            if normalized_extra is not None:
                self._maximum_minimum_retention_extra = max(
                    self._maximum_minimum_retention_extra,
                    normalized_extra,
                )

            self._recorded_event_count += 1
            entry: dict[str, Any] = {
                "sequence": self._recorded_event_count,
                "elapsed_ms": self._elapsed_ms(),
                "event": _normalized_label(event, fallback="unknown"),
                "phase": self._phase,
            }
            if normalized_extra is not None:
                entry["minimum_retention_extra"] = normalized_extra
            if details:
                entry["details"] = _json_safe(details)
            self._events.append(entry)

    def snapshot(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable diagnostic snapshot."""

        with self._lock:
            events = [_json_safe(event) for event in self._events]
            return {
                "phase": self._phase,
                "maximum_minimum_retention_extra": (
                    self._maximum_minimum_retention_extra
                ),
                "recorded_event_count": self._recorded_event_count,
                "dropped_event_count": max(0, self._recorded_event_count - len(events)),
                "recent_events": events,
            }

    def _elapsed_ms(self) -> float:
        elapsed = max(0.0, float(self._clock()) - self._started_at)
        return round(elapsed * 1_000.0, 3)


def newest_review_bounding_an_answer(
    *,
    card_latest_review_id: object = None,
    checkpoint_last_review_id: object = None,
    raw_collection: bool,
) -> int | None:
    """The newest already-known review that a new Live answer must not be older than.

    Review IDs are the answer times in milliseconds. Every generation needs a
    card's new answer to be newer than that card's last known review. A
    generation that reads the raw collection processes all rows in the order of
    their IDs, so the last processed row of the whole checkpoint bounds every
    answer as well (RWKV-SRS refuses an older one).
    """

    candidates = [card_latest_review_id]
    if raw_collection:
        candidates.append(checkpoint_last_review_id)
    known = [int(value) for value in candidates if isinstance(value, int) and value > 0]
    return max(known) if known else None


def answer_before_processed_review_message(
    *,
    answer_time_ms: int,
    newest_review_id: int | None,
    format_time: Callable[[int], str] | None = None,
) -> str | None:
    """Explain a Live answer that is dated before a review RWKV already holds.

    ``None`` when the clock is not the reason. This is the one cause the user
    can act on: a review synced from a device whose clock runs ahead, or a
    wrong date or time on this device (v2o goal D32).
    """

    if newest_review_id is None or int(answer_time_ms) >= int(newest_review_id):
        return None
    describe = format_time or _local_time_text
    newest = describe(int(newest_review_id))
    gap = _approximate_duration((int(newest_review_id) - int(answer_time_ms)) / 1_000.0)
    return (
        "RWKV Live Session stopped because this answer is dated earlier than a review "
        "RWKV has already processed.\n\n"
        f"That review is dated {newest}. This device's clock read "
        f"{describe(int(answer_time_ms))} when you answered, {gap} earlier. This happens "
        "after syncing a review from a device whose clock runs ahead, or when the date "
        "or time on this device is wrong.\n\n"
        "Anki saved your answer. RWKV processes reviews in the order of their times, so "
        f"a Live Session on this device works again once its clock has passed {newest}."
    )


def _local_time_text(timestamp_ms: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(timestamp_ms) / 1_000.0))


def _approximate_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return "less than a minute"
    for unit, size in (("minute", 60.0), ("hour", 3_600.0), ("day", 86_400.0)):
        limit = {"minute": 90 * 60.0, "hour": 48 * 3_600.0}.get(unit, math.inf)
        if seconds < limit:
            count = max(1, round(seconds / size))
            return f"about {count} {unit}{'' if count == 1 else 's'}"
    raise AssertionError("unreachable")


def _normalized_label(value: object, *, fallback: str) -> str:
    normalized = str(value).strip()
    return normalized or fallback


def _finite_nonnegative_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(normalized):
        return None
    return max(0.0, normalized)


def _json_safe(
    value: Any,
    *,
    depth: int = 0,
    ancestors: frozenset[int] = frozenset(),
) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Enum):
        return _json_safe(value.value, depth=depth, ancestors=ancestors)
    if depth >= _MAX_JSON_DEPTH:
        return "<maximum nesting reached>"

    identity = id(value)
    if identity in ancestors:
        return "<recursive reference>"
    nested_ancestors = ancestors | {identity}

    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(
                item,
                depth=depth + 1,
                ancestors=nested_ancestors,
            )
            for key, item in value.items()
        }
    if isinstance(value, Set):
        normalized = [
            _json_safe(item, depth=depth + 1, ancestors=nested_ancestors)
            for item in value
        ]
        return sorted(normalized, key=repr)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _json_safe(item, depth=depth + 1, ancestors=nested_ancestors)
            for item in value
        ]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    return str(value)
