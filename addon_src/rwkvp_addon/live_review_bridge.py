from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from .anki_api import cid_search, is_filtered_deck
from .curve_reschedule import (
    QUEUE_TYPE_DAY_LEARN_RELEARN,
    QUEUE_TYPE_LEARNING,
    QUEUE_TYPE_REVIEW,
)
from .live_review_engine import (
    LiveAnswerResult,
    LiveAnswerStatus,
    LiveReviewCandidate,
    LiveReviewEngine,
    LiveReviewSettings,
    LiveSelectionStatus,
    LiveUndoStatus,
)
from .live_review_stats import LiveRetentionSummary, summarize_live_retention_records
from .review_load_policy import LIMIT_UNIT_CARDS, LIMIT_UNIT_REVIEWS

LIVE_FILTERED_DECK_NAME = "- RWKV Live Session"
# Anki filtered decks evaluate at most two search terms. One cid per term
# preserves order while leaving one backup card behind the visible card. The
# per-term order is irrelevant because each term can pull at most one fixed card.
LIVE_FILTERED_DECK_ORDER = 0
LIVE_FILTERED_DECK_BUFFER_SIZE = 2
LIVE_FILTERED_DECK_MAX_REFILL_BUILDS = 5


class LiveBridgeStatus(Enum):
    REFILLED = "refilled"
    EMPTY = "empty"
    IGNORED = "ignored"
    PAUSED_FOR_UNDO = "paused_for_undo"
    STOPPED_LIMIT = "stopped_limit"
    TRACKED_DECK_UNAVAILABLE = "tracked_deck_unavailable"


class LiveReviewDeckUndoError(RuntimeError):
    """A Live Session deck mutation could not be joined to Anki's undo history."""


@dataclass(frozen=True)
class LiveBridgeResult:
    status: LiveBridgeStatus
    deck_id: int | None
    selected_card_id: int | None = None
    requested_card_id: int | None = None
    buffered_card_ids: tuple[int, ...] = ()
    skipped_card_ids: tuple[int, ...] = ()
    elapsed_ms: float = 0.0
    merged_undo: bool = False
    reviews_done: int = 0
    transient_processed_review_count: int = 0
    undone_review_id: int | None = None
    undone_card_id: int | None = None
    cards_done: int = 0


@dataclass
class LiveReviewBridgeSession:
    pending_card_ids: list[int] = field(default_factory=list)
    engine: LiveReviewEngine | None = None
    deck_name: str = LIVE_FILTERED_DECK_NAME
    review_limit: int | None = None
    # "reviews" or "cards": what review_limit counts (see LiveReviewSettings).
    limit_unit: str = LIMIT_UNIT_REVIEWS
    filtered_deck_id: int | None = None
    fsrs_comparison_enabled: bool = True
    active: bool = True
    current_card_id: int | None = None
    buffered_card_ids: list[int] = field(default_factory=list)
    reviews_done: int = 0
    cards_done: int = 0
    transient_processed_review_count: int = 0
    refill_latencies_ms: list[float] = field(default_factory=list)
    runtime_session: Any | None = None
    _answered_card_ids_without_engine: set[int] = field(default_factory=set, repr=False)

    @property
    def limit_progress(self) -> int:
        """The count that the session's maximum applies to."""

        return self.cards_done if self.limit_unit == LIMIT_UNIT_CARDS else self.reviews_done

    def review_limit_reached(self) -> bool:
        return self.review_limit is not None and self.limit_progress >= self.review_limit

    @property
    def finishing_same_day_repeats(self) -> bool:
        """Past a card maximum with ∞: only this session's cards come back."""

        return self.engine is not None and self.engine.finishing_same_day_repeats

    def limit_ends_session(self) -> bool:
        return self.review_limit_reached() and not self.finishing_same_day_repeats

    def capture_shown_card(
        self,
        card: Any,
        *,
        fsrs_prediction: float | None = None,
    ) -> bool:
        if not self.active or self.filtered_deck_id is None:
            return False
        card_deck_id = _int_attr(card, "did")
        if card_deck_id != self.filtered_deck_id:
            self.current_card_id = None
            return False
        shown_card_id = _card_id(card)
        if self.current_card_id == shown_card_id:
            # The GUI can explicitly capture an already-loaded card while a
            # delayed question hook for the same display is still pending.
            # Treat that second notification as idempotent so it cannot replace
            # the prediction observed on first display.
            return True
        self.current_card_id = shown_card_id
        if self.engine is not None:
            self.engine.snapshot_shown_candidate(
                self.current_card_id,
                fsrs_prediction=fsrs_prediction,
            )
        return True

    def handle_answered_card(
        self,
        col,
        card: Any,
        _ease: int,
        *,
        review_row: dict[str, Any] | None = None,
        process_review_row: Callable[[dict[str, Any]], tuple[float, Any]] | None = None,
        curve_probability_func: Callable[[Any, float], float] | None = None,
        clock: Callable[[], float] | None = None,
        refresh_predictions_before_refill: Callable[[], Any] | None = None,
        stale_recheck: Callable[[set[int], int], bool] | None = None,
        merge_undo: bool = True,
    ) -> LiveBridgeResult:
        if not self.active:
            return self._result(LiveBridgeStatus.IGNORED)
        if self.current_card_id is None or _card_id(card) != self.current_card_id:
            return self._result(LiveBridgeStatus.IGNORED)
        if not self._tracked_deck_is_usable(col):
            self.active = False
            return self._result(LiveBridgeStatus.TRACKED_DECK_UNAVAILABLE)

        self.current_card_id = None
        answered_card_id = _card_id(card)
        self._forget_buffered_card(answered_card_id)
        answer = self._record_engine_answer(
            answered_card_id,
            review_row=review_row,
        )
        answer_status = answer.status
        if answer_status == LiveAnswerStatus.IGNORED:
            return self._result(LiveBridgeStatus.IGNORED)
        if review_row is not None:
            self._process_answer_review_row(
                review_row,
                process_review_row=process_review_row,
                curve_probability_func=curve_probability_func,
                clock=clock,
            )

        undo_target = latest_undo_step(col) if merge_undo else None

        if answer_status == LiveAnswerStatus.STOPPED_LIMIT or self.limit_ends_session():
            self.active = False
            result = self.empty_live_filtered_deck(col)
            bridge_result = LiveBridgeResult(
                status=LiveBridgeStatus.STOPPED_LIMIT,
                deck_id=result.deck_id,
                elapsed_ms=result.elapsed_ms,
                reviews_done=self.reviews_done,
                cards_done=self.cards_done,
                transient_processed_review_count=self.transient_processed_review_count,
            )
            return _with_merged_undo_if_possible(
                col,
                bridge_result,
                target=undo_target,
                merge_undo=merge_undo,
            )

        self._release_unshown_buffered_cards()
        if refresh_predictions_before_refill is not None:
            refresh_predictions_before_refill()

        result = self.refill_buffer(
            col,
            force_rebuild=True,
            merge_undo_target=undo_target,
            merge_undo=merge_undo,
            stale_recheck=stale_recheck,
        )
        return _with_merged_undo_if_possible(
            col,
            result,
            target=undo_target,
            merge_undo=merge_undo,
        )

    def handle_undo(
        self,
        col,
        *,
        undo_process: Callable[[], int],
        undone_step: int = 0,
        rollback_review: Callable[[int], bool] | None = None,
        readd_candidates: Callable[[tuple[int, ...]], Any] | None = None,
    ) -> LiveBridgeResult:
        """Follow Anki's Undo of an answer, or of an operation such as Bury.

        Anki has put back every card and the Live deck as they were, so the session
        takes the deck over and writes nothing. ``undone_step`` is the number that the
        step had in Anki's undo list. A held key can undo several steps before the
        session hears of the first one.
        """

        if not self.active or self.engine is None:
            return self._result(LiveBridgeStatus.IGNORED)

        undone_review_id = undone_card_id = None
        for review_id in _missing_review_ids(col, reversed(self.engine.undoable_review_ids)):
            undone_review_id = review_id
            undone_card_id = _card_id_for_undoable_review_id(
                self.engine.undoable_review_rows, review_id
            )
            stale = review_id != int(self.engine.undoable_review_ids[-1])
            if not stale:
                undo_process()
            undo = self.engine.record_undo(review_id)
            if stale or undo.status == LiveUndoStatus.PAUSED_STALE:
                self.active = False
                result = self.empty_live_filtered_deck(col)
                return LiveBridgeResult(
                    status=LiveBridgeStatus.PAUSED_FOR_UNDO,
                    deck_id=result.deck_id,
                    elapsed_ms=result.elapsed_ms,
                    reviews_done=self.reviews_done,
                    cards_done=self.cards_done,
                    transient_processed_review_count=(self.transient_processed_review_count),
                    undone_review_id=undone_review_id,
                    undone_card_id=undone_card_id,
                )
            if (
                undo.status == LiveUndoStatus.HANDLED_UNDOABLE
                and rollback_review is not None
                and not rollback_review(review_id)
            ):
                raise RuntimeError(
                    "RWKV could not remove the undone review from its live prediction history."
                )
            self.reviews_done = int(undo.reviews_done)
            self.cards_done = int(undo.cards_done)
            self.current_card_id = None
        latest_step = latest_undo_step(col)
        # Every step after the latest one that is left. If none is left, an operation can
        # still stand: Anki keeps 30 steps, and drops them all after some changes.
        returned = self.engine.record_operations_undone(
            undone_step if latest_step is None else latest_step + 1
        )

        if not self._tracked_deck_is_usable(col):
            self.active = False
            return self._result(LiveBridgeStatus.TRACKED_DECK_UNAVAILABLE)
        if (
            undone_review_id is None
            and not returned
            and set(_live_deck_card_ids(col, self.filtered_deck_id)) == set(self.buffered_card_ids)
        ):
            return self._result(LiveBridgeStatus.IGNORED)
        taken_over = self._take_over_deck(col, returned=returned, readd_candidates=readd_candidates)
        if undone_review_id is None:
            return taken_over
        if taken_over.status == LiveBridgeStatus.IGNORED:
            in_deck = _live_deck_card_ids(col, self.filtered_deck_id)
            raise LiveReviewDeckUndoError(
                f"After Undo the Live deck holds the cards {list(in_deck)}."
            )
        # Redo would bring the answer back without RWKV. An operation that changes
        # nothing makes Anki forget what could be redone.
        col.update_cards([])
        return replace(taken_over, undone_review_id=undone_review_id, undone_card_id=undone_card_id)

    def follow_deck_change(
        self,
        col,
        *,
        refresh_predictions_before_refill: Callable[[], Any] | None = None,
        stale_recheck: Callable[[set[int], int], bool] | None = None,
    ) -> LiveBridgeResult:
        """Fill up the Live deck after an operation such as Bury took a card out.

        The waiting card moves up, and the free place goes to RWKV's next choice. That
        joins the operation's own undo step, so one Undo takes back both. After Redo
        the deck is already filled up, and the session takes it over.
        """

        if not self.active or self.engine is None or self.filtered_deck_id is None:
            return self._result(LiveBridgeStatus.IGNORED)
        in_deck = _live_deck_card_ids(col, self.filtered_deck_id)
        if set(in_deck) == set(self.buffered_card_ids) or not is_filtered_deck(
            col, self.filtered_deck_id
        ):
            return self._result(LiveBridgeStatus.IGNORED)
        undo_step = latest_undo_step(col)
        self.engine.record_cards_taken_out(
            (card_id for card_id in self.buffered_card_ids if card_id not in in_deck),
            undo_step=undo_step,
        )
        if col.undo_status().redo or not set(in_deck) <= set(self.buffered_card_ids):
            return self._take_over_deck(col)

        self.buffered_card_ids = [cid for cid in self.buffered_card_ids if cid in in_deck]
        if self.current_card_id not in in_deck:
            self.current_card_id = None
        if undo_step is None:
            return self._result(LiveBridgeStatus.IGNORED)
        if refresh_predictions_before_refill is not None:
            refresh_predictions_before_refill()
        return self.refill_buffer(
            col,
            merge_undo_target=undo_step,
            merge_undo=True,
            stale_recheck=stale_recheck,
        )

    def _take_over_deck(
        self,
        col,
        *,
        returned: tuple[int, ...] = (),
        readd_candidates: Callable[[tuple[int, ...]], Any] | None = None,
    ) -> LiveBridgeResult:
        """Offer what Anki's Undo or Redo has put into the Live deck."""

        in_deck = _live_deck_card_ids(col, self.filtered_deck_id)
        if (
            not in_deck
            or len(in_deck) > LIVE_FILTERED_DECK_BUFFER_SIZE
            or not self.engine.take_over_buffer(in_deck)
        ):
            # Not a deck this session built, such as one with a changed search.
            return self._result(LiveBridgeStatus.IGNORED)
        self.buffered_card_ids = list(in_deck)
        if self.current_card_id not in in_deck:
            self.current_card_id = None
        if returned and readd_candidates is not None:
            readd_candidates(returned)
        return self._refilled_result([], 0.0)

    def refill_buffer(
        self,
        col,
        *,
        force_rebuild: bool = False,
        merge_undo_target: int | None = None,
        merge_undo: bool = False,
        stale_recheck: Callable[[set[int], int], bool] | None = None,
    ) -> LiveBridgeResult:
        if not self.active:
            return self._result(LiveBridgeStatus.IGNORED)
        if not self._tracked_deck_is_usable(col):
            self.active = False
            return self._result(LiveBridgeStatus.TRACKED_DECK_UNAVAILABLE)

        self._reconcile_buffered_cards(col)
        # Keep already-buffered cards if Anki still has them in the live deck.
        # This can allow one widened-threshold minimum-fill card to remain after
        # the session reaches its minimum review count. That bounded one-card
        # grace is intentional; avoiding it would add extra rebuild churn for a
        # negligible policy gain.
        skipped: list[int] = []
        skipped_set: set[int] = set()
        elapsed_ms = 0.0
        merged_undo = False
        rebuild_count = 0
        stale_recheck_calls = 0
        stale_recheck_checked_card_ids: set[int] = set()
        quiet_refresh_attempt_limit = (
            max(0, int(self.engine.settings.quiet_refresh_attempts))
            if self.engine is not None
            else 0
        )
        # Past a card maximum (∞) the caller's check predicts every same-day
        # repeat of this session's cards, whatever the quiet attempt setting,
        # and EMPTY ends the session: there is no full recheck after it. Check
        # again only after a found card was refused by Anki; each check goes on
        # from the cards already checked. Every found card costs a rebuild, so
        # one check more than the rebuild limit is always enough.
        finishing = self.finishing_same_day_repeats
        stale_recheck_call_limit = (
            LIVE_FILTERED_DECK_MAX_REFILL_BUILDS + 1
            if finishing
            else quiet_refresh_attempt_limit
        )

        while True:
            proposed_card_ids = self._proposed_buffer_card_ids()
            if (
                not proposed_card_ids
                and stale_recheck is not None
                and stale_recheck_calls < stale_recheck_call_limit
            ):
                stale_recheck_calls += 1
                needed_count = LIVE_FILTERED_DECK_BUFFER_SIZE
                if stale_recheck(stale_recheck_checked_card_ids, needed_count):
                    continue
                # A quiet attempt that found nothing still advances the bounded
                # scan through ``stale_recheck_checked_card_ids``. Keep trying
                # until the user-selected attempt budget is exhausted; only then
                # return EMPTY and let the GUI open its visible full recheck.
                if not finishing and stale_recheck_calls < stale_recheck_call_limit:
                    continue
            if not proposed_card_ids:
                break
            if proposed_card_ids == self.buffered_card_ids and not force_rebuild:
                self.refill_latencies_ms.append(elapsed_ms)
                return self._refilled_result(skipped, elapsed_ms)

            started = time.perf_counter()
            rebuild_count += 1
            result = update_live_filtered_deck_with_cards(
                col,
                deck_id=self.filtered_deck_id,
                name=self.deck_name,
                card_ids=proposed_card_ids,
            )
            merged_undo = (
                _merge_undo_entries_if_requested(
                    col,
                    target=merge_undo_target,
                    merge_undo=merge_undo,
                )
                or merged_undo
            )
            self.filtered_deck_id = int(result.id)
            _keep_first_card_first(col, self.filtered_deck_id, proposed_card_ids)
            elapsed_ms += (time.perf_counter() - started) * 1000

            pulled_card_ids: list[int] = []
            rejected_card_ids: list[int] = []
            for candidate_id in proposed_card_ids:
                if _card_is_in_deck(col, candidate_id, self.filtered_deck_id):
                    pulled_card_ids.append(candidate_id)
                else:
                    rejected_card_ids.append(candidate_id)

            self.buffered_card_ids = pulled_card_ids[:LIVE_FILTERED_DECK_BUFFER_SIZE]
            for candidate_id in rejected_card_ids:
                if candidate_id not in skipped_set:
                    skipped.append(candidate_id)
                    skipped_set.add(candidate_id)
                if self.engine is not None:
                    self.engine.mark_card_unavailable(candidate_id)

            if (
                len(self.buffered_card_ids) >= LIVE_FILTERED_DECK_BUFFER_SIZE
                or not rejected_card_ids
            ):
                self.refill_latencies_ms.append(elapsed_ms)
                return self._refilled_result(
                    skipped,
                    elapsed_ms,
                    merged_undo=merged_undo,
                )
            if rebuild_count >= LIVE_FILTERED_DECK_MAX_REFILL_BUILDS:
                self.refill_latencies_ms.append(elapsed_ms)
                if self.buffered_card_ids:
                    return self._refilled_result(
                        skipped,
                        elapsed_ms,
                        merged_undo=merged_undo,
                    )
                break

        self.active = False
        self.refill_latencies_ms.append(elapsed_ms)
        self.empty_live_filtered_deck(col)
        merged_undo = (
            _merge_undo_entries_if_requested(
                col,
                target=merge_undo_target,
                merge_undo=merge_undo,
            )
            or merged_undo
        )
        return LiveBridgeResult(
            status=LiveBridgeStatus.EMPTY,
            deck_id=self.filtered_deck_id,
            skipped_card_ids=tuple(skipped),
            elapsed_ms=elapsed_ms,
            merged_undo=merged_undo,
            reviews_done=self.reviews_done,
            cards_done=self.cards_done,
            transient_processed_review_count=self.transient_processed_review_count,
        )

    def empty_live_filtered_deck(self, col) -> LiveBridgeResult:
        if self.filtered_deck_id is None:
            self.buffered_card_ids = []
            return self._result(LiveBridgeStatus.EMPTY)
        started = time.perf_counter()
        if is_filtered_deck(col, self.filtered_deck_id):
            col.sched.empty_filtered_deck(int(self.filtered_deck_id))
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.buffered_card_ids = []
        self.current_card_id = None
        return LiveBridgeResult(
            status=LiveBridgeStatus.EMPTY,
            deck_id=self.filtered_deck_id,
            elapsed_ms=elapsed_ms,
            reviews_done=self.reviews_done,
            cards_done=self.cards_done,
            transient_processed_review_count=self.transient_processed_review_count,
        )

    def restart_with_candidates(
        self,
        col,
        candidates: list[LiveReviewCandidate],
        *,
        merge_undo_target: int | None = None,
        merge_undo: bool = False,
        candidate_universe_prepared: bool = False,
    ) -> LiveBridgeResult:
        if self.engine is None:
            return self._result(LiveBridgeStatus.EMPTY)
        self.active = True
        self.current_card_id = None
        self.buffered_card_ids = []
        if not candidate_universe_prepared:
            self.engine.replace_candidate_universe(candidates)
        if merge_undo and (
            merge_undo_target is None or not _join_later_steps(col, merge_undo_target)
        ):
            # Another add-on has emptied Anki's undo list since the cards ran out.
            merge_undo_target = latest_undo_step(col)
        result = self.refill_buffer(
            col,
            force_rebuild=True,
            merge_undo_target=merge_undo_target,
            merge_undo=merge_undo,
        )
        return _with_merged_undo_if_possible(
            col,
            result,
            target=merge_undo_target,
            merge_undo=merge_undo,
        )

    def close(self) -> None:
        self.active = False
        self.current_card_id = None
        self.buffered_card_ids = []
        self.pending_card_ids = []
        runtime_session = self.runtime_session
        self.runtime_session = None
        try:
            if self.engine is not None:
                self.engine.close()
        finally:
            close_runtime = getattr(runtime_session, "close", None)
            if close_runtime is not None:
                close_runtime()

    def diagnostics(self, col=None, *, now: float | None = None) -> dict[str, Any]:
        filtered_deck_card_ids: tuple[int, ...] = ()
        if col is not None and self.filtered_deck_id is not None:
            filtered_deck_card_ids = _card_ids_in_deck(
                col,
                self.filtered_deck_id,
                limit=LIVE_FILTERED_DECK_BUFFER_SIZE * 5,
            )
        return {
            "active": bool(self.active),
            "filtered_deck_id": self.filtered_deck_id,
            "deck_name": self.deck_name,
            "review_limit": self.review_limit,
            "limit_unit": self.limit_unit,
            "finishing_same_day_repeats": self.finishing_same_day_repeats,
            "reviews_done": int(self.reviews_done),
            "cards_done": int(self.cards_done),
            "transient_processed_review_count": int(self.transient_processed_review_count),
            "current_card_id": self.current_card_id,
            "buffered_card_ids": [int(card_id) for card_id in self.buffered_card_ids],
            "pending_card_count": len(self.pending_card_ids),
            "pending_card_head": _int_head(self.pending_card_ids),
            "filtered_deck_card_ids": [int(card_id) for card_id in filtered_deck_card_ids],
            "last_refill_latency_ms": (
                self.refill_latencies_ms[-1] if self.refill_latencies_ms else None
            ),
            "engine": self.engine.diagnostics(now=now) if self.engine is not None else None,
        }

    def retention_summary(self) -> LiveRetentionSummary:
        if self.engine is None:
            return summarize_live_retention_records(())
        return self.engine.retention_summary()

    def _release_unshown_buffered_cards(self) -> None:
        if not self.buffered_card_ids:
            return
        released = tuple(self.buffered_card_ids)
        self.buffered_card_ids = []
        if self.engine is not None:
            self.engine.release_unshown_emitted_cards(released)

    def _proposed_buffer_card_ids(self) -> list[int]:
        proposed = list(self.buffered_card_ids)
        needed_count = LIVE_FILTERED_DECK_BUFFER_SIZE - len(proposed)
        if needed_count <= 0:
            return proposed
        excluded = set(proposed)
        if self.engine is not None:
            for card_id in self.engine.ready_queue:
                normalized = int(card_id)
                if normalized in excluded:
                    continue
                proposed.append(normalized)
                excluded.add(normalized)
                if len(proposed) >= LIVE_FILTERED_DECK_BUFFER_SIZE:
                    return proposed
            needed_count = LIVE_FILTERED_DECK_BUFFER_SIZE - len(proposed)
            result = self.engine.next_buffer(needed_count)
            if result.status == LiveSelectionStatus.INACTIVE:
                self.active = False
                return proposed
            if result.status == LiveSelectionStatus.READY:
                for card_id in result.card_ids:
                    normalized = int(card_id)
                    if normalized in excluded:
                        continue
                    proposed.append(normalized)
                    excluded.add(normalized)
            return proposed
        while len(proposed) < LIVE_FILTERED_DECK_BUFFER_SIZE:
            candidate_id = self._next_candidate_excluding(excluded)
            if candidate_id is None:
                break
            proposed.append(candidate_id)
            excluded.add(candidate_id)
        return proposed

    def _next_candidate_excluding(self, excluded: set[int]) -> int | None:
        while self.pending_card_ids:
            candidate_id = int(self.pending_card_ids.pop(0))
            if candidate_id not in excluded:
                return candidate_id
        return None

    def _forget_buffered_card(self, card_id: int) -> bool:
        before = tuple(self.buffered_card_ids)
        self.buffered_card_ids = [
            buffered_id for buffered_id in self.buffered_card_ids if buffered_id != int(card_id)
        ]
        return tuple(self.buffered_card_ids) != before

    def _reconcile_buffered_cards(self, col) -> None:
        if self.filtered_deck_id is None:
            return
        retained: list[int] = []
        for card_id in self.buffered_card_ids:
            if _card_is_in_deck(col, card_id, self.filtered_deck_id):
                retained.append(card_id)
            elif self.engine is not None:
                # A card can disappear from the live filtered deck without being
                # answered, most commonly via bury/suspend. Anki reports that
                # before the next question, and follow_deck_change() sees to it.
                self.engine.mark_card_unavailable(card_id)
        self.buffered_card_ids = retained

    def _record_engine_answer(
        self,
        card_id: int,
        *,
        review_row: dict[str, Any] | None,
    ) -> LiveAnswerResult:
        if self.engine is None:
            self.reviews_done += 1
            self._answered_card_ids_without_engine.add(int(card_id))
            self.cards_done = len(self._answered_card_ids_without_engine)
            return LiveAnswerResult(
                status=LiveAnswerStatus.RECORDED,
                card_id=int(card_id),
                reviews_done=self.reviews_done,
                cards_done=self.cards_done,
            )
        answer = self.engine.record_answer(
            card_id,
            review_row=review_row,
        )
        self.reviews_done = int(answer.reviews_done)
        self.cards_done = int(answer.cards_done)
        return answer

    def _process_answer_review_row(
        self,
        row: dict[str, Any],
        *,
        process_review_row: Callable[[dict[str, Any]], tuple[float, Any]] | None,
        curve_probability_func: Callable[[Any, float], float] | None,
        clock: Callable[[], float] | None,
    ) -> None:
        if process_review_row is None:
            if self.engine is not None:
                self.engine.discard_hot_release(row)
            return
        del clock, curve_probability_func
        process_review_row(dict(row))
        self.transient_processed_review_count += 1
        if self.engine is not None and not self.engine.release_processed_hot_card(row):
            self.engine.discard_hot_release(row)

    def _tracked_deck_is_usable(self, col) -> bool:
        if self.filtered_deck_id is None:
            existing_deck_id = _deck_id_for_name(col, self.deck_name)
            if existing_deck_id is not None:
                if not is_filtered_deck(col, existing_deck_id):
                    raise ValueError(
                        "A normal deck already exists with the RWKV live filtered deck name."
                    )
                self.filtered_deck_id = existing_deck_id
            return True
        return is_filtered_deck(col, self.filtered_deck_id)

    def _result(self, status: LiveBridgeStatus) -> LiveBridgeResult:
        return LiveBridgeResult(
            status=status,
            deck_id=self.filtered_deck_id,
            reviews_done=self.reviews_done,
            cards_done=self.cards_done,
            transient_processed_review_count=self.transient_processed_review_count,
        )

    def _refilled_result(
        self,
        skipped: list[int],
        elapsed_ms: float,
        *,
        merged_undo: bool = False,
    ) -> LiveBridgeResult:
        first_card_id = self.buffered_card_ids[0]
        return LiveBridgeResult(
            status=LiveBridgeStatus.REFILLED,
            deck_id=self.filtered_deck_id,
            selected_card_id=first_card_id,
            requested_card_id=first_card_id,
            buffered_card_ids=tuple(self.buffered_card_ids),
            skipped_card_ids=tuple(skipped),
            elapsed_ms=elapsed_ms,
            merged_undo=merged_undo,
            reviews_done=self.reviews_done,
            cards_done=self.cards_done,
            transient_processed_review_count=self.transient_processed_review_count,
        )


def create_live_review_bridge_with_candidates(
    candidates: list[LiveReviewCandidate],
    *,
    deck_name: str = LIVE_FILTERED_DECK_NAME,
    review_limit: int | None = None,
    settings: LiveReviewSettings | None = None,
    fsrs_comparison_enabled: bool = True,
) -> LiveReviewBridgeSession:
    """Create a bridge without selecting cards or mutating Anki's collection."""

    engine_settings = settings or LiveReviewSettings(review_limit=review_limit)
    if review_limit is not None and engine_settings.review_limit != review_limit:
        engine_settings = replace(engine_settings, review_limit=review_limit)
    engine = LiveReviewEngine.from_candidates(
        candidates,
        settings=engine_settings,
    )
    return LiveReviewBridgeSession(
        engine=engine,
        deck_name=deck_name,
        review_limit=engine_settings.review_limit,
        limit_unit=engine_settings.limit_unit,
        fsrs_comparison_enabled=fsrs_comparison_enabled,
    )


def update_live_filtered_deck_with_card(
    col,
    *,
    deck_id: int | None,
    name: str,
    card_id: int,
):
    return update_live_filtered_deck_with_cards(
        col,
        deck_id=deck_id,
        name=name,
        card_ids=[int(card_id)],
    )


def update_live_filtered_deck_with_cards(
    col,
    *,
    deck_id: int | None,
    name: str,
    card_ids: list[int],
):
    if not card_ids:
        raise ValueError("No cards were selected for the live filtered deck.")
    existing_deck_id = _deck_id_for_name(col, name)
    if deck_id is None and existing_deck_id is not None:
        if not is_filtered_deck(col, existing_deck_id):
            raise ValueError("A normal deck already exists with the RWKV live filtered deck name.")
        deck_id = existing_deck_id

    if deck_id is not None and not is_filtered_deck(col, int(deck_id)):
        raise ValueError("The tracked RWKV live deck is no longer a filtered deck.")

    deck = col.sched.get_or_create_filtered_deck(deck_id=int(deck_id or 0))
    deck.name = name
    deck.allow_empty = True
    del deck.config.search_terms[:]
    term_type = type(deck.config).SearchTerm
    deck.config.search_terms.extend(
        [
            term_type(
                search=cid_search([int(card_id)]),
                limit=1,
                order=LIVE_FILTERED_DECK_ORDER,
            )
            for card_id in card_ids[:LIVE_FILTERED_DECK_BUFFER_SIZE]
        ]
    )
    deck.config.reschedule = True
    return col.sched.add_or_update_filtered_deck(deck)


def _keep_first_card_first(col, deck_id: int, card_ids: list[int]) -> None:
    """Make Anki show the Live deck's first card before the one behind it.

    Only the second card is ever moved, and only within the Live deck: Anki puts
    it back in its own queue, with its own due number, when it leaves the deck.

    Call this after the deck update has joined its undo step. The move joins the
    same step, and Anki's full undo queue then loses no older step to it.
    """
    if len(card_ids) < 2:
        return
    first = _card_in_deck(col, card_ids[0], deck_id)
    second = _card_in_deck(col, card_ids[1], deck_id)
    if first is None or second is None:
        return
    queue, due = _place_behind(first, second, today=int(col.sched.today))
    if (queue, due) == (second.queue, second.due):
        return
    if queue != second.queue and first.queue == queue and _changes_burying(col, first, second):
        return
    undo_step = int(col.undo_status().last_step)
    second.queue, second.due = queue, due
    col.update_cards([second])
    _merge_undo_entries(col, undo_step)


def _place_behind(first: Any, second: Any, *, today: int) -> tuple[int, int]:
    """The queue and due number that put the second card behind the first.

    Anki shows a filtered deck queue by queue: steps of minutes or hours, then
    reviews, then steps of a day or more. Within a queue it goes by due number,
    which holds the card's position in the deck. ``odue`` keeps the real one.

    A second card in an earlier queue would be shown first whatever its number,
    so it waits with the steps of a day or more. Anki itself leaves a card there
    that is buried and unburied during a shorter step. The reviews would not do:
    answering a review buries its siblings among them.

    A card that was due by the day the collection was created (imported with its
    scheduling) gets no position and sorts after every card that has one. The
    second card then takes the next number, unless Anki would not show a card
    with that number today, or ``odue`` is 0 and so does not hold the real one.
    """
    shown_in_order = (QUEUE_TYPE_LEARNING, QUEUE_TYPE_REVIEW, QUEUE_TYPE_DAY_LEARN_RELEARN)
    current_place = (int(second.queue), int(second.due))
    queue, due = current_place
    if first.queue not in shown_in_order[1:] or queue not in shown_in_order:
        return current_place
    if shown_in_order.index(queue) < shown_in_order.index(first.queue):
        queue = QUEUE_TYPE_DAY_LEARN_RELEARN
    if queue == first.queue and due <= first.due:
        due = int(first.due) + 1
        if second.odue == 0 or due > today:
            return current_place
    return queue, due


def _changes_burying(col, first: Any, second: Any) -> bool:
    """Whether Anki would bury other cards if the second one joined the first in the steps of days.

    Anki buries siblings by queue, as the options of the answered card's home deck
    say. An answer to a card with a step of days can bury siblings with such a step
    and reviews, an answer to a review only reviews. No answer buries a card with a
    shorter step, and new cards are treated alike. So an answer to the first card
    could now bury the second, or no longer bury it, and an answer to the second
    could bury a sibling that a review would leave.
    """
    is_review = second.queue == QUEUE_TYPE_REVIEW
    if first.nid == second.nid:
        options = col.decks.config_dict_for_deck_id(first.odid)
        if options["buryInterdayLearning"] != (is_review and options["rev"]["bury"]):
            return True
    return (
        is_review
        and col.decks.config_dict_for_deck_id(second.odid)["buryInterdayLearning"]
        and any(
            card.queue == QUEUE_TYPE_DAY_LEARN_RELEARN
            for card in second.note().cards()
            if card.id != second.id
        )
    )


def _deck_id_for_name(col, name: str) -> int | None:
    try:
        deck_id = col.decks.id_for_name(name)
    except Exception:
        return None
    return int(deck_id) if deck_id else None


def _card_in_deck(col, card_id: int, deck_id: int) -> Any | None:
    try:
        card = col.get_card(int(card_id))
    except Exception:
        return None
    if _int_attr(card, "did") != int(deck_id) or (_int_attr(card, "queue") or 0) < 0:
        return None
    return card


def _card_is_in_deck(col, card_id: int, deck_id: int) -> bool:
    return _card_in_deck(col, card_id, deck_id) is not None


def _int_head(values: list[int] | tuple[int, ...], *, limit: int = 20) -> list[int]:
    return [int(value) for value in values[: int(limit)]]


def _card_id(card: Any) -> int:
    return int(card.id)


def _int_attr(obj: Any, name: str) -> int | None:
    value = getattr(obj, name, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def latest_undo_step(col) -> int | None:
    """The number of the step that Anki's Undo would take back now, if there is one.

    ``undo_status().last_step`` is the last number given out. An operation that
    changed nothing uses one up without leaving a step, and so do Undo, Redo and a
    setting saved in the collection. Other add-ons can do that, or empty Anki's undo
    list, right after an answer: Anki may tell them of it first.
    """

    status = col.undo_status()
    if not status.undo:
        return None
    for step in range(int(status.last_step), 0, -1):
        if _join_later_steps(col, step):  # There are none, so this changes nothing.
            return step
    raise LiveReviewDeckUndoError("RWKV could not find Anki's latest undo entry.")


def _join_later_steps(col, step: int) -> bool:
    """Make one step of this one and all later ones, if Anki still has it."""

    try:
        col.merge_undo_entries(int(step))
    except Exception:
        return False
    return True


def _merge_undo_entries(col, target: int) -> bool:
    try:
        col.merge_undo_entries(int(target))
    except Exception as exc:
        raise LiveReviewDeckUndoError(
            "RWKV could not attach its temporary filtered-deck update to the "
            f"verified Anki undo entry {int(target)}."
        ) from exc
    return True


def _merge_undo_entries_if_requested(
    col,
    *,
    target: int | None,
    merge_undo: bool,
) -> bool:
    return bool(merge_undo and target is not None and _merge_undo_entries(col, int(target)))


def _missing_review_ids(col, review_ids) -> tuple[int, ...]:
    ids = [int(review_id) for review_id in review_ids]
    existing = _existing_review_ids(col, ids) if ids else set()
    return tuple(review_id for review_id in ids if review_id not in existing)


def _card_id_for_undoable_review_id(
    rows: tuple[dict[str, Any], ...],
    review_id: int,
) -> int | None:
    normalized_review_id = int(review_id)
    for row in rows:
        try:
            if int(row["review_id"]) == normalized_review_id:
                return int(row["card_id"])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _existing_review_ids(col, review_ids: list[int]) -> set[int]:
    existing: set[int] = set()
    for chunk in _chunks(review_ids, 500):
        try:
            rows = col.db.list(f"select id from revlog where id in {_sql_id_list(chunk)}")
        except Exception:
            return set(review_ids)
        existing.update(int(row) for row in rows)
    return existing


def _sql_id_list(ids: list[int]) -> str:
    return "(" + ",".join(str(int(value)) for value in ids) + ")"


def _chunks(values: list[int], chunk_size: int):
    for start in range(0, len(values), max(1, int(chunk_size))):
        yield values[start : start + chunk_size]


def _live_deck_card_ids(col, deck_id: int) -> tuple[int, ...]:
    """The Live deck's cards, one more at most than the session puts there."""

    return tuple(
        int(card_id)
        for card_id in col.db.list(
            "select id from cards where did = ? and queue >= 0"
            " order by case queue when 1 then 0 when 2 then 1 else 2 end, due, id limit ?",
            int(deck_id),
            LIVE_FILTERED_DECK_BUFFER_SIZE + 1,
        )
    )


def _card_ids_in_deck(
    col,
    deck_id: int,
    *,
    limit: int,
) -> tuple[int, ...]:
    try:
        rows = col.db.list(
            """
            select id
            from cards
            where did = ?
              and queue >= 0
            order by due, id
            limit ?
            """,
            int(deck_id),
            int(limit),
        )
    except Exception:
        return ()
    return tuple(int(row) for row in rows)


def _with_merged_undo(result: LiveBridgeResult) -> LiveBridgeResult:
    return replace(result, merged_undo=True)


def _with_merged_undo_if_possible(
    col,
    result: LiveBridgeResult,
    *,
    target: int | None,
    merge_undo: bool,
) -> LiveBridgeResult:
    """Undo offers what was done in Anki, never the session's own deck update alone."""

    mergeable_statuses = {
        LiveBridgeStatus.REFILLED,
        LiveBridgeStatus.EMPTY,
        LiveBridgeStatus.STOPPED_LIMIT,
    }
    if result.merged_undo or not merge_undo or result.status not in mergeable_statuses:
        return result
    if target is None:
        # Another add-on has emptied Anki's undo list, so there is no step to join.
        # Saving without an undo entry makes Anki forget the deck update as well.
        col.update_cards([], skip_undo_entry=True)
        return result
    _merge_undo_entries(col, target)
    return _with_merged_undo(result)
