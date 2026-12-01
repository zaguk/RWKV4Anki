"""Prepare v2o raw-collection history from Anki revlog rows (v2o goal D6, D7, D11).

v2o's rows are every revlog row with ease 1-4 in id order, cram rows included, so
``ReviewData.rows`` stays one-to-one with what RWKV-SRS processes. RWKV-SRS applies
the learn-start rule, cram classification and deleted-card reconstruction itself:
the add-on never trims learning sequences or normalizes filtered reviews for v2o.

Rated rows receive the same per-card metadata as v1/v5o rows (elapsed days, review
counts, prior lapses), so cross-generation metrics compare the same reviews. Cram
rows are recorded with metadata computed from the card's previous rated row but do
not advance it, exactly as if they were absent from the metric history.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from .compact_review_data import (
    PackedProcessReviewRows,
    PackedRevlogRows,
    concatenate_process_review_rows,
    concatenate_revlog_rows,
)
from .review_rows import (
    CardInfo,
    DeckInfo,
    LastReviewInfo,
    ReviewData,
    ReviewRowBuildContext,
    _append_review_values_to_context,
    _card_metadata,
    days_elapsed_for_review,
)
from .review_type_normalization import FilteredReviewNormalizationPolicy
from .v2o_inputs import exact_i64, is_v2o_cram, is_v2o_input_revlog

V2O_HISTORY_GENERATION = "v2o"


def v2o_revlog_retained(
    card_id: int,
    cards: dict[int, CardInfo],
    *,
    exclude_deleted_card_revlogs: bool,
) -> bool:
    """With deleted-card history off, keep only current cards' rows, as v1 does.

    Deleting a card the checkpoint already processed therefore changes the
    history: the checkpoint becomes inconsistent and the user is asked to
    rebuild, or may acknowledge and continue (v2o goal D22, the user's decision,
    replacing D7/D19 for this setting). With the setting on, a deleted card's
    rows stay. RWKV-SRS's history check then fails for the missing card, since
    0.1.2 (its D43), so the user is asked as well; continuing applies the
    deletion as a catalog change (D7).
    """

    return not exclude_deleted_card_revlogs or card_id in cards


def build_v2o_review_data(
    revlogs: Iterable[Any],
    cards: dict[int, CardInfo],
    decks: dict[int, DeckInfo],
    next_day_at: int,
    *,
    exclude_deleted_card_revlogs: bool = True,
    base: ReviewData | None = None,
    context: ReviewRowBuildContext | None = None,
    input_is_chronological: bool = False,
) -> ReviewData:
    """Build (or extend) v2o history from Anki revlog entries.

    ``revlogs`` are export- or query-shaped entries with ``id``, ``cid``,
    ``button_chosen``, ``taken_millis``, ``review_kind``, ``interval``,
    ``last_interval`` and ``ease_factor``. With ``exclude_deleted_card_revlogs``
    only current cards' rows are kept (see ``v2o_revlog_retained``).
    """

    if base is not None and base.history_generation != V2O_HISTORY_GENERATION:
        raise ValueError("v2o history cannot extend a different generation's prepared rows")
    policy = FilteredReviewNormalizationPolicy.disabled()
    retained = (
        entry for entry in revlogs
        if v2o_revlog_retained(
            exact_i64(entry.cid, "card_id"),
            cards,
            exclude_deleted_card_revlogs=exclude_deleted_card_revlogs,
        )
    )
    if not input_is_chronological:
        retained = sorted(retained, key=lambda entry: exact_i64(entry.id, "review_id"))
    if base is not None and context is None:
        context = base.row_build_context
        if context is None:
            raise ValueError("Incremental v2o history requires its source row context")
    updated_context = ReviewRowBuildContext(
        day_offset_origin=context.day_offset_origin if context else None,
        previous_by_card=dict(context.previous_by_card) if context else {},
        previous_review_kind_by_card=dict(context.previous_review_kind_by_card) if context else {},
        positive_day_counts_by_card=dict(context.positive_day_counts_by_card) if context else {},
        prior_lapses_by_card=dict(context.prior_lapses_by_card) if context else {},
        filtered_review_normalization_policy=policy,
        filtered_review_phase_by_card=(
            dict(context.filtered_review_phase_by_card) if context else {}
        ),
    )
    process_rows = PackedProcessReviewRows()
    revlog_rows = PackedRevlogRows()
    last_by_card = {} if base is None else dict(base.last_by_card)
    lapses = {card_id: info.lapse_count for card_id, info in last_by_card.items()}
    latest_by_card: dict[int, tuple[int, int, int]] = {}
    # Each card's newest revlog id, of any ease: a Live Session starts from it
    # instead of scanning every revlog row again.
    latest_revlog_ids = (
        {} if base is None
        else None if base.latest_revlog_id_by_card is None
        else dict(base.latest_revlog_id_by_card)
    )
    metadata_by_card: dict[int, tuple[int | None, int | None, int | None]] = {}
    previous_id = (
        int(base.rows[-1]["review_id"]) if base is not None and len(base.rows) else None
    )
    for source in retained:
        review_id = exact_i64(source.id, "review_id")
        card_id = exact_i64(source.cid, "card_id")
        rating = exact_i64(getattr(source, "button_chosen", 0), "ease")
        taken_millis = exact_i64(getattr(source, "taken_millis", 0), "taken_millis")
        review_kind = exact_i64(getattr(source, "review_kind", 0), "review_kind")
        interval = int(getattr(source, "interval", 0))
        last_interval = int(getattr(source, "last_interval", 0))
        ease_factor = exact_i64(getattr(source, "ease_factor", 0), "ease_factor")
        metadata = metadata_by_card.get(card_id)
        if metadata is None:
            metadata = metadata_by_card[card_id] = _card_metadata(card_id, cards, decks)
        note_id, deck_id, preset_id = metadata
        revlog_rows._append_prepared_values(
            review_id=review_id, card_id=card_id, note_id=note_id, deck_id=deck_id,
            preset_id=preset_id, rating=rating, duration=max(0.0, float(taken_millis)),
            taken_millis=taken_millis, review_kind=review_kind, interval=interval,
            last_interval=last_interval, ease_factor=ease_factor,
            days_elapsed=days_elapsed_for_review(review_id, next_day_at),
        )
        if latest_revlog_ids is not None and review_id > latest_revlog_ids.get(card_id, -1):
            latest_revlog_ids[card_id] = review_id
        if not is_v2o_input_revlog(rating):
            continue
        if previous_id is not None and review_id <= previous_id:
            raise ValueError("v2o revlog rows must have increasing ids")
        previous_id = review_id
        values = dict(
            review_id=review_id, card_id=card_id, note_id=note_id, deck_id=deck_id,
            preset_id=preset_id, rating=rating, taken_millis=taken_millis,
            review_kind=review_kind, interval=interval, last_interval=last_interval,
            ease_factor=ease_factor, next_day_at=next_day_at, is_learning_start=None,
            packed_rows=process_rows,
        )
        if is_v2o_cram(rating, review_kind, ease_factor):
            updated_context = _append_untracked_row(updated_context, values)
            continue
        _row, updated_context, day_offset, elapsed_days = _append_review_values_to_context(
            context=updated_context, **values,
        )
        if rating == 1 and elapsed_days != 0:
            lapses[card_id] = lapses.get(card_id, 0) + 1
        latest_by_card[card_id] = (review_id, day_offset, interval)
    process_rows.seal()
    revlog_rows.seal()
    if updated_context.day_offset_origin is None:
        updated_context = replace(updated_context, day_offset_origin=0)
    for card_id, (review_id, day_offset, interval) in latest_by_card.items():
        last_by_card[card_id] = LastReviewInfo(
            review_id, day_offset, review_id / 1000.0, interval, lapses.get(card_id, 0),
        )
    if base is None:
        complete_rows = process_rows
        complete_revlogs = revlog_rows
    else:
        complete_rows = (
            concatenate_process_review_rows(base.rows, process_rows)
            if isinstance(base.rows, PackedProcessReviewRows)
            else [*base.rows, *process_rows]
        )
        complete_revlogs = concatenate_revlog_rows(base.revlogs, revlog_rows)
    return ReviewData(
        rows=complete_rows,
        revlogs=complete_revlogs,
        cards=cards,
        decks=decks,
        last_by_card=last_by_card,
        next_day_at=next_day_at,
        day_offset_origin=int(updated_context.day_offset_origin or 0),
        filtered_review_normalization_policy=policy,
        row_build_context=updated_context,
        latest_revlog_id_by_card=latest_revlog_ids,
        history_generation=V2O_HISTORY_GENERATION,
    )


def _append_untracked_row(
    context: ReviewRowBuildContext, values: dict[str, Any],
) -> ReviewRowBuildContext:
    """Record a cram row without advancing the card's metric history."""

    card_id = values["card_id"]
    saved = [
        (mapping, card_id in mapping, mapping.get(card_id))
        for mapping in (
            context.previous_by_card,
            context.previous_review_kind_by_card,
            context.positive_day_counts_by_card,
            context.prior_lapses_by_card,
            context.filtered_review_phase_by_card,
        )
    ]
    _row, _updated, _day_offset, _elapsed = _append_review_values_to_context(
        context=context, **values,
    )
    for mapping, present, value in saved:
        if present:
            mapping[card_id] = value
        else:
            mapping.pop(card_id, None)
    # A cram row before any rated row must not fix the day-offset origin either:
    # the returned context is discarded and the original one is kept.
    return context


__all__ = ["V2O_HISTORY_GENERATION", "build_v2o_review_data", "v2o_revlog_retained"]
