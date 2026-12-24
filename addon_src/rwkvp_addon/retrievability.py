from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from statistics import mean
from typing import TYPE_CHECKING, Any

from .review_load_policy import active_desired_retention, prediction_below_retention
from .review_rows import ReviewData, prediction_rows_for_card_ids
from .rwkv_curve_predictions import curve_probabilities_for_prediction_rows
from .rwkv_modes import RetrievabilityMode as RetrievabilityMode

if TYPE_CHECKING:
    from .anki_api import DeckRetention


@dataclass(frozen=True)
class CardPrediction:
    card_id: int
    deck_id: int | None
    preset_id: int | None
    retrievability: float
    elapsed_days: float | None = None
    elapsed_seconds: float | None = None
    # The generation cannot predict this card at all (v2o without a retained
    # answer): skipped, but never logged as an invalid prediction.
    unavailable: bool = False
    # The card's row of a Live Session's DR table, when known
    # (``anki_api.deck_retention_by_card``): its own deck's DR in Anki and the
    # deck's saved Same-day DR (None follows DR).
    desired_retention: float | None = None
    same_day_desired_retention: float | None = None


@dataclass(frozen=True)
class RetrievabilitySummary:
    count: int
    average: float | None
    bins: list[tuple[float, float, int]]
    skipped_count: int = 0
    total_count: int = 0
    invalid_predictions: tuple[CardPrediction, ...] = ()
    # Among the predicted cards whose desired retention is known: how many
    # there are, and how many are below it, in all and per bin.
    desired_known_count: int = 0
    below_desired_count: int = 0
    below_desired_bins: list[int] = field(default_factory=list)


def predict_card_retrievability(
    *,
    card_ids: Iterable[int],
    review_data: ReviewData,
    target_timestamp_seconds: float,
    predictor,
    is_available=None,
) -> list[CardPrediction]:
    card_id_list = [int(card_id) for card_id in card_ids]
    rows = prediction_rows_for_card_ids(
        card_id_list,
        review_data,
        target_timestamp_seconds=target_timestamp_seconds,
    )
    available = (
        [True] * len(rows) if is_available is None
        else [bool(is_available(card_id)) for card_id in card_id_list]
    )
    predicted = iter(predictor([row for row, ok in zip(rows, available, strict=True) if ok]))
    predictions: list[CardPrediction] = []
    for card_id, row, ok in zip(card_id_list, rows, available, strict=True):
        predictions.append(
            CardPrediction(
                card_id=card_id,
                deck_id=row.get("deck_id"),
                preset_id=row.get("preset_id"),
                retrievability=float(next(predicted)) if ok else float("nan"),
                elapsed_days=float(row["elapsed_days"]),
                elapsed_seconds=float(row["elapsed_seconds"]),
                unavailable=not ok,
            )
        )
    if next(predicted, None) is not None:
        raise RuntimeError("The predictor returned more values than requested rows.")
    return predictions


def predict_curve_retrievability(
    *,
    card_ids: Iterable[int],
    review_data: ReviewData,
    target_timestamp_seconds: float,
    curves_by_card: dict[int, Any],
    curve_predictor,
) -> list[CardPrediction]:
    card_id_list = [int(card_id) for card_id in card_ids]
    rows = prediction_rows_for_card_ids(
        card_id_list,
        review_data,
        target_timestamp_seconds=target_timestamp_seconds,
    )
    probabilities = curve_probabilities_for_prediction_rows(
        rows,
        curves_by_card=curves_by_card,
        curve_predictor=curve_predictor,
    )
    predictions: list[CardPrediction] = []
    for card_id, row, probability in zip(card_id_list, rows, probabilities, strict=True):
        predictions.append(
            CardPrediction(
                card_id=card_id,
                deck_id=row.get("deck_id"),
                preset_id=row.get("preset_id"),
                retrievability=probability,
                elapsed_days=float(row["elapsed_days"]),
                elapsed_seconds=float(row["elapsed_seconds"]),
            )
        )
    return predictions


def prediction_time_is_allowed(
    selected_timestamp_seconds: float,
    latest_review_timestamp_seconds: float | None,
) -> bool:
    return (
        latest_review_timestamp_seconds is None
        or selected_timestamp_seconds >= latest_review_timestamp_seconds
    )


def retrievability_bin_index(value: float, *, bin_size: float = 0.05) -> int | None:
    if not math.isfinite(value):
        return None
    bin_count = int(round(1.0 / bin_size))
    return min(bin_count - 1, max(0, int(value / bin_size)))


def card_ids_for_retrievability_bin(
    predictions: Iterable[CardPrediction],
    bucket_index: int,
    *,
    bin_size: float = 0.05,
) -> list[int]:
    return [
        int(prediction.card_id)
        for prediction in predictions
        if retrievability_bin_index(prediction.retrievability, bin_size=bin_size)
        == bucket_index
    ]


def with_desired_retention(
    predictions: Iterable[CardPrediction],
    retention_by_card: Mapping[int, DeckRetention],
) -> list[CardPrediction]:
    """Attach each card's DR and Same-day DR; a card without a row keeps None."""

    attached: list[CardPrediction] = []
    for prediction in predictions:
        row = retention_by_card.get(int(prediction.card_id))
        attached.append(
            replace(
                prediction,
                desired_retention=None if row is None else float(row.desired_retention),
                same_day_desired_retention=(
                    None if row is None else row.same_day_desired_retention
                ),
            )
        )
    return attached


def target_retention(prediction: CardPrediction) -> float | None:
    """The DR a Live Session holds the card to at the prediction time.

    Live's rule (``active_desired_retention``): a card last reviewed on the
    prediction's day has its deck's Same-day DR, when the deck has one; every
    other card has its deck's DR.
    """

    desired = prediction.desired_retention
    if desired is None:
        return None
    return active_desired_retention(
        desired,
        prediction.same_day_desired_retention,
        elapsed_days=prediction.elapsed_days,
    )


def has_desired_retention(prediction: CardPrediction) -> bool:
    """Whether the card was predicted and its target retention is known."""

    target = target_retention(prediction)
    return (
        math.isfinite(prediction.retrievability)
        and target is not None
        and math.isfinite(target)
    )


def is_below_desired_retention(prediction: CardPrediction) -> bool:
    """Below its target retention by the rule Live Sessions use: strictly less."""

    target = target_retention(prediction)
    return (
        target is not None
        and has_desired_retention(prediction)
        and prediction_below_retention(prediction.retrievability, target)
    )


def card_ids_below_desired_retention(predictions: Iterable[CardPrediction]) -> list[int]:
    return [
        int(prediction.card_id)
        for prediction in predictions
        if is_below_desired_retention(prediction)
    ]


def card_id_search(card_ids: Iterable[int]) -> str:
    unique_ids: list[int] = []
    seen: set[int] = set()
    for card_id in card_ids:
        card_id = int(card_id)
        if card_id not in seen:
            unique_ids.append(card_id)
            seen.add(card_id)
    return "" if not unique_ids else "cid:" + ",".join(str(card_id) for card_id in unique_ids)


def summarize_retrievability(
    predictions: Iterable[CardPrediction],
    *,
    bin_size: float = 0.05,
) -> RetrievabilitySummary:
    rows = list(predictions)
    if not rows:
        return RetrievabilitySummary(count=0, average=None, bins=[], total_count=0)
    valid_rows = [row for row in rows if math.isfinite(row.retrievability)]
    skipped_rows = [row for row in rows if not math.isfinite(row.retrievability)]
    invalid_rows = tuple(row for row in skipped_rows if not row.unavailable)
    values = [row.retrievability for row in valid_rows]
    bin_count = int(round(1.0 / bin_size))
    counts = [0 for _ in range(bin_count)]
    below_counts = [0 for _ in range(bin_count)]
    for row in valid_rows:
        index = retrievability_bin_index(row.retrievability, bin_size=bin_size)
        assert index is not None
        counts[index] += 1
        if is_below_desired_retention(row):
            below_counts[index] += 1
    bins = [
        (index * bin_size, (index + 1) * bin_size, count)
        for index, count in enumerate(counts)
    ]
    return RetrievabilitySummary(
        count=len(values),
        average=mean(values) if values else None,
        bins=bins,
        skipped_count=len(skipped_rows),
        total_count=len(rows),
        invalid_predictions=invalid_rows,
        desired_known_count=sum(1 for row in valid_rows if has_desired_retention(row)),
        below_desired_count=sum(below_counts),
        below_desired_bins=below_counts,
    )


def filter_predictions(
    predictions: Iterable[CardPrediction],
    allowed_card_ids: Iterable[int],
) -> list[CardPrediction]:
    allowed = {int(card_id) for card_id in allowed_card_ids}
    return [prediction for prediction in predictions if prediction.card_id in allowed]
