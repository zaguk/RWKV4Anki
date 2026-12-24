"""Compare saved Live reviews with another RWKV generation, after the fact.

A Live Session records only the forecasts of the model that scheduled it, and
FSRS's. Another generation's forecast for the same answer needs no recording:
that generation's evaluation cache holds one forecast per review in the
collection's history, each made from every earlier review, keyed by revlog ID,
and a saved Live answer keeps its revlog ID. Live Review History reads those
forecasts into the column FSRS uses, so every table and metric stays the same.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .constants import RETIRED_V2O_MODEL_ID
from .live_review_history import LiveReviewHistoryOverview, LiveReviewHistorySession
from .live_review_stats import (
    LiveRetentionRecord,
    live_probability,
    summarize_live_retention_records,
)
from .model_generation import (
    MODEL_GENERATIONS,
    model_generation_evaluation_incompatibility,
    model_generation_label,
)
from .model_storage import legacy_model_generation
from .progress import ProgressReporter

FSRS_COMPARISON = "fsrs"
FSRS_COMPARISON_LABEL = "FSRS"


@dataclass(frozen=True)
class LiveGenerationPredictions:
    """One generation's forecasts for saved Live answers, by revlog ID."""

    generation: str
    predictions: Mapping[int, float]


@dataclass(frozen=True)
class LiveComparisonResult:
    """Saved sessions with one generation's forecasts in the comparison column."""

    overview: LiveReviewHistoryOverview
    generation: str
    sessions: tuple[LiveReviewHistorySession, ...]


def live_comparison_generations(*, include_deleted_reviews: bool) -> tuple[str, ...]:
    """Generations whose per-review forecasts the current history settings allow.

    Unlike Evaluate, the active generation is offered too: older sessions may
    have been scheduled by another generation, and only the sessions the chosen
    generation scheduled itself are left out.
    """

    return tuple(
        generation
        for generation in MODEL_GENERATIONS
        if model_generation_evaluation_incompatibility(
            generation,
            prediction_mode="per_review",
            include_deleted_reviews=include_deleted_reviews,
        )
        is None
    )


def live_comparison_options(generations: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """Compare with choices: FSRS first, then each generation as Evaluate names it."""

    return (
        (FSRS_COMPARISON, FSRS_COMPARISON_LABEL),
        *(
            (generation, f"RWKV {model_generation_label(generation)}")
            for generation in dict.fromkeys(generations)
            if generation in MODEL_GENERATIONS
        ),
    )


def live_comparison_label(comparison: str) -> str:
    """The short name the tables use for the comparison column."""

    if comparison == FSRS_COMPARISON:
        return FSRS_COMPARISON_LABEL
    return model_generation_label(comparison)


def scheduling_generation(model_id: Any) -> str | None:
    """The generation whose model scheduled a saved session, when known.

    Model IDs name one generation each, as in old flat model directories: a
    current v2o or v3o name is that generation, v3o's replaced weights are
    still v3o's, and any other name is v1's. The
    retired earlier v2o is no current generation, and a removed generation's
    names answer with that generation, which no comparison offers.
    """

    value = str(model_id or "").strip()
    if not value or value == RETIRED_V2O_MODEL_ID:
        return None
    return legacy_model_generation(value)


def pair_live_generation_predictions(
    records: Sequence[LiveRetentionRecord],
    rows: Iterable[Mapping[str, Any]],
    *,
    generation: str,
    progress: ProgressReporter,
) -> LiveGenerationPredictions:
    """Match each saved Live answer to the generation's forecast for it.

    ``rows`` are the generation's evaluation-cache rows for the answers' cards.
    A forecast counts only for the same answer: the same revlog ID and card, and
    the same rating (or, for a record saved without its rating, the same
    outcome). An answer whose history changed since the session, one the
    generation does not score, or a forecast that is not a probability gets
    none, and the tables count it as missing.
    """

    wanted = {int(record.review_id) for record in records}
    cached: dict[int, tuple[int, int, Any]] = {}
    for index, row in enumerate(rows):
        if index % 10_000 == 0:
            progress.check_cancelled()
            progress.update(0, 1, "Matching saved Live reviews")
        review_id = int(row["review_id"])
        if review_id not in wanted:
            continue
        if review_id in cached:
            raise ValueError("Comparison history contains duplicate answers.")
        cached[review_id] = (int(row["card_id"]), int(row["rating"]), row.get("prediction"))
    predictions: dict[int, float] = {}
    for index, record in enumerate(records):
        if index % 10_000 == 0:
            progress.check_cancelled()
        entry = cached.get(int(record.review_id))
        if entry is None:
            continue
        card_id, rating, prediction = entry
        if card_id != int(record.card_id):
            continue
        if record.rating is not None:
            if rating != int(record.rating):
                continue
        elif (rating > 1) != bool(record.remembered):
            continue
        probability = live_probability(prediction)
        if probability is not None:
            predictions[int(record.review_id)] = probability
    progress.update(1, 1, "Matched saved Live reviews")
    return LiveGenerationPredictions(generation=generation, predictions=predictions)


def compare_live_sessions(
    overview: LiveReviewHistoryOverview,
    predictions: LiveGenerationPredictions,
    *,
    progress: ProgressReporter,
) -> LiveComparisonResult:
    """Put the generation's forecasts where FSRS's go, leaving out its own sessions.

    A session the generation scheduled would compare it with itself, so its
    answers keep no comparison forecast and are marked as left out.
    """

    sessions = []
    for index, session in enumerate(overview.sessions):
        progress.check_cancelled()
        progress.update(index, len(overview.sessions), "Preparing the comparison")
        left_out = scheduling_generation(session.model_id) == predictions.generation
        records = tuple(
            replace(
                record,
                fsrs_predicted_retrievability=(
                    None if left_out else predictions.predictions.get(int(record.review_id))
                ),
                comparison_left_out=left_out,
            )
            for record in session.summary.records
        )
        sessions.append(
            replace(
                session,
                summary=summarize_live_retention_records(
                    records,
                    skipped_count=session.summary.skipped_count,
                    progress=progress,
                ),
            )
        )
    progress.update(len(sessions), len(sessions), "Comparison ready")
    return LiveComparisonResult(
        overview=overview,
        generation=predictions.generation,
        sessions=tuple(sessions),
    )


def live_comparison_card_ids(overview: LiveReviewHistoryOverview) -> frozenset[int]:
    """The cards whose cached forecasts a comparison reads."""

    return frozenset(
        int(record.card_id) for session in overview.sessions for record in session.summary.records
    )


def live_comparison_records(
    overview: LiveReviewHistoryOverview,
) -> tuple[LiveRetentionRecord, ...]:
    return tuple(record for session in overview.sessions for record in session.summary.records)
