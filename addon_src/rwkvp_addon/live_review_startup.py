from __future__ import annotations

import time
from dataclasses import replace

from .dataset_export import (
    load_review_data_for_checkpoint,
    open_checkpoint_runtime_from_load,
)
from .live_review_candidates import (
    LiveReviewCandidateBootstrap,
    build_live_review_candidate_bootstrap,
    predict_live_review_candidates,
)
from .review_rows import checkpoint_scope_cards_for_card_ids
from .rwkv_processing import predict_many_batched


def prepare_live_review_candidates_for_deck(
    col,
    *,
    source_deck_id: int,
    store,
    manager,
    progress,
    target_timestamp_seconds: float | None = None,
    retentions=None,
    same_day_only: bool = False,
    extra_search: str | None = None,
    defer_initial_prediction: bool = False,
) -> LiveReviewCandidateBootstrap:
    progress.update(0, 1, "Finding RWKV Live Session candidates...")
    bootstrap = build_live_review_candidate_bootstrap(
        col,
        source_deck_id=int(source_deck_id),
        retentions=retentions,
        same_day_only=same_day_only,
        extra_search=extra_search,
    )
    progress.update(1, 1, "Found RWKV Live Session candidates.")
    if not bootstrap.candidates:
        return bootstrap

    review_load = load_review_data_for_checkpoint(
        col,
        store,
        manager,
        progress,
        allow_incremental=True,
        allow_persisted_tail_context=True,
    )
    readiness, runtime = open_checkpoint_runtime_from_load(
        manager,
        review_load,
        progress,
        scope_cards=checkpoint_scope_cards_for_card_ids(
            (candidate.card_id for candidate in bootstrap.candidates),
            review_load.review_data,
        ),
    )
    try:
        candidates = bootstrap.candidates
        initial_prediction_deferred = bool(defer_initial_prediction)
        if not initial_prediction_deferred:
            prediction_time = (
                time.time()
                if target_timestamp_seconds is None
                else float(target_timestamp_seconds)
            )
            candidates = predict_live_review_candidates(
                candidates,
                review_data=readiness.review_data,
                target_timestamp_seconds=prediction_time,
                predictor=lambda rows: predict_many_batched(
                    runtime.predict_many,
                    rows,
                    progress,
                    label="Predicting RWKV Live Session candidates",
                    chunk_size=getattr(
                        runtime,
                        "predict_many_progress_chunk_size",
                        None,
                    ),
                ),
            )
    except BaseException:
        runtime.close()
        raise
    return replace(
        bootstrap,
        candidates=candidates,
        review_data=readiness.review_data,
        runtime_session=runtime,
        initial_prediction_deferred=initial_prediction_deferred,
    )


def refresh_live_review_candidates_for_deck(
    col,
    *,
    source_deck_id: int,
    review_data,
    manager,
    progress,
    runtime=None,
    target_timestamp_seconds: float | None = None,
    retentions=None,
    same_day_only: bool = False,
    extra_search: str | None = None,
    defer_prediction: bool = False,
) -> LiveReviewCandidateBootstrap:
    runtime = manager if runtime is None else runtime
    progress.update(0, 1, "Finding RWKV Live Session candidates...")
    bootstrap = build_live_review_candidate_bootstrap(
        col,
        source_deck_id=int(source_deck_id),
        retentions=retentions,
        same_day_only=same_day_only,
        extra_search=extra_search,
    )
    progress.update(1, 1, "Found RWKV Live Session candidates.")
    if not bootstrap.candidates:
        return replace(
            bootstrap,
            review_data=review_data,
            initial_prediction_deferred=bool(defer_prediction),
        )

    candidates = bootstrap.candidates
    if not defer_prediction:
        prediction_time = (
            time.time()
            if target_timestamp_seconds is None
            else float(target_timestamp_seconds)
        )
        candidates = predict_live_review_candidates(
            candidates,
            review_data=review_data,
            target_timestamp_seconds=prediction_time,
            predictor=lambda rows: predict_many_batched(
                runtime.predict_many,
                rows,
                progress,
                label="Rechecking RWKV Live Session candidates",
                chunk_size=getattr(
                    runtime,
                    "predict_many_progress_chunk_size",
                    None,
                ),
            ),
        )
    return replace(
        bootstrap,
        candidates=candidates,
        review_data=review_data,
        initial_prediction_deferred=bool(defer_prediction),
    )
