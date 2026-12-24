"""v2o runtime operations: whole-collection rebuilds and catalog updates.

A full v2o build replays the complete collection snapshot with RWKV-SRS
``rebuild_collection``: it reproduces the model's reference inputs exactly,
including the retroactive learn-start rule and whole-snapshot deleted-card
reconstruction. An empty rebuild followed by incremental ``process_many`` does
not: online, a new learning run continues the card (as in v1), while a snapshot
drops the card's earlier rows. On fabricated data with 23 of 300 cards
restarted, predictions differ by up to 0.05 (RWKV-SRS d7294db). The public
facade returns only the row count, so the per-review predictions recorded in
the evaluation cache come from RWKV-SRS's qualification hook
``backends._v2o.rebuild_collection(_return_predictions=True)`` (v2o goal D18).
Its predictions arrive in model-row order and are aligned here with a Python
mirror of the snapshot rule; any count mismatch fails closed.

v3o runs on this path unchanged: it reads the same raw rows and catalog, and
RWKV-SRS derives its creation blocks from the cards table itself (v3o goal D6,
D9).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .prediction_cache import PredictionRecordSet
from .raw_collection import is_raw_collection_model_version
from .v2o_inputs import (
    ANKI_REVLOG_KIND_LEARNING,
    V2oCatalogDelta,
    V2oInputContext,
    is_v2o_counted_revlog,
    is_v2o_cram,
    iter_v2o_raw_values,
)

V2O_MODEL_VERSION = "v2o"


class V2oRebuildAlignmentError(RuntimeError):
    """RWKV-SRS returned predictions that do not match the snapshot's query rows."""


def v2o_snapshot_query_flags(rows: Sequence[Mapping[str, Any]]) -> list[bool]:
    """True for each row that carries a query prediction in a snapshot replay.

    Mirrors RWKV-SRS ``v2o::raw::analyze_snapshot``: rated rows (ease 1-4 with a
    positive ID and card ID, not cram) are grouped by card in (card, id, input
    position) order; a learn start
    is a type-0 rated row that is the card's first rated row or follows a rated
    row of another type. Rows after the card's last learn start are retained
    answers with a query; the learn start itself is answer-only, and rows before
    it (or of cards without one) are not model rows.
    """

    rated_by_card: dict[int, list[tuple[int, int, int]]] = {}
    for position, (review_id, card_id, ease, _time, kind, factor) in enumerate(
        iter_v2o_raw_values(rows)
    ):
        if is_v2o_counted_revlog(review_id, card_id, ease) and not is_v2o_cram(
            ease, kind, factor
        ):
            rated_by_card.setdefault(card_id, []).append((review_id, position, kind))
    flags = [False] * len(rows)
    for entries in rated_by_card.values():
        entries.sort()
        last_start = None
        previous_kind = None
        for index, (_review_id, _position, kind) in enumerate(entries):
            if kind == ANKI_REVLOG_KIND_LEARNING and previous_kind != ANKI_REVLOG_KIND_LEARNING:
                last_start = index
            previous_kind = kind
        if last_start is None:
            continue
        for _review_id, position, _kind in entries[last_start + 1:]:
            flags[position] = True
    return flags


def rebuild_v2o_collection(
    runtime: Any,
    rows: Sequence[Mapping[str, Any]],
    context: V2oInputContext,
    *,
    mode: str | None = None,
    num_threads: int | None = None,
) -> PredictionRecordSet:
    """Replace all v2o/v3o state with a snapshot replay; return aligned predictions."""

    if not is_raw_collection_model_version(str(getattr(runtime, "model_version", ""))):
        raise ValueError("rebuild_collection requires a v2o or v3o runtime.")
    from rwkv_srs.backends import _v2o

    from .rwkv_processing import v2o_revlog_batch

    batch = v2o_revlog_batch(rows)
    count, predictions = _v2o.rebuild_collection(
        runtime,
        batch,
        cards=context.catalog.card_rows(),
        decks=context.catalog.deck_rows(),
        rollover_phase_ms=context.rollover_phase_ms,
        mode=mode,
        num_threads=num_threads,
        _return_predictions=True,
    )
    if int(count) != len(rows):
        raise V2oRebuildAlignmentError(
            f"v2o rebuild processed {count} rows, expected {len(rows)}."
        )
    flags = v2o_snapshot_query_flags(rows)
    if sum(flags) != len(predictions):
        raise V2oRebuildAlignmentError(
            f"v2o rebuild returned {len(predictions)} predictions for "
            f"{sum(flags)} query rows."
        )
    values = iter(predictions)
    aligned: list[float | None] = [float(next(values)) if flag else None for flag in flags]
    record_set = PredictionRecordSet.empty()
    record_set.immediate_predictions.extend(aligned)
    return record_set


def is_retryable_gpu_error(exc: BaseException) -> bool:
    return bool(getattr(exc, "retryable_on_cpu", False)) or type(exc).__name__ in {
        "GpuUnavailableError", "GpuOutOfMemoryError", "GpuExecutionError", "GpuError",
    }


def rebuild_v2o_with_fallback(
    runtime: Any,
    rows: Sequence[Mapping[str, Any]],
    context: V2oInputContext,
    *,
    use_gpu: bool,
    num_threads: int | None = None,
) -> PredictionRecordSet:
    """Snapshot replay on the GPU when requested and available, else the CPU.

    The replacement is atomic, so a GPU failure leaves no state and the same
    snapshot is replayed on the runtime's CPU mode. ``release_gpu()`` afterwards
    materializes GPU-built state into the canonical CPU runtime.
    """

    from .rwkv_processing import PROCESS_MANY_THREADS, runtime_gpu_preflight

    threads = PROCESS_MANY_THREADS if num_threads is None else num_threads
    gpu = bool(use_gpu) and runtime_gpu_preflight(runtime, "process")
    try:
        return rebuild_v2o_collection(
            runtime, rows, context, mode="gpu" if gpu else None, num_threads=threads,
        )
    except Exception as exc:
        if not (gpu and is_retryable_gpu_error(exc)):
            raise
        release = getattr(runtime, "release_gpu", None)
        if callable(release):
            release()
        gpu = False
        return rebuild_v2o_collection(runtime, rows, context, mode=None, num_threads=threads)
    finally:
        if gpu:
            runtime.release_gpu()


def apply_v2o_catalog_delta(runtime: Any, delta: V2oCatalogDelta) -> None:
    """Apply catalog upserts and/or deletions; a no-op for an empty delta."""

    if delta.is_empty:
        return
    runtime.update_catalog(
        cards=list(delta.cards),
        decks=list(delta.decks),
        deleted_card_ids=list(delta.deleted_card_ids),
    )


__all__ = [
    "V2O_MODEL_VERSION",
    "V2oRebuildAlignmentError",
    "apply_v2o_catalog_delta",
    "is_retryable_gpu_error",
    "rebuild_v2o_collection",
    "rebuild_v2o_with_fallback",
    "v2o_snapshot_query_flags",
]
