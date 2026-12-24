from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .checkpoint_history import (
    CURRENT_RUST_CHECKPOINT_STORAGE_VERSION,
    CheckpointMetadataError,
    RustCheckpointMetadata,
    checkpoint_history_is_consistent,
    read_rust_checkpoint_metadata,
    v2o_checkpoint_predates_catalog_fingerprint,
)
from .checkpoint_progress import (
    update_checkpoint_consistency,
    update_checkpoint_curve_data,
    update_checkpoint_load,
)
from .checkpoint_storage import (
    InsufficientCheckpointDiskSpaceError as StorageDiskSpaceError,
)
from .checkpoint_storage import (
    RustCheckpointIdentityCounts,
    RustCheckpointStorageEstimate,
    ensure_rust_checkpoint_disk_space_for_estimate,
    estimate_rust_checkpoint_storage_from_counts,
    rust_checkpoint_fixed_bytes,
    rust_checkpoint_identity_counts,
)
from .compact_review_data import native_review_batch_for_rows
from .constants import (
    CHECKPOINT_SAVE_INTERVAL,
    DEFAULT_MODEL_ID,
    LIVE_REVIEW_RUST_UNDO_LIMIT,
)
from .gpu_details import GPUPredictionUse, remember_gpu_predictions
from .model_generation import (
    DEFAULT_MODEL_GENERATION,
    model_generation_capabilities,
    model_generation_label,
    model_generation_supports_behavior_lab,
    model_generation_supports_filtered_review_normalization,
    model_generation_supports_review_tail_context,
    model_generation_uses_exact_timestamps,
    model_generation_uses_raw_collection,
    normalize_model_generation,
)
from .model_storage import bundled_model_path, model_storage_subdirectory
from .prediction_cache import (
    EVALUATION_CACHE_MANIFEST_KEY,
    PER_REVIEW_CACHE_SPEC,
    PREDICT_AHEAD_CACHE_SPEC,
    EvaluationCacheValidation,
    PredictionCacheError,
    PredictionCacheSpec,
    PredictionRecordSet,
    PredictionTailSnapshot,
    evaluation_cache_file_digest,
    evaluation_cache_has_latest_curves,
    evaluation_cache_has_specs,
    evaluation_cache_validation_is_current,
    load_latest_curves_for_cards_from_evaluation_cache,
    load_latest_curves_from_evaluation_cache,
    load_prediction_record_set,
    predictions_for_cache_spec,
    validate_evaluation_cache_against_history,
    validate_evaluation_cache_file_binding,
    write_evaluation_cache,
)
from .profile_store import UNUSABLE_CHECKPOINT_STATUS, ProfileStore
from .profile_store import (
    V2O_MODEL_IDENTITY_MANIFEST_KEY as PROFILE_V2O_MODEL_IDENTITY_MANIFEST_KEY,
)
from .progress import CancelledError, ProgressReporter
from .raw_collection import (
    is_raw_collection_model_version,
    raw_collection_model,
    raw_collection_model_for_version,
)
from .review_rows import rebased_day_offset_origin
from .review_tail_context import (
    CheckpointTailRows,
    CollectionRevision,
    ReviewTailContextError,
    write_review_tail_context,
)
from .review_type_normalization import (
    FILTERED_REVIEW_NORMALIZATION_MANIFEST_KEY,
    FilteredReviewNormalizationPolicy,
    checkpoint_policy_matches,
)
from .runtime_inputs import RuntimeInputContext, input_context_for_generation
from .rwkv_backend import configured_rwkv_backend, rwkv_checkpoint_suffix
from .rwkv_performance_modes import (
    DEFAULT_PREDICT_MANY_MODE,
    DEFAULT_PROCESS_MANY_MODE,
    PREDICT_MANY_FAST_MODE,
    PREDICT_MANY_MODES,
    PREDICT_MANY_ORACLE_MODE,
    normalize_predict_many_mode,
    normalize_process_many_mode,
    predict_many_uses_fast,
    predict_many_uses_gpu,
    prediction_progress_chunk_size,
    process_many_uses_gpu,
)
from .rwkv_processing import (
    PROCESS_MANY_THREADS,
    _runtime_constructor_kwargs,
    new_rwkvp_runtime,
    process_review_rows_with_predictions,
    runtime_live_candidate_row_input,
    runtime_predict_many_input,
    runtime_process_many_input,
    runtime_process_row_input,
    runtime_uses_exact_timestamps,
    v2o_revlog_batch,
)
from .rwkv_runtime_resources import release_runtime_resources, runtime_is_rust
from .threading_utils import detach_exception_from_thread
from .timestamp_context import (
    MILLISECONDS_PER_DAY,
)
from .v2o_inputs import (
    V2oCatalog,
    V2oCatalogDeltaCache,
    V2oInputContext,
    v2o_day_boundary_regroups_reviews,
)
from .v2o_runtime import apply_v2o_catalog_delta, rebuild_v2o_with_fallback
from .vendor_bootstrap import (
    DependencyError,
    require_rwkv_checkpoint_history_consistency,
    require_rwkv_checkpoint_history_mismatch,
    require_rwkv_review_batch,
    require_rwkv_srs,
)

if TYPE_CHECKING:
    from .review_rows import ReviewData


EVALUATION_CACHE_BINDING_MANIFEST_KEY = "evaluation_cache_binding"
EVALUATION_CACHE_BINDING_VERSION = 1
# v2o and v3o (raw-collection models). These keys are new: the retired, unrelated
# earlier v2o's ``v2o_rollover_phase_ms`` is never read (v2o goal D5).
V2O_ROLLOVER_PHASE_MS_MANIFEST_KEY = "v2o_collection_rollover_phase_ms"
V2O_CATALOG_MANIFEST_KEY = "v2o_catalog"
V2O_MODEL_IDENTITY_MANIFEST_KEY = PROFILE_V2O_MODEL_IDENTITY_MANIFEST_KEY
V2O_CATALOG_FILE_NAME = "v2o_catalog.bin"


_MODEL_OR_GENERATION_CHANGED = (
    "The selected RWKV model or generation changed. Rebuild the checkpoint "
    "from Anki's review history before using RWKV."
)
UNUSABLE_CHECKPOINT_MESSAGE = (
    "This RWKV checkpoint's record of its own files is damaged, so it cannot be used."
)
DAMAGED_CHECKPOINT_MESSAGE = (
    "This RWKV checkpoint's file is damaged: what it remembers does not match the reviews "
    "it lists, so it cannot be used."
)
CHECKPOINT_FILE_REPLACED_MESSAGE = (
    "The RWKV checkpoint's file was replaced while RWKV was using it, so RWKV did not "
    "save over it. Your reviews in Anki are not affected. Please try again."
)
# RWKV-SRS raises ValueError for every fault of a saved file, a full disk included, so
# only its wording tells these two refusals from the others (native API 87, D30).
_NATIVE_DAMAGED_FILE = "checkpoint is damaged"
_NATIVE_FILE_REPLACED = "now holds another state"
_STALE_PREDICTION_CACHE_MESSAGE = (
    "RWKV prediction cache is missing or stale. Rebuild the "
    "checkpoint to recreate a cache aligned with the durable checkpoint."
)
# A history differs, and the check does not say how (v1).
_HISTORY_DIFFERS = "history"


class CheckpointError(RuntimeError):
    pass


class InsufficientCheckpointDiskSpaceError(CheckpointError):
    pass


class MissingCheckpointError(CheckpointError):
    pass


class LegacyCheckpointError(CheckpointError):
    pass


class UnusableCheckpointError(LegacyCheckpointError):
    """A part of the checkpoint is missing or damaged: only a rebuild helps.

    Unlike an inconsistent history, there is nothing to continue with, so the
    user is offered a rebuild and no "Continue Anyway". The message says what
    is wrong.
    """


class InconsistentCheckpointError(CheckpointError):
    # What RWKV-SRS found, in plain words, when it says (v3o goal D4). The
    # raw-collection generations ask it; v1's check does not say.
    cause: str | None = None


class ReviewsChangedError(InconsistentCheckpointError):
    """RWKV-SRS's answer ``"rows"``: these are not the reviews the state processed.

    A deleted card's reviews left the history, an answer was undone outside
    the add-on, a review was synced in with an earlier time, a row was
    rewritten, or the deleted-card setting changed which reviews count.
    """

    cause = (
        "Anki's review history changed since this RWKV checkpoint was built: reviews "
        "it processed were removed or changed, or earlier reviews were added."
    )


class CatalogChangedError(InconsistentCheckpointError):
    """RWKV-SRS's answer ``"catalog"``: the same reviews, cards placed otherwise.

    A card with processed reviews was moved to another deck, deleted while its
    reviews stay in the history, or re-ranked in its note, or its deck got
    another preset. For v3o also cards added or deleted out of creation
    order, which groups reviewed cards into other creation blocks.
    """

    cause = (
        "Cards changed since this RWKV checkpoint was built: cards were added, "
        "deleted or moved, or a deck was given another options preset."
    )


class HistoryCheckError(CheckpointError):
    """The history check itself failed, so there is no answer (v3o goal D4).

    An error is not an inconsistency: the checkpoint is left as it is, and
    the error is shown as an error.
    """


class DayBoundaryChangedError(InconsistentCheckpointError):
    """Anki's start of day moved and some reviews now fall on another day (v2o).

    A v2o checkpoint counts days from the boundary it was built with. v1 asks
    for a rebuild when a moved boundary changes the day of a processed review;
    v2o does the same. The history itself is unchanged, so the user may also
    continue with the old boundary, as v1 allows.
    """


class StaleCheckpointDataError(InconsistentCheckpointError):
    pass


class CheckpointCacheBindingError(StaleCheckpointDataError):
    """A bound cache changed or no longer belongs to its checkpoint."""


class ContinuedCheckpointError(CheckpointError):
    """RWKV-SRS refused a prediction on a checkpoint continued without a rebuild.

    After "Continue Anyway" the history the add-on reads and the state can
    disagree. For v2o, a card whose learning step was synced in late can be
    predicted according to the collection, and the state never saw that step.
    Only a rebuild ends this, so the user is offered one. The message keeps
    RWKV-SRS's reason.
    """


class CheckpointBusyError(CheckpointError):
    pass


def _rwkv_srs_history_answer(answer: object) -> str | None:
    """RWKV-SRS's ``history_mismatch`` answer: None, or what differs."""
    if answer is None or isinstance(answer, str):
        return answer
    raise HistoryCheckError(f"RWKV-SRS gave no valid history check answer ({answer!r}).")


def _inconsistent_history_error(
    mismatch: str, inconsistency: str, action: str,
) -> InconsistentCheckpointError:
    """The error for a failed history check, worded by what RWKV-SRS found (D4).

    Another answer, and v1's check, keep the general wording.
    """
    kind = {"rows": ReviewsChangedError, "catalog": CatalogChangedError}.get(
        mismatch, InconsistentCheckpointError,
    )
    return kind(f"{kind.cause or inconsistency} {action}")


@dataclass(frozen=True)
class CheckpointResult:
    status: str
    processed_review_count: int
    last_review_id: Any
    checkpoint_path: str


class ScopedLivePredictionSession:
    """Scope-checked facade over RWKV-SRS's Rust-owned live index.

    The upstream facade remains attached to the loaded runtime.  Every call is
    routed through the checkpoint manager so a stale/closed lease cannot keep
    mutating a runtime that has already been replaced.
    """

    def __init__(
        self,
        lease: ScopedRuntimeLease,
        native_session: Any,
        *,
        benchmark_gpu: bool = False,
    ) -> None:
        self._lease = lease
        self._native_session = native_session
        self._benchmark_gpu = bool(benchmark_gpu)
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def closed(self) -> bool:
        with self._close_lock:
            return self._closed

    @property
    def generation(self) -> int:
        return int(self._call(lambda live: live.generation))

    @property
    def initial_result(self):
        return self._call(lambda live: live.initial_result)

    def current_selection(self, **kwargs):
        return self._call(lambda live: live.current_selection(**kwargs))

    def mixed_selection(self, **kwargs):
        return self._call(lambda live: live.mixed_selection(**kwargs))

    def refresh(self, **kwargs):
        return self._call(
            lambda live: live.refresh(**self._lease._manager._runtime_live_kwargs(kwargs))
        )

    def reconcile_candidates(self, candidates: Iterable[Any], **kwargs):
        seeds = tuple(candidates)
        return self._call(
            lambda live: live.reconcile_candidates(
                self._lease._manager._runtime_live_candidates(seeds),
                **self._lease._manager._runtime_live_kwargs(kwargs),
            )
        )

    def reconcile_membership(
        self,
        card_ids: Iterable[int],
        changed_candidates: Iterable[Any] = (),
        **kwargs,
    ):
        desired_card_ids = tuple(int(card_id) for card_id in card_ids)
        seeds = tuple(changed_candidates)
        return self._call(
            lambda live: live.reconcile_membership(
                desired_card_ids,
                self._lease._manager._runtime_live_candidates(seeds),
                **self._lease._manager._runtime_live_kwargs(kwargs),
            )
        )

    def process_answer(
        self,
        review_row: dict[str, Any],
        *,
        requeue_after_prediction: bool = False,
    ) -> tuple[float | None, Any]:
        calculate_curves = self._lease.calculate_curves
        result = self._call(
            lambda live: self._process_answer_on_runtime(
                live,
                review_row,
                requeue_after_prediction=bool(requeue_after_prediction),
                return_curves=calculate_curves,
            )
        )
        prediction, curve = _normalized_scalar_process_result(
            result,
            return_curves=calculate_curves,
        )
        if calculate_curves:
            self._lease._remember_undoable_curve(_live_row_card_id(review_row), curve)
        return prediction, curve

    def require_benchmark_gpu_math(self) -> None:
        """Fail when a strict GPU benchmark session's runtime changed arithmetic.

        Only a session opened by ``benchmark_predict_many_live_session`` in GPU
        mode checks anything: a production session keeps predicting when
        RWKV-SRS has moved its runtime to FP32 arithmetic.
        """

        if self._benchmark_gpu:
            manager = self._lease._manager
            self._call(lambda _live: manager._require_benchmark_gpu_math(after_prediction=True))

    def benchmark_process_answer(self, review_row: dict[str, Any]) -> float:
        """Process one curve-free benchmark answer without production fallback."""

        result = self._call(
            lambda live: self._process_answer_on_runtime(
                live,
                review_row,
                requeue_after_prediction=True,
                return_curves=False,
            )
        )
        prediction, _curve = _normalized_scalar_process_result(
            result,
            return_curves=False,
        )
        return prediction

    def process_answer_and_exclude(
        self,
        review_row: dict[str, Any],
    ) -> tuple[float | None, Any]:
        """Process an answer and quarantine its candidate in one worker call."""

        calculate_curves = self._lease.calculate_curves

        card_id = _live_row_card_id(review_row)

        def process_and_exclude(live):
            result = self._process_answer_on_runtime(
                live,
                review_row,
                requeue_after_prediction=True,
                return_curves=calculate_curves,
            )
            live.exclude_card(card_id)
            return result

        result = self._call(process_and_exclude)
        prediction, curve = _normalized_scalar_process_result(
            result,
            return_curves=calculate_curves,
        )
        if calculate_curves:
            self._lease._remember_undoable_curve(_live_row_card_id(review_row), curve)
        return prediction, curve

    def _process_answer_on_runtime(self, live, row, **kwargs):
        manager = self._lease._manager
        native_row = manager._runtime_live_process_row(row)
        return live.process_answer(native_row, **kwargs)


    def undo_last_process(self) -> int:
        def undo(live):
            remaining = live.undo_last_process()
            return remaining

        remaining = int(self._call(undo))
        self._lease._restore_undoable_curve()
        return remaining

    def exclude_card(self, card_id: int) -> int:
        return int(self._call(lambda live: live.exclude_card(int(card_id))))

    def include_card(self, card_id: int) -> int:
        return int(self._call(lambda live: live.include_card(int(card_id))))

    def remove_candidate(self, card_id: int) -> int:
        return int(self._call(lambda live: live.remove_candidate(int(card_id))))

    def upsert_candidates(self, candidates: Iterable[Any]) -> int:
        seeds = tuple(candidates)
        return int(
            self._call(
                lambda live: live.upsert_candidates(
                    self._lease._manager._runtime_live_candidates(seeds)
                )
            )
        )

    def upsert_and_include_candidates(
        self,
        candidates: Iterable[Any],
        card_ids: Iterable[int],
    ) -> int:
        """Refresh quarantined seeds and include them in one worker call."""

        seeds = tuple(candidates)
        normalized_card_ids = tuple(int(card_id) for card_id in card_ids)

        def upsert_and_include(live):
            generation = int(
                live.upsert_candidates(self._lease._manager._runtime_live_candidates(seeds))
            )
            for card_id in normalized_card_ids:
                generation = int(live.include_card(card_id))
            return generation

        return int(self._call(upsert_and_include))

    def replace_candidates(self, candidates: Iterable[Any]) -> int:
        seeds = tuple(candidates)
        generation = int(
            self._call(
                lambda live: live.replace_candidates(
                    self._lease._manager._runtime_live_candidates(seeds)
                )
            )
        )
        self._lease._clear_undoable_curves()
        return generation

    def candidate(self, card_id: int):
        return self._call(lambda live: live.candidate(int(card_id)))

    def snapshot(self):
        return self._call(lambda live: live.snapshot())

    def set_retention_extra(self, value: float) -> int:
        return int(self._call(lambda live: live.set_retention_extra(float(value))))

    def profile(self) -> dict[str, Any]:
        return dict(self._call(lambda live: live.profile()))

    def last_refresh_debug(self) -> dict[str, tuple[int, ...]]:
        return dict(self._call(lambda live: live.last_refresh_debug()))

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._lease._manager.update_live_gpu_use()
        try:
            self._lease._call_live_session(
                self,
                lambda live: live.close(),
                allow_closed_session=True,
            )
        finally:
            self._lease._forget_live_session(self)

    def _call(self, operation):
        with self._close_lock:
            if self._closed:
                raise RuntimeError("live prediction session is closed")
        return self._lease._call_live_session(self, operation)

    def __enter__(self) -> ScopedLivePredictionSession:
        if self.closed:
            raise RuntimeError("live prediction session is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(BaseException):
            self.close()


class RuntimeSlotLease:
    """Exclusive manager slot for a caller-owned disposable RWKV runtime.

    The lease reserves the same slot used by partial checkpoint runtimes but
    deliberately does not load or mutate the canonical checkpoint. Callers own
    every runtime they create while holding it and must close those runtimes
    before releasing the slot.
    """

    def __init__(self, manager: RWKVCheckpointManager, token: object) -> None:
        self._manager = manager
        self._token = token
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def closed(self) -> bool:
        with self._close_lock:
            return self._closed

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._manager._clear_scope_reservation(self._token)

    def __enter__(self) -> RuntimeSlotLease:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(BaseException):
            self.close()


class ScopedRuntimeLease:
    """Exclusive, bounded access to one selectively loaded RWKV runtime."""

    def __init__(self, manager: RWKVCheckpointManager, token: object) -> None:
        self._manager = manager
        self._token = token
        self._closed = False
        self._close_lock = threading.Lock()
        self._latest_curve_overrides: dict[int, Any] = {}
        self._undo_curve_snapshots: list[tuple[int, bool, Any]] = []
        self._live_prediction_session: ScopedLivePredictionSession | None = None

    @property
    def model_id(self) -> str:
        return self._manager.model_id

    @property
    def model_generation(self) -> str:
        return self._manager.model_generation

    @property
    def state_precision(self) -> str:
        return self._manager.state_precision

    @property
    def input_context(self) -> RuntimeInputContext | None:
        """Expose the checkpoint-bound exact-timestamp context (v2o, v3o)."""

        return self._manager._input_context

    @property
    def closed(self) -> bool:
        with self._close_lock:
            return self._closed

    @property
    def predict_many_progress_chunk_size(self) -> int:
        return self._manager.predict_many_progress_chunk_size

    def prediction_available(self, card_id: Any) -> bool:
        """Whether the loaded generation can predict this card at all.

        Metadata only, like ``contains_card``. Scans use it to tell a card
        without any prediction (v2o before a learning step) from an invalid one.
        """

        return self._manager.prediction_available(card_id)

    def contains_card(self, card_id: int) -> bool:
        """Return whether this lease loaded the card's entity scope.

        This is a metadata-only check. It deliberately does not dispatch to the
        runtime worker or ask the native runtime to synthesize missing state.
        """

        with self._close_lock:
            if self._closed:
                return False
            token = self._token
        return self._manager._scoped_runtime_contains_card(token, int(card_id))

    def contained_card_ids(self, card_ids: Iterable[int]) -> set[int]:
        """Return the requested card IDs present in this loaded entity scope."""

        requested = {int(card_id) for card_id in card_ids}
        with self._close_lock:
            if self._closed:
                return set()
            token = self._token
        return self._manager._scoped_runtime_contained_card_ids(token, requested)

    def predict_many(
        self,
        rows: list[dict[str, Any]],
        *,
        batch_size: int | None = None,
        allow_gpu: bool = True,
    ) -> list[float]:
        return self._manager._scoped_predict_many(
            self._token,
            rows,
            batch_size=batch_size,
            allow_gpu=allow_gpu,
        )

    def benchmark_predict_many(
        self,
        rows: list[dict[str, Any]],
        *,
        mode: str,
        batch_size: int | None = None,
    ) -> list[float]:
        """Run one explicitly selected predict_many mode without fallback.

        Normal add-on prediction deliberately falls back from GPU to Fast when
        necessary. A speed test must fail instead, or it could label Fast CPU
        timings as GPU results.
        """

        return self._manager._scoped_benchmark_predict_many(
            self._token,
            rows,
            mode=mode,
            batch_size=batch_size,
        )

    def predict_many_live_session(
        self,
        candidates: Iterable[Any],
        *,
        initial_target_timestamp_seconds: float | None = None,
        initial_target_timestamp_ms: int | None = None,
        initial_rollover_phase_ms: int | None = None,
        initial_target_day_offset: float | None = None,
        order: str,
        mode: str | None = None,
        batch_size: int | None = None,
        refresh_limit: int,
        profiling: bool = False,
        initial_select_limit: int = 2,
    ) -> ScopedLivePredictionSession:
        with self._close_lock:
            if self._closed:
                raise MissingCheckpointError("This RWKV runtime scope has been closed.")
            existing = self._live_prediction_session
            token = self._token
            if existing is not None and not existing.closed:
                return existing
            # Keep creation and installation under one lease lock. Native
            # construction can block, and otherwise two callers can both see
            # an empty slot and orphan the first native session.
            native = self._manager._scoped_predict_many_live_session(
                token,
                tuple(candidates),
                initial_target_timestamp_seconds=(
                    None
                    if initial_target_timestamp_seconds is None
                    else float(initial_target_timestamp_seconds)
                ),
                initial_target_timestamp_ms=initial_target_timestamp_ms,
                initial_rollover_phase_ms=initial_rollover_phase_ms,
                initial_target_day_offset=initial_target_day_offset,
                order=str(order),
                mode=mode,
                batch_size=batch_size,
                refresh_limit=int(refresh_limit),
                profiling=bool(profiling),
                initial_select_limit=int(initial_select_limit),
            )
            live = ScopedLivePredictionSession(self, native)
            self._live_prediction_session = live
        return live

    def benchmark_predict_many_live_session(
        self,
        candidates: Iterable[Any],
        *,
        initial_target_timestamp_seconds: float | None = None,
        initial_target_timestamp_ms: int | None = None,
        initial_rollover_phase_ms: int | None = None,
        initial_target_day_offset: float | None = None,
        order: str,
        mode: str,
        batch_size: int | None = None,
        refresh_limit: int,
        profiling: bool = False,
        initial_select_limit: int = 2,
    ) -> ScopedLivePredictionSession:
        """Open one strict native session for warmed prediction measurements.

        Unlike production Live Session startup, a benchmark must surface GPU
        preflight or execution failure instead of silently timing Fast CPU under
        the GPU label.
        """

        with self._close_lock:
            if self._closed:
                raise MissingCheckpointError("This RWKV runtime scope has been closed.")
            existing = self._live_prediction_session
            token = self._token
            if existing is not None and not existing.closed:
                raise RuntimeError("This RWKV runtime scope already owns a live session.")
            native = self._manager._scoped_benchmark_predict_many_live_session(
                token,
                tuple(candidates),
                initial_target_timestamp_seconds=(
                    None
                    if initial_target_timestamp_seconds is None
                    else float(initial_target_timestamp_seconds)
                ),
                initial_target_timestamp_ms=initial_target_timestamp_ms,
                initial_rollover_phase_ms=initial_rollover_phase_ms,
                initial_target_day_offset=initial_target_day_offset,
                order=str(order),
                mode=str(mode),
                batch_size=batch_size,
                refresh_limit=int(refresh_limit),
                profiling=bool(profiling),
                initial_select_limit=int(initial_select_limit),
            )
            live = ScopedLivePredictionSession(
                self, native, benchmark_gpu=predict_many_uses_gpu(mode),
            )
            self._live_prediction_session = live
        return live

    def process_one(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        return self._manager._scoped_process_one(self._token, row)

    def process_simulation_one(
        self,
        row: dict[str, Any],
        *,
        return_curves: bool,
    ) -> tuple[float | None, Any | None]:
        """Mutate only this disposable scope with an explicit curve contract.

        Behavior Lab branches never merge their state into the durable checkpoint,
        so their transient curve choice is deliberately independent of the
        checkpoint evaluation-cache setting.
        """

        return self._manager._scoped_process_simulation_one(
            self._token,
            row,
            return_curves=bool(return_curves),
        )

    def process_simulation_many(
        self,
        rows: list[dict[str, Any]],
    ) -> list[float]:
        """Process a curve-less simulation block on this disposable scope."""

        return self._manager._scoped_process_simulation_many(self._token, rows)

    @property
    def calculate_curves(self) -> bool:
        return self._manager.calculate_curves

    def evaluation_prediction_tail(self) -> PredictionTailSnapshot:
        """Copy predictions replayed beyond the durable evaluation cache."""

        return self._manager._scoped_evaluation_prediction_tail(self._token)

    def undoable_process_one(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        result = self._manager._scoped_undoable_process_one(self._token, row)
        if self.calculate_curves:
            self._remember_undoable_curve(int(row["card_id"]), result[1])
            return result
        return (None if result[0] is None else float(result[0])), None

    def undo_last_process(self) -> int:
        result = self._manager._scoped_undo_last_process(self._token)
        self._restore_undoable_curve()
        return result

    def _remember_undoable_curve(self, card_id: int, curve: Any) -> None:
        with self._close_lock:
            normalized = int(card_id)
            had_override = normalized in self._latest_curve_overrides
            previous_curve = self._latest_curve_overrides.get(normalized)
            self._undo_curve_snapshots.append(
                (normalized, had_override, previous_curve),
            )
            excess = len(self._undo_curve_snapshots) - LIVE_REVIEW_RUST_UNDO_LIMIT
            if excess > 0:
                del self._undo_curve_snapshots[:excess]
            self._latest_curve_overrides[normalized] = curve

    def _restore_undoable_curve(self) -> None:
        with self._close_lock:
            if not self._undo_curve_snapshots:
                return
            card_id, had_override, previous_curve = self._undo_curve_snapshots.pop()
            if had_override:
                self._latest_curve_overrides[card_id] = previous_curve
            else:
                self._latest_curve_overrides.pop(card_id, None)

    def _clear_undoable_curves(self) -> None:
        with self._close_lock:
            self._undo_curve_snapshots.clear()

    def _call_live_session(
        self,
        session: ScopedLivePredictionSession,
        operation,
        *,
        allow_closed_session: bool = False,
    ):
        with self._close_lock:
            if self._closed:
                raise MissingCheckpointError("This RWKV runtime scope has been closed.")
            if self._live_prediction_session is not session:
                raise RuntimeError("live prediction session is no longer active")
            native = session._native_session
            token = self._token
        if not allow_closed_session and session.closed:
            raise RuntimeError("live prediction session is closed")
        return self._manager._run_scoped_call(token, lambda: operation(native))

    def _forget_live_session(self, session: ScopedLivePredictionSession) -> None:
        with self._close_lock:
            if self._live_prediction_session is session:
                self._live_prediction_session = None

    def latest_curve_for_card(self, card_id: int) -> Any | None:
        normalized_card_id = int(card_id)
        with self._close_lock:
            if normalized_card_id in self._latest_curve_overrides:
                return self._latest_curve_overrides[normalized_card_id]
        return self._manager.latest_curve_for_card(normalized_card_id)

    def latest_curves_for_cards(self, card_ids: Iterable[int]) -> dict[int, Any]:
        ids = {int(card_id) for card_id in card_ids}
        curves = self._manager.latest_curves_for_cards(ids)
        with self._close_lock:
            for card_id in ids:
                if card_id in self._latest_curve_overrides:
                    curves[card_id] = self._latest_curve_overrides[card_id]
        return curves

    def current_undo_depth(self) -> int:
        return self._manager._scoped_current_undo_depth(self._token)

    def close(self) -> None:
        with self._close_lock:
            live_session = self._live_prediction_session
        if live_session is not None:
            with suppress(Exception):
                live_session.close()
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._latest_curve_overrides.clear()
            self._undo_curve_snapshots.clear()
        self._manager._close_scoped_runtime(self._token)

    def __enter__(self) -> ScopedRuntimeLease:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(BaseException):
            self.close()


def _live_row_card_id(row: Mapping[str, Any]) -> int:
    """The card of a Live answer row, already converted to native input or not.

    The coordinator hands over native process rows; v2o's are raw revlog rows,
    which name the card ``cid`` (v2o goal D6).
    """

    return int(row["card_id"] if "card_id" in row else row["cid"])


class _RuntimeWorker:
    def __init__(self) -> None:
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._lock = threading.Lock()
        self._stopping = False
        self._stop_result: dict[str, object] = {}

    def is_worker_thread(self) -> bool:
        return self._thread_id == threading.get_ident()

    def call(self, op):
        if self.is_worker_thread():
            return op()

        done = threading.Event()
        result: dict[str, object] = {}
        with self._lock:
            if self._stopping:
                raise CheckpointError("The RWKV runtime worker is shutting down.")
            self._ensure_started()
            # Submit under the same lock as the stop sentinel. A task queued
            # behind that sentinel would otherwise wait forever for its result.
            self._queue.put((op, done, result))
        done.wait()
        if "exception" in result:
            raise result["exception"]
        return result.get("value")

    def stop(self, *, finalize=None) -> None:
        if self.is_worker_thread():
            return
        with self._lock:
            if not self._stopping:
                self._stopping = True
                if finalize is not None:
                    self._ensure_started()
                    self._queue.put((finalize, threading.Event(), self._stop_result))
                thread = self._thread
                if thread is not None:
                    self._queue.put(None)
            else:
                thread = self._thread
        if thread is None:
            return
        thread.join()
        with self._lock:
            if self._thread is thread:
                self._thread = None
                self._thread_id = None
        if "exception" in self._stop_result:
            raise self._stop_result["exception"]

    def _ensure_started(self) -> None:
        # The caller holds _lock through startup and submission.
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="RWKV runtime",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        self._thread_id = threading.get_ident()
        while True:
            item = self._queue.get()
            if item is None:
                return
            op, done, result = item
            try:
                result["value"] = op()
            except BaseException as exc:
                result["exception"] = detach_exception_from_thread(exc)
            finally:
                done.set()
                del op, done, result, item


@dataclass(frozen=True)
class _DurableCheckpointWrite:
    runtime: Any
    rows: list[dict[str, Any]]
    prediction_records: PredictionRecordSet
    prediction_cache_specs: tuple[PredictionCacheSpec, ...]
    latest_curves_by_card: dict[int, Any] | None
    status: str
    checkpoint_path: Path
    storage_estimate: RustCheckpointStorageEstimate | None
    rollover_phase_ms: int | None
    snapshot_store: ProfileStore | None = None
    # v2o: the catalog applied to this state (durable sidecar) and its model
    # identity binding (v2o goal D5, D8).
    v2o_catalog: bytes | None = None
    v2o_model_identity: Mapping[str, Any] | None = None


class RWKVCheckpointManager:


    def __init__(
        self,
        store: ProfileStore,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        model_generation: str = DEFAULT_MODEL_GENERATION,
        state_precision: str = "fp32",
        gpu_prediction_math: str = "fp32",
        async_saves: bool = True,
        prediction_cache_specs: tuple[PredictionCacheSpec, ...] | None = None,
        predict_many_mode: str = DEFAULT_PREDICT_MANY_MODE,
        predict_many_batch_size: int | None = None,
        process_many_mode: str = DEFAULT_PROCESS_MANY_MODE,
        checkpoint_save_interval: int | None = None,
        exclude_deleted_card_revlogs: bool = True,
        filtered_review_normalization_policy: (FilteredReviewNormalizationPolicy | None) = None,
    ) -> None:
        self.model_id = model_id
        self.model_generation = normalize_model_generation(model_generation)
        if state_precision not in {"fp16", "fp32"}:
            raise ValueError("State precision must be fp16 or fp32.")
        self.state_precision = state_precision
        if gpu_prediction_math not in {"fp16", "fp32"}:
            raise ValueError("GPU prediction math must be fp16 or fp32.")
        self.gpu_prediction_math = gpu_prediction_math
        self._scope_gpu_prediction_math: str | None = None
        # Explicit unpublished stores must stay isolated throughout a comparison
        # rebuild; switching generations still selects the canonical slot.
        if normalize_model_generation(store.model_generation) != self.model_generation:
            store = store.for_generation(self.model_generation)
        self.store = store
        store.ensure()
        self.async_saves = async_saves
        self.predict_many_mode = normalize_predict_many_mode(predict_many_mode)
        self.predict_many_batch_size = _positive_optional_int(predict_many_batch_size)
        self.process_many_mode = normalize_process_many_mode(process_many_mode)
        self.checkpoint_save_interval = _positive_int_or_default(
            checkpoint_save_interval,
            CHECKPOINT_SAVE_INTERVAL,
        )
        self.exclude_deleted_card_revlogs = bool(exclude_deleted_card_revlogs)
        self.filtered_review_normalization_policy = (
            filtered_review_normalization_policy or FilteredReviewNormalizationPolicy.disabled()
        )
        self._prediction_cache_specs = self._generation_prediction_cache_specs(
            prediction_cache_specs
        )
        self._durable_writer = _DurableCheckpointWriter(
            store,
            model_id,
            self.model_generation,
            self._prediction_cache_specs,
            # A generation that never applies the profile's interpretation
            # (v2o reads raw rows) records that none was applied.
            (
                self.filtered_review_normalization_policy
                if model_generation_supports_filtered_review_normalization(self.model_generation)
                else FilteredReviewNormalizationPolicy.disabled()
            ),
            self.exclude_deleted_card_revlogs,
            state_precision=self.state_precision,
        )
        self._runtime = None
        self._loaded_path: str | None = None
        self._loaded_scope_cards: list[dict[str, Any]] | None = None
        self._loaded_scope_key: tuple[tuple[int | None, ...], ...] | None = None
        self._active_scope_token: object | None = None
        self._active_scope_requester_thread_id: int | None = None
        self._scope_condition = threading.Condition()
        self._runtime_processed_review_count: int | None = None
        self._runtime_last_review_id: int | None = None
        self._runtime_dirty = False
        self._runtime_gpu_ready: bool | None = None
        self._runtime_gpu_failure: str | None = None
        # The scope whose Live Session predicts in a GPU mode (update_live_gpu_use).
        self._live_gpu_scope_token: object | None = None
        self._unsaved_prediction_records = PredictionRecordSet.empty()
        self._latest_curves_by_card: dict[int, Any] | None = None
        self._latest_curves_complete = False
        self._review_data_cache: ReviewData | None = None
        self._input_context: RuntimeInputContext | None = None
        # The collection's current start of day, as a phase. The input context
        # carries the checkpoint's saved one once a checkpoint exists (D9).
        self._collection_rollover_phase_ms: int | None = None
        # v2o: the catalog applied to the loaded runtime (D8), and the durable
        # catalog sidecar's cache keyed by its manifest binding.
        self._v2o_applied_catalog: V2oCatalog | None = None
        self._v2o_catalog_deltas = V2oCatalogDeltaCache()
        self._v2o_durable_catalog_cache: tuple[str, str, V2oCatalog] | None = None
        # The context built from the remembered history (see _input_context_from).
        self._v2o_context_source: tuple[ReviewData, V2oInputContext] | None = None
        self._review_data_cache_last_review_id: int | None = None
        self._review_data_cache_latest_collection_review_id: int | None = None
        self._review_data_cache_collection_revision: CollectionRevision | None = None
        self._pending_review_tail_context: tuple[ReviewData, CollectionRevision] | None = None
        self._verified_for_incremental_updates = False
        self._verified_history_rows: list[dict[str, Any]] | None = None
        self._verified_checkpoint_signature: tuple[str, int, int, int, int] | None = None
        self._evaluation_cache_validation: EvaluationCacheValidation | None = None
        self._durable_status_cache_key: tuple[Any, ...] | None = None
        self._durable_status_cache_value: str | None = None
        self._save_lock = threading.RLock()
        self._save_thread: threading.Thread | None = None
        self._save_token: object | None = None
        self._save_status: str | None = None
        self._save_error: BaseException | None = None
        self._runtime_worker: _RuntimeWorker | None = None
        self._runtime_worker_condition = threading.Condition()
        self._runtime_worker_unloading = False

    def __del__(self) -> None:
        with suppress(BaseException):
            self.unload()

    def set_prediction_cache_specs(
        self,
        specs: tuple[PredictionCacheSpec, ...],
    ) -> None:
        normalized_specs = self._generation_prediction_cache_specs(specs)
        if normalized_specs == self._prediction_cache_specs:
            return
        if self.runtime_scope_active:
            raise CheckpointBusyError(
                "Stop the active RWKV operation or Live Session before changing curve calculation."
            )
        if self.save_in_progress:
            raise CheckpointBusyError(
                "Wait for the pending RWKV checkpoint save before changing curve calculation."
            )
        if self._runtime_dirty:
            # The unsaved prediction arrays were produced under the old cache
            # contract and cannot safely be combined with rows produced under
            # the new one.  The durable checkpoint remains authoritative, so
            # discard the transient runtime/tail and replay it from review
            # history on the next operation.
            self.release_runtime(preserve_review_data=True)
        curves_were_enabled = self.calculate_curves
        self._prediction_cache_specs = normalized_specs
        self._durable_writer.prediction_cache_specs = normalized_specs
        self._evaluation_cache_validation = None
        self._durable_status_cache_key = None
        self._durable_status_cache_value = None
        if curves_were_enabled != self.calculate_curves:
            self._latest_curves_by_card = None
            self._latest_curves_complete = not self.calculate_curves

    def _generation_prediction_cache_specs(
        self,
        specs: tuple[PredictionCacheSpec, ...] | None,
    ) -> tuple[PredictionCacheSpec, ...]:
        normalized = _normalize_prediction_cache_specs(specs)
        if model_generation_uses_exact_timestamps(self.model_generation):
            return (PER_REVIEW_CACHE_SPEC,)
        return normalized

    @property
    def calculate_curves(self) -> bool:
        return PREDICT_AHEAD_CACHE_SPEC in self._prediction_cache_specs

    def set_predict_many_batch_size(self, batch_size: int | None) -> None:
        self.predict_many_batch_size = _positive_optional_int(batch_size)

    def set_predict_many_mode(self, mode: str) -> None:
        self.predict_many_mode = normalize_predict_many_mode(mode)

    def set_process_many_mode(self, mode: str) -> None:
        """Apply a Fast/GPU review-history mode without replacing the manager."""

        normalized = normalize_process_many_mode(mode)
        if normalized == self.process_many_mode:
            return
        self.process_many_mode = normalized

    def set_exclude_deleted_card_revlogs(self, exclude: bool) -> None:
        """Change the history policy and discard data loaded under the old policy."""

        # F1 (v2o goal): only a generation without deleted-card history support
        # is forced to exclude it; every current generation honours the user's setting.
        normalized = bool(exclude) or not model_generation_capabilities(
            self.model_generation
        ).deleted_card_history
        if normalized == self.exclude_deleted_card_revlogs:
            return
        if self.runtime_scope_active:
            raise CheckpointBusyError(
                "Stop the active RWKV operation or Live Session before changing "
                "deleted-card history."
            )
        if self.save_in_progress:
            raise CheckpointBusyError(
                "Wait for the pending RWKV checkpoint save before changing deleted-card history."
            )
        self.release_runtime(preserve_review_data=False)
        self.exclude_deleted_card_revlogs = normalized
        self._durable_writer.exclude_deleted_card_revlogs = normalized
        self._review_data_cache_collection_revision = None
        self._pending_review_tail_context = None
        self._durable_status_cache_key = None
        self._durable_status_cache_value = None

    @property
    def _effective_predict_many_mode(self) -> str:
        if configured_rwkv_backend() == "rust":
            return self.predict_many_mode
        return PREDICT_MANY_ORACLE_MODE

    @property
    def predict_many_progress_chunk_size(self) -> int:
        return prediction_progress_chunk_size(
            self._effective_predict_many_mode,
            self.predict_many_batch_size,
        )

    @property
    def gpu_fallback_reason(self) -> str | None:
        return self._runtime_gpu_failure

    def set_checkpoint_save_interval(self, interval: int) -> None:
        self.checkpoint_save_interval = _positive_int_or_default(
            interval,
            CHECKPOINT_SAVE_INTERVAL,
        )

    @property
    def has_checkpoint(self) -> bool:
        return (
            self._runtime is not None
            or self.store.active_checkpoint_path() is not None
            or self.checkpoint_is_unusable
        )

    @property
    def checkpoint_is_unusable(self) -> bool:
        """Whether a saved checkpoint exists whose manifest cannot be trusted."""

        return self.store.checkpoint_status() == UNUSABLE_CHECKPOINT_STATUS

    def _no_checkpoint_error(self) -> CheckpointError:
        if self.checkpoint_is_unusable:
            return UnusableCheckpointError(UNUSABLE_CHECKPOINT_MESSAGE)
        return MissingCheckpointError("Initialize an RWKV checkpoint first.")

    @property
    def runtime_loaded(self) -> bool:
        return self._runtime is not None

    @property
    def runtime_scope_active(self) -> bool:
        """Return whether an exclusive bounded runtime lease is reserved."""

        with self._scope_condition:
            return self._active_scope_token is not None

    @property
    def save_in_progress(self) -> bool:
        with self._save_lock:
            return self._save_thread is not None and self._save_thread.is_alive()

    def durable_processed_review_count(self) -> int | None:
        if self._runtime is not None:
            processed = self._runtime_processed_count()
            if self._runtime_dirty:
                processed -= len(self._unsaved_prediction_records.immediate_predictions)
            return max(0, processed)
        manifest_count = self.store.manifest().get("processed_review_count")
        return None if manifest_count is None else int(manifest_count)

    def checkpoint_history_fingerprint(self) -> dict[str, Any] | None:
        """Return the normalized fingerprint of the active durable checkpoint."""

        return _checkpoint_history_fingerprint(self.store.active_checkpoint_path())

    def _manifest_processed_review_count(self) -> int:
        value = self.store.manifest().get("processed_review_count")
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    def _runtime_pending_start(self, runtime: Any, rows: Sequence[Mapping[str, Any]]) -> int:
        return self._pending_start(
            rows,
            processed_count=int(getattr(runtime, "processed_review_count", 0)),
            last_review_id=getattr(runtime, "last_review_id", None),
        )

    def _v2o_history_is_continued_inconsistent(self) -> bool:
        """A v2o checkpoint kept in use although its history changed (D22, D34).

        Its review rows changed, its start of day moved, or a card with
        processed reviews was moved, deleted or given another preset.
        """

        return (
            model_generation_uses_raw_collection(self.model_generation)
            and self.store.checkpoint_status() == "invalid"
        )

    def _v2o_day_boundary_regrouped_reviews(self, rows: Sequence[Mapping[str, Any]]) -> bool:
        """v1's rule for a moved start of day, applied to a v2o checkpoint (D29)."""

        current = self._collection_rollover_phase_ms
        if current is None or not model_generation_uses_raw_collection(self.model_generation):
            return False
        saved = _rollover_phase_from_manifest(self.store.manifest())
        if saved is None or saved == current:
            return False
        return v2o_day_boundary_regroups_reviews(
            rows, saved_phase_ms=saved, current_phase_ms=current,
        )

    @contextmanager
    def _v2o_continued_checkpoint_refusals(self) -> Iterator[None]:
        """Name the cause when RWKV-SRS refuses a prediction after "Continue Anyway"."""

        try:
            yield
        except ValueError as exc:
            if not self._v2o_history_is_continued_inconsistent():
                raise
            raise ContinuedCheckpointError(
                "The RWKV checkpoint was continued without a rebuild and no longer matches "
                f"the review history, so it cannot answer this request ({exc})."
            ) from exc

    def _pending_start(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        processed_count: int,
        last_review_id: Any,
    ) -> int:
        """Index of the first row the state has not processed.

        A consistent history continues its checkpoint by position. A v2o
        checkpoint the user keeps using after its history changed continues by
        id: every row newer than the last processed one. By position, rows
        removed from the history would hide as many new reviews, and rows
        inserted into it would send processed rows again, which RWKV-SRS
        refuses (its D35).
        """

        position = min(max(0, int(processed_count)), len(rows))
        last_id = _optional_int(last_review_id)
        if last_id is None or not self._v2o_history_is_continued_inconsistent():
            return position
        return bisect_right(rows, last_id, key=lambda row: int(row["review_id"]))

    def current_last_review_id(self) -> int | None:
        if self._runtime is not None:
            return _optional_int(self._runtime_last_review_id_value())
        if (
            self._review_data_cache is not None
            and self._history_verification_is_current(self._review_data_cache.rows)
            and self._review_data_cache_last_review_id is not None
        ):
            return int(self._review_data_cache_last_review_id)
        return _optional_int(self.store.manifest().get("last_review_id"))

    def latest_curves_by_card(self) -> dict[int, Any]:
        if not self.calculate_curves:
            return {}
        return _copy_curve_map(self._latest_curves_by_card) or {}

    def latest_curve_for_card(self, card_id: int) -> Any | None:
        return self.latest_curves_for_cards((int(card_id),)).get(int(card_id))

    def evaluation_cache_validation(self) -> EvaluationCacheValidation | None:
        """Return a current checkpoint-bound proof for evaluation-cache reads.

        The immutable cache is already cryptographically bound to the durable
        checkpoint during readiness checks.  Consumers may pass this proof back
        to the cache loader to avoid rebuilding the complete Python history
        digest for every read.  File identity and checkpoint lineage are checked
        again before the proof is exposed.
        """

        if not self._checkpoint_lineage_is_current():
            return None
        if (
            not evaluation_cache_validation_is_current(self._evaluation_cache_validation)
            and not self._restore_evaluation_cache_validation_from_binding()
        ):
            return None
        return self._evaluation_cache_validation

    def latest_curves_for_cards(self, card_ids: Iterable[int]) -> dict[int, Any]:
        if not self.calculate_curves:
            return {}
        ids = {int(card_id) for card_id in card_ids}
        if not ids:
            return {}
        self._discard_stale_selected_curves()
        cached_rows = self._review_data_cache
        loaded_ids = set(self._latest_curves_by_card or {})
        if cached_rows is not None and not ids <= loaded_ids:
            self._ensure_latest_curves_loaded(cached_rows.rows, card_ids=ids)
        if self._latest_curves_by_card is None:
            return {}
        return {
            card_id: self._latest_curves_by_card[card_id]
            for card_id in ids
            if card_id in self._latest_curves_by_card
        }

    def cached_review_data_if_current(
        self,
        latest_collection_review_id: int | None,
    ) -> ReviewData | None:
        if latest_collection_review_id is None:
            return None
        current_last_review_id = self.current_last_review_id()
        if current_last_review_id is None:
            return None
        if self._review_data_cache is None:
            return None
        if not self._review_data_cache.complete_history:
            return None
        if self._review_data_cache_latest_collection_review_id != int(latest_collection_review_id):
            return None
        if self._review_data_cache_last_review_id != int(current_last_review_id):
            return None
        return self._review_data_cache

    def cached_review_data_for_revision(
        self,
        collection_revision: CollectionRevision,
    ) -> ReviewData | None:
        if self._review_data_cache_collection_revision != collection_revision:
            return None
        return self.cached_review_data_if_current(collection_revision.latest_review_id)

    def cached_day_offset_origin(self, next_day_at: int | None = None) -> int | None:
        """Return the loaded review history's global day-offset origin.

        The normalized history coordinate is stable across ordinary reviews.
        When Anki's day cutoff advances, callers can pass the current cutoff to
        rebase the raw origin without requiring the full cached ReviewData to
        still match the latest revlog.
        """

        if self._review_data_cache is not None:
            review_data = self._review_data_cache
            if next_day_at is not None:
                return rebased_day_offset_origin(
                    review_data.rows,
                    current_origin=review_data.day_offset_origin,
                    next_day_at=int(next_day_at),
                    previous_next_day_at=review_data.next_day_at,
                )
            return int(review_data.day_offset_origin)
        value = self.store.manifest().get("day_offset_origin")
        return None if value is None else int(value)

    def incremental_review_data_source(
        self,
        latest_collection_review_id: int | None,
    ) -> tuple[ReviewData, int] | None:
        if latest_collection_review_id is None:
            return None
        if self._review_data_cache is None:
            return None
        if not self._review_data_cache.complete_history:
            return None
        if not self._history_verification_is_current(self._review_data_cache.rows):
            return None
        cache_latest = self._review_data_cache_latest_collection_review_id
        if cache_latest is None or int(latest_collection_review_id) <= int(cache_latest):
            return None
        current_last_review_id = self.current_last_review_id()
        if current_last_review_id != self._review_data_cache_last_review_id:
            return None
        return self._review_data_cache, int(cache_latest)

    def incremental_review_data_source_for_revision(
        self,
        collection_revision: CollectionRevision,
    ) -> tuple[ReviewData, int] | None:
        # A changed collection revision does not prove that only a suffix was
        # appended.  Reuse is safe only when the complete snapshot is unchanged;
        # in that case cached_review_data_for_revision() handles it already.
        if self._review_data_cache_collection_revision != collection_revision:
            return None
        return self.incremental_review_data_source(collection_revision.latest_review_id)

    def _history_verification_is_current(
        self,
        rows: list[dict[str, Any]],
    ) -> bool:
        return (
            self._verified_for_incremental_updates
            and self._verified_history_rows is rows
            and self._verified_checkpoint_signature is not None
            and self._verified_checkpoint_signature
            == _checkpoint_file_signature(self.store.active_checkpoint_path())
        )

    def _checkpoint_lineage_is_current(self) -> bool:
        return (
            self._checkpoint_model_matches_config()
            and self._checkpoint_policy_matches_config()
            and self._verified_for_incremental_updates
            and self._verified_checkpoint_signature is not None
            and self._verified_checkpoint_signature
            == _checkpoint_file_signature(self.store.active_checkpoint_path())
        )

    def _mark_history_verified(
        self,
        rows: list[dict[str, Any]],
        *,
        incremental: bool = False,
    ) -> None:
        checkpoint_signature = _checkpoint_file_signature(self.store.active_checkpoint_path())
        lineage_changed = (
            self._verified_history_rows is not rows
            or self._verified_checkpoint_signature != checkpoint_signature
        )
        if lineage_changed and not incremental:
            self._evaluation_cache_validation = None
            if not self._latest_curves_complete:
                self._latest_curves_by_card = None
        self._verified_for_incremental_updates = True
        self._verified_history_rows = rows
        self._verified_checkpoint_signature = checkpoint_signature

    def _invalidate_history_verification(self) -> None:
        self._verified_for_incremental_updates = False
        self._verified_history_rows = None
        self._verified_checkpoint_signature = None
        self._evaluation_cache_validation = None

    def _discard_stale_selected_curves(self) -> None:
        if self._latest_curves_complete or self._latest_curves_by_card is None:
            return
        if not self._checkpoint_lineage_is_current() or not evaluation_cache_validation_is_current(
            self._evaluation_cache_validation
        ):
            self._latest_curves_by_card = None
            self._evaluation_cache_validation = None

    def remember_review_data(
        self,
        review_data: ReviewData,
        *,
        latest_collection_review_id: int | None = None,
    ) -> None:
        self._review_data_cache = review_data
        if model_generation_uses_exact_timestamps(self.model_generation):
            current_context = self._input_context_from(review_data)
            durable_phase = (
                _rollover_phase_from_manifest(self.store.manifest())
                if self.store.active_checkpoint_path() is not None
                else None
            )
            self._collection_rollover_phase_ms = int(current_context.rollover_phase_ms)
            self._input_context = replace(
                current_context,
                rollover_phase_ms=(
                    current_context.rollover_phase_ms if durable_phase is None else durable_phase
                ),
            )
        else:
            self._collection_rollover_phase_ms = None
            self._input_context = None
        self._review_data_cache_collection_revision = None
        self._review_data_cache_last_review_id = _last_review_id_from_rows(review_data.rows)
        self._review_data_cache_latest_collection_review_id = (
            int(latest_collection_review_id)
            if latest_collection_review_id is not None
            else self._review_data_cache_last_review_id
        )

    def _input_context_from(self, review_data: ReviewData) -> RuntimeInputContext | None:
        """The generation's input context for ``review_data``.

        Every operation primes the manager with its history, changed or not.
        v2o's catalog and availability mirror take a pass over every card and
        every row, so they are built once per history object. Each caller gets
        its own mirror: a Live Session advances and reverts it as answers and
        undos happen.
        """

        source = self._v2o_context_source
        if source is not None and source[0] is review_data:
            context = source[1]
        else:
            context = input_context_for_generation(review_data, self.model_generation)
            self._v2o_context_source = (
                (review_data, context) if isinstance(context, V2oInputContext) else None
            )
        if isinstance(context, V2oInputContext):
            return replace(context, availability=context.availability.copy())
        return context

    def remember_review_data_collection_revision(
        self,
        review_data: ReviewData,
        collection_revision: CollectionRevision,
    ) -> None:
        if self._review_data_cache is review_data:
            self._review_data_cache_collection_revision = collection_revision

    def accept_persisted_review_tail(
        self,
        rows: CheckpointTailRows,
        checkpoint_history_fingerprint: Mapping[str, Any],
    ) -> bool:
        """Trust a virtual checkpoint prefix after its durable bindings match.

        This is deliberately stricter than ordinary consistency checking.  The
        persisted context is only an acceleration cache, so any uncertainty
        returns ``False`` and lets the caller rebuild complete Python history.
        """

        if not model_generation_supports_review_tail_context(self.model_generation):
            # v1's virtual-prefix cache has no v2o/v3o catalog.
            return False
        manifest = self.store.manifest()
        if (
            model_generation_uses_exact_timestamps(self.model_generation)
            and _rollover_phase_from_manifest(manifest) is None
        ):
            # A virtual prefix deliberately skips replaying durable history.
            # Without the checkpoint's canonical phase, it cannot reconstruct
            # the omitted retained-history rows. Fall back to complete history and rebuild the
            # unpublished predecessor contract instead of guessing.
            return False
        if (
            self.store.checkpoint_status() != "valid"
            or self.save_in_progress
            or self._runtime_dirty
            or not self._checkpoint_model_matches_config()
            or not self._checkpoint_policy_matches_config()
        ):
            return False
        current_fingerprint = _checkpoint_history_fingerprint(self.store.active_checkpoint_path())
        expected_fingerprint = _normalized_history_fingerprint(checkpoint_history_fingerprint)
        if current_fingerprint is None or current_fingerprint != expected_fingerprint:
            return False
        durable_count = int(current_fingerprint["processed_review_count"])
        if durable_count != rows.durable_count:
            return False
        # A save needs the complete durable prediction prefix and process rows.
        # Keep the virtual-prefix path strictly below that boundary.
        if len(rows.materialized_tail) >= self.checkpoint_save_interval:
            return False

        self._mark_history_verified(rows, incremental=True)
        try:
            if not self._restore_evaluation_cache_validation_from_binding():
                self._invalidate_history_verification()
                return False
        except CheckpointError:
            self._invalidate_history_verification()
            return False
        return True

    def persist_review_tail_context(
        self,
        review_data: ReviewData,
        collection_revision: CollectionRevision,
    ) -> None:
        """Persist v1's disposable cold-tail context for verified complete rows."""

        if not model_generation_supports_review_tail_context(self.model_generation):
            # This v1 cache omits v2o/v3o catalog bindings and is never
            # accepted by its loader. Skip both writing and deferred-save
            # queuing; in-memory revision/history proofs remain independent.
            return
        if not review_data.complete_history:
            return
        with self._save_lock:
            if self._save_thread is not None and self._save_thread.is_alive():
                # The durable fingerprint/file binding changes when the writer
                # finishes. Retain the already-loaded compact history and write
                # its context only after the new checkpoint is atomically exposed.
                self._pending_review_tail_context = (review_data, collection_revision)
                return
        if (
            not self._history_verification_is_current(review_data.rows)
            or self.store.checkpoint_status() != "valid"
        ):
            return
        fingerprint = _checkpoint_history_fingerprint(self.store.active_checkpoint_path())
        if fingerprint is None:
            return
        durable_count = int(fingerprint["processed_review_count"])
        try:
            write_review_tail_context(
                self.store.review_tail_context_path,
                review_data,
                durable_processed_review_count=durable_count,
                model_id=self.model_id,
                exclude_deleted_card_revlogs=self.exclude_deleted_card_revlogs,
                filtered_review_normalization_policy=(self.filtered_review_normalization_policy),
                checkpoint_history_fingerprint=fingerprint,
                collection_revision=collection_revision,
            )
        except (OSError, ReviewTailContextError, TypeError, ValueError):
            # This file is optional acceleration data.  The complete-history
            # path remains authoritative and will simply try again later.
            return

    def status(self) -> str:
        with self._save_lock:
            if self._runtime is not None and self._save_thread is not None and self._save_status:
                return self._save_status
        status = self.store.checkpoint_status()
        if status == UNUSABLE_CHECKPOINT_STATUS:
            return "legacy"
        manifest = self.store.manifest()
        cache_key = self._durable_status_key(status, manifest)
        if cache_key == self._durable_status_cache_key:
            return self._durable_status_cache_value or status
        resolved = status
        if status != "missing" and self._legacy_rust_checkpoint_requires_rebuild():
            resolved = "legacy"
        elif status in {"valid", "partial"} and (
            not self._checkpoint_model_matches_config(manifest)
            or not self._checkpoint_policy_matches_config(manifest)
        ):
            resolved = "invalid"
        elif status in {"valid", "partial"} and not self._durable_cache_files_available(
            status,
            manifest,
        ):
            resolved = "stale_cache"
        self._durable_status_cache_key = cache_key
        self._durable_status_cache_value = resolved
        return resolved

    def _durable_status_key(
        self,
        status: str,
        manifest: dict[str, Any],
    ) -> tuple[Any, ...]:
        partial = status == "partial"
        cache_path = _evaluation_cache_path_from_manifest_or_store(
            manifest,
            self.store,
            partial=partial,
        )
        return (
            status,
            manifest.get("model_id"),
            manifest.get("model_generation"),
            manifest.get("state_precision", "fp32"),
            self.state_precision,
            manifest.get("exclude_deleted_card_revlogs"),
            self.exclude_deleted_card_revlogs,
            manifest.get(V2O_ROLLOVER_PHASE_MS_MANIFEST_KEY),
            json.dumps(manifest.get(V2O_CATALOG_MANIFEST_KEY), sort_keys=True),
            json.dumps(manifest.get(V2O_MODEL_IDENTITY_MANIFEST_KEY), sort_keys=True),
            manifest.get(FILTERED_REVIEW_NORMALIZATION_MANIFEST_KEY),
            tuple(sorted(self.filtered_review_normalization_policy.semantic_signature().items())),
            manifest.get("processed_review_count"),
            manifest.get("checkpoint_path"),
            _checkpoint_file_signature(self.store.active_checkpoint_path()),
            manifest.get(EVALUATION_CACHE_MANIFEST_KEY),
            _checkpoint_file_signature(cache_path),
            tuple(spec.cache_kind for spec in self._prediction_cache_specs),
        )

    def wait_for_pending_save(self, timeout: float | None = None) -> bool:
        with self._save_lock:
            thread = self._save_thread
        if thread is None:
            self._raise_background_save_error()
            return True
        if thread is threading.current_thread():
            return True
        thread.join(timeout)
        if thread.is_alive():
            return False
        self._raise_background_save_error()
        return True

    def initialize_or_rebuild(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
        *,
        partial_on_cancel: bool = True,
    ) -> CheckpointResult:
        with self._reserve_maintenance_slot("rebuilding the checkpoint"):
            if self._should_use_runtime_worker():
                return self._run_on_runtime_worker(
                    lambda: self._initialize_or_rebuild_impl(
                        rows,
                        progress,
                        partial_on_cancel=partial_on_cancel,
                    )
                )
            return self._initialize_or_rebuild_impl(
                rows,
                progress,
                partial_on_cancel=partial_on_cancel,
            )

    def expected_checkpoint_bytes(self, rows: list[dict[str, Any]]) -> int:
        """What the next full checkpoint will probably take, without building its state."""

        with self._reserve_maintenance_slot("estimating checkpoint storage", require_unloaded=True):
            counts = rust_checkpoint_identity_counts(rows)
            if configured_rwkv_backend() != "rust":
                return rust_checkpoint_fixed_bytes(counts)
            if self._should_use_runtime_worker():
                return self._run_on_runtime_worker(
                    lambda: self._expected_checkpoint_bytes_impl(counts)
                )
            return self._expected_checkpoint_bytes_impl(counts)

    def _expected_checkpoint_bytes_impl(self, counts: RustCheckpointIdentityCounts) -> int:
        runtime = new_rwkvp_runtime(
            model_id=self.model_id,
            model_generation=self.model_generation,
            process_many_mode=self.process_many_mode,
            state_precision=self.state_precision,
            gpu_prediction_math=self.gpu_prediction_math,
        )
        try:
            expected = _expected_checkpoint_bytes(runtime, counts, before_build=True)
        finally:
            _release_runtime_resources(runtime)
        return rust_checkpoint_fixed_bytes(counts) if expected is None else expected

    def open_scoped_runtime(
        self,
        rows: list[dict[str, Any]],
        scope_cards: Iterable[dict[str, Any]] | None,
        progress: ProgressReporter,
        *,
        allow_inconsistent: bool = False,
        force_save: bool = False,
        check_consistency: bool = True,
        gpu_prediction_math: str | None = None,
        predictions_only: bool = False,
    ) -> tuple[ScopedRuntimeLease, CheckpointResult]:
        """Load requested identities, or the complete state, for one operation.

        The returned lease is exclusive and must be closed. Closing always drops
        recurrent state; reviews newer than the durable checkpoint are replayed
        from ``rows`` by the next lease. Passing ``scope_cards=None`` requests the
        complete checkpoint state; an iterable requests only those identities plus
        identities required to replay the pending review tail.
        ``gpu_prediction_math`` overrides arithmetic for this lease only (for
        strict comparisons); it never changes stored state or manager settings.
        ``predictions_only`` promises that the lease processes no answer after
        it opens. Scoped cards that cannot be predicted at all (v2o before a
        card's first learning step) are then left out: no recurrent state is
        read for them, so a card the checkpoint has never seen does not force
        the complete state.
        """

        if gpu_prediction_math is not None and (
            gpu_prediction_math not in {"fp16", "fp32"}
        ):
            raise ValueError("Unsupported scoped GPU prediction math.")
        requested_cards = None if scope_cards is None else _dedupe_scope_cards(scope_cards)
        token = object()
        self._reserve_scoped_runtime(token, progress)

        def open_runtime() -> CheckpointResult:
            # Exclusive lease-local constructor choice. Never alter the manager's
            # configured math or checkpoint identity for a disposable benchmark.
            self._scope_gpu_prediction_math = gpu_prediction_math
            self._runtime_operation_rows = rows
            try:
                scope = requested_cards
                if predictions_only and scope is not None:
                    scope = [
                        card for card in scope if self.prediction_available(card["card_id"])
                    ]
                result = self._ensure_ready_for_prediction_impl(
                    rows,
                    progress,
                    allow_inconsistent=allow_inconsistent,
                    force_save=force_save,
                    check_consistency=check_consistency,
                    scope_cards=scope,
                )
                return result
            except BaseException:
                try:
                    self._release_scoped_runtime_state(preserve_curves=False)
                finally:
                    self._clear_scope_reservation(token)
                raise
            finally:
                self._runtime_operation_rows = None

        try:
            if self._should_use_runtime_worker():
                result = self._run_on_runtime_worker(open_runtime)
            else:
                result = open_runtime()
        except BaseException:
            # Submission itself can fail during worker shutdown, before the
            # operation's runtime cleanup has had a chance to run.
            self._clear_scope_reservation(token)
            raise
        return ScopedRuntimeLease(self, token), result

    def reserve_runtime_slot(self, progress: ProgressReporter) -> RuntimeSlotLease:
        """Reserve exclusive capacity for independently constructed transient states.

        Settings comparisons rebuild several states without reading or writing
        the user's checkpoint. Reserving the manager slot prevents a Browser
        load, Live Session, or checkpoint rebuild from overlapping those large
        caller-owned runtimes.
        """

        token = object()
        self._reserve_scoped_runtime(token, progress)
        try:
            while self.save_in_progress:
                progress.update(0, 1, "Waiting for the current RWKV checkpoint write")
                progress.check_cancelled()
                if self.wait_for_pending_save(timeout=0.1):
                    break
            if self._runtime is not None:
                raise CheckpointBusyError(
                    "Stop the active RWKV operation or Live Session before starting "
                    "a state comparison."
                )
            return RuntimeSlotLease(self, token)
        except BaseException:
            self._clear_scope_reservation(token)
            raise

    def _reserve_scoped_runtime(
        self,
        token: object,
        progress: ProgressReporter,
    ) -> None:
        requester_thread_id = threading.get_ident()
        with self._scope_condition:
            while self._active_scope_token is not None:
                if self._active_scope_requester_thread_id == requester_thread_id:
                    raise CheckpointBusyError(
                        "This task already owns an RWKV runtime scope. Close it "
                        "before opening another one."
                    )
                check_cancelled = getattr(progress, "check_cancelled", None)
                if check_cancelled is not None:
                    check_cancelled()
                self._scope_condition.wait(timeout=0.1)
            self._active_scope_token = token
            self._active_scope_requester_thread_id = requester_thread_id

    def _reserve_maintenance_slot(
        self,
        action: str,
        *,
        require_unloaded: bool = False,
    ) -> RuntimeSlotLease:
        """Claim native operation capacity before submitting any background work.

        Rebuilds and size probes initially own only a local runtime, so neither
        ``runtime_loaded`` nor ``save_in_progress`` identifies their lifetime.
        Use the same atomic reservation as scoped loads and comparisons to keep
        settings changes fail-fast and prevent overlapping large states.
        """
        token = object()
        with self._scope_condition:
            if self._active_scope_token is not None or (
                require_unloaded and self._runtime is not None
            ):
                raise CheckpointBusyError(
                    f"Stop the active RWKV operation or Live Session before {action}."
                )
            self._active_scope_token = token
            self._active_scope_requester_thread_id = threading.get_ident()
        return RuntimeSlotLease(self, token)

    def _clear_scope_reservation(self, token: object | None = None) -> bool:
        with self._scope_condition:
            if token is not None and token is not self._active_scope_token:
                return False
            self._active_scope_token = None
            self._active_scope_requester_thread_id = None
            self._scope_condition.notify_all()
            return True

    def _initialize_or_rebuild_impl(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
        *,
        partial_on_cancel: bool = True,
    ) -> CheckpointResult:
        self.wait_for_pending_save()
        if model_generation_uses_raw_collection(self.model_generation):
            # A v2o snapshot replay is one atomic native call (D18): there is
            # no partial prefix to keep, and the old durable state stays valid.
            partial_on_cancel = False
        self._release_loaded_runtime()
        previous_input_context = self._input_context
        if model_generation_uses_exact_timestamps(self.model_generation):
            # A deliberate rebuild is the explicit boundary at which a changed
            # timezone/rollover setting may establish a new canonical phase.
            if self._review_data_cache is None:
                raise CheckpointError("This generation requires review context before rebuilding.")
            self._input_context = self._input_context_from(self._review_data_cache)
        runtime = None
        try:
            runtime = new_rwkvp_runtime(
                model_id=self.model_id,
                model_generation=self.model_generation,
                process_many_mode=self.process_many_mode,
                state_precision=self.state_precision,
                gpu_prediction_math=self.gpu_prediction_math,
            )
            self._remember_runtime_metadata(runtime)
        except BaseException:
            if runtime is not None:
                _release_runtime_resources(runtime)
            self._input_context = previous_input_context
            raise
        prediction_records = PredictionRecordSet.empty()
        latest_curves_by_card: dict[int, Any] | None = {} if self.calculate_curves else None
        try:
            self._require_disk_space(
                runtime, self.store.latest_checkpoint_path, rows, before_build=True
            )
            if isinstance(self._input_context, V2oInputContext):
                prediction_records = self._rebuild_v2o_runtime(runtime, rows, progress)
            else:
                prediction_records = process_review_rows_with_predictions(
                    runtime,
                    rows,
                    progress,
                    label="Processing review history...",
                    record_set=prediction_records,
                    latest_curves_by_card=latest_curves_by_card,
                    process_many_mode=self.process_many_mode,
                    calculate_curves=self.calculate_curves,
                    input_context=self._input_context,
                )
            check_cancelled = getattr(progress, "check_cancelled", None)
            if check_cancelled is not None:
                check_cancelled()
        except CancelledError:
            partial_saved = False
            try:
                if partial_on_cancel:
                    self._latest_curves_by_card = latest_curves_by_card
                    self._latest_curves_complete = True
                    processed_count = len(prediction_records.immediate_predictions)
                    self._save_checkpoint_and_cache(
                        runtime,
                        rows[:processed_count],
                        prediction_records.slice(processed_count),
                        status="partial",
                        checkpoint_path=self.store.partial_checkpoint_path,
                        progress=ProgressReporter(),
                    )
                    partial_saved = True
            finally:
                self._release_rebuild_runtime(runtime)
                if not partial_saved:
                    self._input_context = previous_input_context
            raise
        except BaseException:
            self._release_rebuild_runtime(runtime)
            self._input_context = previous_input_context
            raise

        self._latest_curves_by_card = latest_curves_by_card
        self._latest_curves_complete = True
        try:
            return self._save_checkpoint_and_cache(
                runtime,
                rows,
                prediction_records,
                status="valid",
                checkpoint_path=self.store.latest_checkpoint_path,
                progress=progress,
            )
        except BaseException:
            self._release_rebuild_runtime(runtime)
            self._input_context = previous_input_context
            raise

    def _rebuild_v2o_runtime(
        self,
        runtime: Any,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
    ) -> PredictionRecordSet:
        """Snapshot-replay the complete collection into a new v2o runtime (D18)."""

        label = model_generation_label(self.model_generation)
        context = self._require_input_context()
        if not isinstance(context, V2oInputContext):
            raise CheckpointError(f"{label} requires its raw-collection input context.")
        check_cancelled = getattr(progress, "check_cancelled", None)
        if check_cancelled is not None:
            check_cancelled()
        progress.update(0, 1, f"Rebuilding {label} state from the complete review history")
        records = rebuild_v2o_with_fallback(
            runtime, rows, context,
            use_gpu=process_many_uses_gpu(self.process_many_mode),
            num_threads=PROCESS_MANY_THREADS,
        )
        self._v2o_applied_catalog = context.catalog
        progress.update(1, 1, f"Rebuilt {label} state from the complete review history")
        return records

    def _v2o_catalog_bytes_for_save(self) -> bytes | None:
        if not model_generation_uses_raw_collection(self.model_generation):
            return None
        catalog = self._v2o_applied_catalog
        if catalog is None:
            catalog = self._v2o_durable_catalog()
        if catalog is None:
            raise CheckpointError(
                f"The applied {model_generation_label(self.model_generation)} catalog is "
                "unknown; reload review history."
            )
        return catalog.to_bytes()

    def _v2o_model_identity(self) -> dict[str, Any] | None:
        """The configured weight set's identity (v2o goal D5; v3o's, v3o goal D8)."""
        if not model_generation_uses_raw_collection(self.model_generation):
            return None
        return raw_collection_model(self.model_generation).model_identity(self.model_id)

    def _v2o_durable_catalog(self) -> V2oCatalog | None:
        """The catalog bound to the active durable v2o checkpoint, verified."""

        if not model_generation_uses_raw_collection(self.model_generation):
            return None
        checkpoint_path = self.store.active_checkpoint_path()
        if checkpoint_path is None:
            return None
        binding = self.store.manifest().get(V2O_CATALOG_MANIFEST_KEY)
        key = (str(checkpoint_path), json.dumps(binding, sort_keys=True))
        cached = self._v2o_durable_catalog_cache
        if cached is not None and cached[:2] == key:
            return cached[2]
        catalog = read_v2o_catalog_sidecar(
            checkpoint_path, binding, model_generation=self.model_generation,
        )
        self._v2o_durable_catalog_cache = (*key, catalog)
        return catalog

    def _v2o_sync_catalog(self, runtime: Any, *, deletions: bool) -> None:
        """Apply v2o catalog upserts (before a tail) or deletions (after it), D8."""

        if not model_generation_uses_raw_collection(self.model_generation):
            return
        context = self._require_input_context()
        if not isinstance(context, V2oInputContext):
            raise CheckpointError(
                f"{model_generation_label(self.model_generation)} requires its "
                "raw-collection input context."
            )
        applied = self._v2o_applied_catalog
        if applied is None:
            applied = self._v2o_durable_catalog() or V2oCatalog({}, {})
        delta = self._v2o_catalog_deltas.delta(applied, context.catalog)
        part = delta.deletions if deletions else delta.upserts
        if part.is_empty:
            self._v2o_applied_catalog = applied
            return
        apply_v2o_catalog_delta(runtime, part)
        updated = applied.applying(part)
        self._v2o_applied_catalog = updated
        # The other part is all that is left between the two catalogs now.
        self._v2o_catalog_deltas.remember(
            updated, context.catalog, delta.upserts if deletions else delta.deletions
        )

    def _v2o_scope_cards(
        self, cards: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        """v2o selective loads take card IDs; other routes need the full state.

        RWKV-SRS resolves a selective scope from the checkpoint's own catalog and
        refuses v2o work that routes to recurrent state outside it. So a scope
        stays selective only while every scoped card is known to the durable
        catalog and still routes as it did there: the same note and home deck,
        and the same preset for that deck. Otherwise the lease loads the
        complete state and saves it, so later leases are selective again (D8).
        That covers a card first reviewed after the last save, a card moved to
        another deck, a deck whose preset changed, and a deleted card's row with
        deleted-card history on. A card that left the collection keeps its
        durable route (RWKV-SRS D33). When the card has processed reviews, such
        a change also fails the history check (goal D34), so it gets here only
        after the user continued, and a continued checkpoint is not saved: its
        leases load the complete state until a rebuild.
        """

        if cards is None:
            return None
        durable = self._v2o_durable_catalog()
        context = self._require_input_context()
        if durable is None or not isinstance(context, V2oInputContext):
            return None
        current = context.catalog
        selected: dict[int, None] = {}
        for row in cards:
            card_id = int(row["card_id"])
            durable_card = durable.cards.get(card_id)
            if durable_card is None or current.cards.get(card_id, durable_card) != durable_card:
                return None
            deck = current.decks.get(durable_card[1])
            if deck is not None:
                durable_deck = durable.decks.get(durable_card[1])
                if durable_deck is None or durable_deck[0] != deck[0]:
                    return None
            selected[card_id] = None
        return [{"card_id": card_id} for card_id in selected]

    def _v2o_scope_requires_full_state(self, cards: list[dict[str, Any]] | None) -> bool:
        if not model_generation_uses_raw_collection(self.model_generation) or cards is None:
            return False
        return self._v2o_scope_cards(cards) is None

    def _v2o_catalog_save_restores_selective_scope(
        self, cards: list[dict[str, Any]] | None,
    ) -> bool:
        """Whether saving the applied catalog would let ``cards`` load selectively.

        True while the scope needs the complete state and the loaded runtime's
        catalog is newer than the durable one. Once that catalog is saved, a
        scope that still needs the complete state gains nothing from a save.
        """

        if not self._v2o_scope_requires_full_state(cards):
            return False
        applied = self._v2o_applied_catalog
        return applied is not None and applied != self._v2o_durable_catalog()

    def _release_rebuild_runtime(
        self,
        runtime: Any,
    ) -> None:
        """Release a newly built runtime on cancellation or failed handoff."""

        if self._runtime is runtime:
            # A non-Rust background save may have accepted ownership before the
            # caller was cancelled. Let it stop touching the runtime first.
            with suppress(CheckpointError):
                self.wait_for_pending_save()
            self._release_loaded_runtime()
            self._clear_runtime_state(preserve_review_data=True)
            return
        _release_runtime_resources(runtime)
        self._clear_runtime_state(preserve_review_data=True)

    def ensure_ready_for_prediction(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
        *,
        allow_inconsistent: bool = False,
        force_save: bool = False,
        check_consistency: bool = True,
    ) -> CheckpointResult:
        with self._reserve_maintenance_slot("replacing its checkpoint state"):
            if self._should_use_runtime_worker():
                return self._run_on_runtime_worker(
                    lambda: self._ensure_ready_for_prediction_impl(
                        rows,
                        progress,
                        allow_inconsistent=allow_inconsistent,
                        force_save=force_save,
                        check_consistency=check_consistency,
                    )
                )
            return self._ensure_ready_for_prediction_impl(
                rows,
                progress,
                allow_inconsistent=allow_inconsistent,
                force_save=force_save,
                check_consistency=check_consistency,
            )

    def check_integrity(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
    ) -> CheckpointResult:
        with self._reserve_maintenance_slot("checking checkpoint history"):
            if self._should_use_runtime_worker():
                return self._run_on_runtime_worker(
                    lambda: self._check_integrity_impl(rows, progress)
                )
            return self._check_integrity_impl(rows, progress)

    def _check_integrity_impl(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
    ) -> CheckpointResult:
        self._raise_background_save_error()
        if configured_rwkv_backend() == "rust":
            checkpoint_path = self.store.active_checkpoint_path()
            if checkpoint_path is not None:
                try:
                    metadata = read_rust_checkpoint_metadata(checkpoint_path)
                except CheckpointMetadataError:
                    # Test doubles and checkpoints from unsupported future
                    # backends still get the legacy runtime validation path.
                    pass
                else:
                    self._raise_if_legacy_rust_checkpoint(metadata)
                    return self._check_rust_history_integrity_without_runtime(
                        rows,
                        progress,
                    )
        runtime = self._load_runtime(progress, cards=[])
        try:
            durable_checkpoint_path = self.store.active_checkpoint_path()
            update_checkpoint_consistency(progress, "Checking checkpoint integrity")
            mismatch = self._runtime_history_mismatch(runtime, rows)
            if mismatch is not None:
                reloaded_runtime = self._reload_runtime_from_durable_checkpoint(
                    progress,
                )
                if reloaded_runtime is not runtime:
                    runtime = reloaded_runtime
                    update_checkpoint_consistency(
                        progress,
                        "Rechecking durable checkpoint integrity",
                    )
                    mismatch = self._runtime_history_mismatch(runtime, rows)
            day_boundary_moved = (
                mismatch is None and self._v2o_day_boundary_regrouped_reviews(rows)
            )
            if mismatch is not None or day_boundary_moved:
                self._invalidate_history_verification()
                self._durable_writer.write_manifest(
                    runtime,
                    "invalid",
                    durable_checkpoint_path,
                )
                if mismatch is None:
                    raise DayBoundaryChangedError(_DAY_BOUNDARY_CHANGED_MESSAGE)
                raise _inconsistent_history_error(
                    mismatch,
                    "The loaded RWKV checkpoint is inconsistent with the current review "
                    "history.",
                    "Rebuild it before relying on predictions.",
                )
            self._mark_history_verified(rows)
            return CheckpointResult(
                status=self._current_durable_status(),
                processed_review_count=int(getattr(runtime, "processed_review_count", 0)),
                last_review_id=getattr(runtime, "last_review_id", None),
                checkpoint_path=str(durable_checkpoint_path or ""),
            )
        finally:
            self._release_loaded_runtime()
            self._clear_runtime_state(preserve_review_data=True)

    def _check_rust_history_integrity_without_runtime(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
    ) -> CheckpointResult:
        checkpoint_path = self.store.active_checkpoint_path()
        if checkpoint_path is None:
            raise self._no_checkpoint_error()
        update_checkpoint_consistency(progress, "Reading checkpoint history metadata")
        try:
            metadata = read_rust_checkpoint_metadata(checkpoint_path)
            # The raw-collection generations ask what differs (v3o goal D4).
            raw_collection = is_raw_collection_model_version(metadata.model_version)
            try:
                check_checkpoint_history = (
                    require_rwkv_checkpoint_history_mismatch(backend="rust")
                    if raw_collection
                    else require_rwkv_checkpoint_history_consistency(backend="rust")
                )
            except DependencyError:
                check_checkpoint_history = None
            if check_checkpoint_history is None:
                # Preserve compatibility with test doubles and an older staged
                # dependency. Current bundles always take the native path. v2o
                # has no other: this raises for it.
                mismatch = (
                    None
                    if checkpoint_history_is_consistent(metadata, rows)
                    else _HISTORY_DIFFERS
                )
            else:
                catalog_tables: dict[str, Any] = {}
                if raw_collection:
                    consistency_input = v2o_revlog_batch(rows)
                    catalog_tables = _v2o_history_check_tables(self._require_input_context())
                else:
                    ReviewBatch = require_rwkv_review_batch(backend="rust")
                    consistency_input = native_review_batch_for_rows(ReviewBatch, rows)
                answer = check_checkpoint_history(
                    checkpoint_path,
                    consistency_input,
                    **catalog_tables,
                )
                if raw_collection:
                    mismatch = _rwkv_srs_history_answer(answer)
                else:
                    mismatch = None if bool(answer) else _HISTORY_DIFFERS
        except CheckpointMetadataError as exc:
            raise CheckpointError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise CheckpointError(str(exc)) from exc
        day_boundary_moved = mismatch is None and self._v2o_day_boundary_regrouped_reviews(rows)
        if mismatch is not None or day_boundary_moved:
            self._invalidate_history_verification()
            manifest = self.store.manifest()
            manifest["status"] = "invalid"
            self.store.write_manifest(manifest)
            if mismatch is None:
                raise DayBoundaryChangedError(_DAY_BOUNDARY_CHANGED_MESSAGE)
            raise _inconsistent_history_error(
                mismatch,
                "The durable RWKV checkpoint history fingerprint is inconsistent "
                "with the current review history.",
                "Rebuild it before relying on predictions.",
            )
        self._mark_history_verified(rows)
        update_checkpoint_consistency(progress, "Checkpoint review history verified")
        return CheckpointResult(
            status=self._current_durable_status(),
            processed_review_count=metadata.processed_review_count,
            last_review_id=metadata.last_review_id,
            checkpoint_path=str(checkpoint_path),
        )

    def _ensure_ready_for_prediction_impl(
        self,
        rows: list[dict[str, Any]],
        progress: ProgressReporter,
        *,
        allow_inconsistent: bool = False,
        force_save: bool = False,
        check_consistency: bool = True,
        scope_cards: list[dict[str, Any]] | None = None,
    ) -> CheckpointResult:
        if isinstance(rows, CheckpointTailRows) and force_save:
            raise CheckpointError(
                "A virtual checkpoint history cannot be used for a durable save; "
                "reload complete review history first."
            )
        self._raise_background_save_error()
        runtime_cards = _runtime_scope_cards(
            rows,
            scope_cards,
            pending_start=self._pending_start(
                rows,
                processed_count=self._manifest_processed_review_count(),
                last_review_id=self.store.manifest().get("last_review_id"),
            ),
        )
        runtime = self._load_runtime(
            progress,
            cards=runtime_cards,
        )
        if scope_cards is not None:
            actual_scope_cards = _runtime_scope_cards(
                rows,
                scope_cards,
                pending_start=self._runtime_pending_start(runtime, rows),
            )
            if _scope_key(actual_scope_cards) != _scope_key(runtime_cards):
                runtime_cards = actual_scope_cards
                runtime = self._load_runtime(
                    progress,
                    cards=runtime_cards,
                )
        durable_checkpoint_path = self.store.active_checkpoint_path()
        mismatch: str | None = None
        day_boundary_moved = False
        if check_consistency:
            if self._history_verification_is_current(rows):
                update_checkpoint_consistency(
                    progress,
                    "Checkpoint consistency is already verified",
                )
            else:
                update_checkpoint_consistency(progress, "Checking checkpoint consistency")
                mismatch = self._runtime_history_mismatch(runtime, rows)
                if mismatch is not None:
                    reloaded_runtime = self._reload_runtime_from_durable_checkpoint(
                        progress,
                    )
                    if reloaded_runtime is not runtime:
                        runtime = reloaded_runtime
                        update_checkpoint_consistency(
                            progress,
                            "Rechecking durable checkpoint consistency",
                        )
                        mismatch = self._runtime_history_mismatch(runtime, rows)
                if mismatch is None and self._v2o_day_boundary_regrouped_reviews(rows):
                    # The history is intact; the days it is counted in are not
                    # Anki's any more. v1 asks for a rebuild here, so v2o does.
                    day_boundary_moved = True
        elif not self._checkpoint_lineage_is_current():
            raise CheckpointError(
                "RWKV checkpoint must be verified before incremental updates."
            )

        if mismatch is not None or day_boundary_moved:
            self._invalidate_history_verification()
            manifest = self.store.manifest()
            acknowledged = bool(manifest.get("inconsistent_acknowledged"))
            self._durable_writer.write_manifest(runtime, "invalid", durable_checkpoint_path)
            if not (allow_inconsistent or acknowledged):
                if mismatch is None:
                    raise DayBoundaryChangedError(_DAY_BOUNDARY_CHANGED_MESSAGE)
                raise _inconsistent_history_error(
                    mismatch,
                    "The loaded RWKV checkpoint is inconsistent with the current "
                    "review history.",
                    "Rebuild it, or acknowledge the inconsistency before using predictions.",
                )
        self._mark_history_verified(rows, incremental=not check_consistency)
        cache_binding_verified = self._restore_evaluation_cache_validation_from_binding()
        if cache_binding_verified:
            update_checkpoint_curve_data(
                progress,
                (
                    "Verified checkpoint-bound RWKV curve data"
                    if self.calculate_curves
                    else "Verified checkpoint-bound RWKV evaluation data"
                ),
            )
        pending = rows[self._runtime_pending_start(runtime, rows) :]
        pending_card_ids = {int(row["card_id"]) for row in pending}
        if self.calculate_curves and pending_card_ids:
            update_checkpoint_curve_data(progress, "Loading cached RWKV curve data")
            self._ensure_latest_curves_loaded(rows, card_ids=pending_card_ids)
        elif self.status() == "stale_cache":
            if self.calculate_curves:
                update_checkpoint_curve_data(progress, "Checking cached RWKV curve data")
                self._ensure_latest_curves_loaded(rows)
            else:
                raise StaleCheckpointDataError(
                    "RWKV evaluation cache is missing or stale. Rebuild the checkpoint "
                    "to recreate its immediate-prediction data."
                )
        else:
            if not cache_binding_verified:
                self._validate_unbound_evaluation_cache(rows)
            update_checkpoint_curve_data(progress, "Scoped checkpoint state ready")

        was_partial = self.store.checkpoint_status() == "partial"
        if pending or (force_save and self._runtime_dirty) or was_partial:
            progress.update(0, 1, "Preparing checkpoint update")
            self.wait_for_pending_save()
            runtime = self._load_runtime(
                progress,
                cards=runtime_cards,
            )
            durable_checkpoint_path = self.store.active_checkpoint_path()
            was_partial = self.store.checkpoint_status() == "partial"
            pending = rows[self._runtime_pending_start(runtime, rows) :]
            pending_card_ids = {int(row["card_id"]) for row in pending}
            if self.calculate_curves and pending_card_ids:
                update_checkpoint_curve_data(progress, "Loading cached RWKV curve data")
                self._ensure_latest_curves_loaded(rows, card_ids=pending_card_ids)

        # D8: catalog upserts before the tail (so new cards exist before their
        # first answer, and moves apply to later rows and queries), deletions
        # after it (tail reviews of a later-deleted card happened while present).
        self._v2o_sync_catalog(runtime, deletions=False)
        # A scope whose cards changed routes loaded the complete state. Saving
        # the catalog applied above lets later leases load selectively again.
        # A continued inconsistent checkpoint gets neither of v2o's own saves
        # (its evaluation cache may no longer match the history) and loads the
        # complete state for such scopes until a rebuild.
        v2o_can_save = not self._v2o_history_is_continued_inconsistent()
        v2o_catalog_save = v2o_can_save and self._v2o_catalog_save_restores_selective_scope(
            runtime_cards
        )
        if pending:
            start_count = int(getattr(runtime, "processed_review_count", 0))
            unsaved_count = len(self._unsaved_prediction_records.immediate_predictions)
            durable_prefix_count = start_count - unsaved_count
            processed_since_save = unsaved_count + len(pending)
            should_save = (
                force_save
                or processed_since_save >= self.checkpoint_save_interval
                or was_partial
                # A v2o tail with identities unknown to the durable catalog needs
                # the full state; saving it lets later leases stay selective.
                or (
                    v2o_can_save
                    and self._v2o_scope_requires_full_state(
                        [{"card_id": int(row["card_id"])} for row in pending]
                    )
                )
                or v2o_catalog_save
            )
            if should_save and self.calculate_curves:
                progress.update(0, 1, "Preparing cached evaluation data for save")
                self._ensure_latest_curves_loaded(rows)
            prefix_records = PredictionRecordSet.empty()
            if should_save:
                prefix = self._durable_prediction_record_prefix(rows, durable_prefix_count)
                if prefix is not None:
                    prefix_records = prefix
                elif v2o_can_save or force_save:
                    raise PredictionCacheError(_STALE_PREDICTION_CACHE_MESSAGE)
                else:
                    # v3o goal D4 (defect 4 of v0.1.3): after "Continue Anyway"
                    # with changed reviews the durable cache no longer matches
                    # the history, so the tail stays unsaved until a rebuild and
                    # each lease replays it. Moved cards leave the reviews and
                    # the cache alone; such a checkpoint saves as before.
                    should_save = False

            if should_save and was_partial:  # The rest of a cancelled build.
                self._require_disk_space(
                    runtime, self.store.latest_checkpoint_path, rows, before_build=True
                )
            prediction_records = self._process_pending(runtime, pending, progress)
            self._remember_runtime_metadata(runtime)
            self._v2o_sync_catalog(runtime, deletions=True)
            if should_save:
                full_prediction_records = PredictionRecordSet.combine(
                    prefix_records,
                    self._unsaved_prediction_records,
                    prediction_records,
                )
                return self._save_checkpoint_and_cache(
                    runtime,
                    rows[: len(full_prediction_records.immediate_predictions)],
                    full_prediction_records,
                    status=self._current_durable_status(),
                    checkpoint_path=self.store.latest_checkpoint_path,
                    progress=progress,
                    durable_prefix_count=durable_prefix_count,
                )
            else:
                self._runtime_dirty = True
                self._unsaved_prediction_records.extend(prediction_records)
        else:
            self._v2o_sync_catalog(runtime, deletions=True)
            if v2o_catalog_save:
                self._runtime_dirty = True
                force_save = True

        if force_save and self._runtime_dirty:
            start_count = int(getattr(runtime, "processed_review_count", 0))
            unsaved_count = len(self._unsaved_prediction_records.immediate_predictions)
            durable_prefix_count = start_count - unsaved_count
            progress.update(0, 1, "Preparing cached evaluation data for save")
            prefix_records = self._prediction_record_prefixes_for_durable_update(
                rows,
                durable_prefix_count,
            )
            full_prediction_records = PredictionRecordSet.combine(
                prefix_records,
                self._unsaved_prediction_records,
            )
            return self._save_checkpoint_and_cache(
                runtime,
                rows[: len(full_prediction_records.immediate_predictions)],
                full_prediction_records,
                status=self._current_durable_status(),
                checkpoint_path=self.store.latest_checkpoint_path,
                progress=progress,
                durable_prefix_count=durable_prefix_count,
            )

        if was_partial and int(getattr(runtime, "processed_review_count", 0)) == len(rows):
            progress.update(0, 1, "Preparing checkpoint save")
            cache_records = self._load_available_prediction_records(rows)
            if cache_records is not None and _record_set_covers(
                cache_records,
                self._prediction_cache_specs,
                len(rows),
            ):
                return self._save_checkpoint_and_cache(
                    runtime,
                    rows,
                    cache_records,
                    status=self._current_durable_status(),
                    checkpoint_path=self.store.latest_checkpoint_path,
                    progress=progress,
                )

        status = self._current_durable_status()
        if not pending and not self._runtime_dirty:
            progress.update(1, 1, "Checkpoint is already saved")
            return self._durable_writer.write_manifest(
                runtime,
                status,
                self.store.active_checkpoint_path(),
            )

        return CheckpointResult(
            status=status,
            processed_review_count=self._runtime_processed_count(),
            last_review_id=self._runtime_last_review_id_value(),
            checkpoint_path=str(durable_checkpoint_path or ""),
        )

    def acknowledge_inconsistent_checkpoint(self) -> None:
        manifest = self.store.manifest()
        manifest["inconsistent_acknowledged"] = True
        manifest["status"] = "invalid"
        self.store.write_manifest(manifest)

    def predict_many(
        self,
        rows: list[dict[str, Any]],
        *,
        batch_size: int | None = None,
        allow_gpu: bool = True,
    ) -> list[float]:
        effective_batch_size = self._effective_predict_many_batch_size(batch_size)
        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(
                lambda: self._predict_many_impl(
                    rows,
                    batch_size=effective_batch_size,
                    allow_gpu=allow_gpu,
                )
            )
        return self._predict_many_impl(
            rows,
            batch_size=effective_batch_size,
            allow_gpu=allow_gpu,
        )

    def process_one(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        """Process one review on the loaded runtime without durable cache bookkeeping.

        This is intended for live-review transient state. Durable checkpoint and
        evaluation-cache updates should continue to use the normal checkpoint
        update path, which can rebuild all required prediction cache columns.
        """
        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(lambda: self._process_one_impl(row))
        return self._process_one_impl(row)

    def _process_one_impl(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        process_row = runtime_process_row_input(
            self._runtime,
            row,
            input_context=self._input_context,
            model_generation=self.model_generation,
        )

        result = _normalized_scalar_process_result(
            self._runtime.process(
                process_row,
                return_curves=self.calculate_curves,
            ),
            return_curves=self.calculate_curves,
        )
        return result

    def _process_simulation_one_impl(
        self,
        row: dict[str, Any],
        *,
        return_curves: bool,
    ) -> tuple[float | None, Any | None]:
        if not model_generation_supports_behavior_lab(self.model_generation):
            raise ValueError(
                f"Behavior Lab is unavailable for {model_generation_label(self.model_generation)}."
            )
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        process_row = runtime_process_row_input(
            self._runtime,
            row,
            input_context=self._input_context,
            model_generation=self.model_generation,
        )
        effective_return_curves = bool(return_curves) and not runtime_uses_exact_timestamps(
            self._runtime,
            model_generation=self.model_generation,
        )
        result = self._runtime.process(
            process_row,
            return_curves=effective_return_curves,
        )
        return _normalized_scalar_process_result(
            result,
            return_curves=effective_return_curves,
        )

    def _process_simulation_many_impl(
        self,
        rows: list[dict[str, Any]],
    ) -> list[float]:
        if not model_generation_supports_behavior_lab(self.model_generation):
            raise ValueError(
                f"Behavior Lab is unavailable for {model_generation_label(self.model_generation)}."
            )
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        if not rows:
            return []
        process_many = getattr(self._runtime, "process_many", None)
        if callable(process_many):
            process_input = runtime_process_many_input(
                self._runtime,
                rows,
                input_context=self._input_context,
                model_generation=self.model_generation,
            )
            return [
                float(value)
                for value in process_many(
                    process_input,
                    return_curves=False,
                )
            ]
        return [
            float(
                self._runtime.process(
                    runtime_process_row_input(
                        self._runtime,
                        row,
                        input_context=self._input_context,
                        model_generation=self.model_generation,
                    ),
                    return_curves=False,
                )
            )
            for row in rows
        ]

    def undoable_process_one(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        """Process one live-review row and keep Rust-side state undoable."""
        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(lambda: self._undoable_process_one_impl(row))
        return self._undoable_process_one_impl(row)

    def _undoable_process_one_impl(self, row: dict[str, Any]) -> tuple[float | None, Any]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        process_row = runtime_process_row_input(
            self._runtime,
            row,
            input_context=self._input_context,
            model_generation=self.model_generation,
        )

        result = _normalized_scalar_process_result(
            self._runtime.undoable_process(
                process_row,
                return_curves=self.calculate_curves,
            ),
            return_curves=self.calculate_curves,
        )

        return result

    def undo_last_process(self) -> int:
        """Undo the latest live-review runtime process and return remaining depth."""
        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(self._undo_last_process_impl)
        return self._undo_last_process_impl()

    def _undo_last_process_impl(self) -> int:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        depth = int(self._runtime.undo_last_process())
        return depth

    def current_undo_depth(self) -> int:
        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(self._current_undo_depth_impl)
        return self._current_undo_depth_impl()

    def _current_undo_depth_impl(self) -> int:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        return int(self._runtime.current_undo_depth)

    def _predict_many_impl(
        self,
        rows: list[dict[str, Any]],
        *,
        batch_size: int | None,
        allow_gpu: bool = True,
    ) -> list[float]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        if not rows:
            return []
        if isinstance(self._input_context, V2oInputContext):
            # v2o raises for a card without a retained answer (D10). Never send
            # one: it has no prediction, reported as NaN like other unpredicted
            # values, and the available rows keep their order.
            known = self._input_context.availability.available
            if not known.issuperset([row["card_id"] for row in rows]):
                available = [
                    index for index, row in enumerate(rows)
                    if self._input_context.prediction_available(row["card_id"])
                ]
                values = [float("nan")] * len(rows)
                if available:
                    predicted = self._predict_many_impl_rows(
                        [rows[index] for index in available],
                        batch_size=batch_size, allow_gpu=allow_gpu,
                    )
                    for index, value in zip(available, predicted, strict=True):
                        values[index] = value
                return values
        return self._predict_many_impl_rows(rows, batch_size=batch_size, allow_gpu=allow_gpu)

    def prediction_available(self, card_id: Any) -> bool:
        """Whether the loaded generation can predict this card at all (v2o D10)."""

        if isinstance(self._input_context, V2oInputContext):
            return self._input_context.prediction_available(card_id)
        return True

    def _predict_many_impl_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        batch_size: int | None,
        allow_gpu: bool = True,
    ) -> list[float]:
        mode = self._effective_predict_many_mode
        gpu_mode = allow_gpu and predict_many_uses_gpu(mode)
        with self._v2o_continued_checkpoint_refusals():
            if gpu_mode and self._loaded_runtime_gpu_is_ready():
                # RWKV-SRS owns the recoverability decision. In particular, it
                # retries only GpuError instances explicitly marked safe for a
                # CPU retry; caller errors and non-recoverable device failures
                # must continue to surface instead of being hidden here.
                values = _call_runtime_predict_many(
                    self._runtime,
                    rows,
                    batch_size=batch_size,
                    mode="gpu",
                    fallback_mode=PREDICT_MANY_FAST_MODE,
                    input_context=self._input_context,
                    model_generation=self.model_generation,
                )
            else:
                # Small interactive callers may deliberately skip GPU dispatch,
                # and a failed availability probe has not mutated prediction state.
                fast = predict_many_uses_gpu(mode) or predict_many_uses_fast(mode)
                values = _call_runtime_predict_many(
                    self._runtime,
                    rows,
                    batch_size=batch_size,
                    mode="fast" if fast else "oracle",
                    input_context=self._input_context,
                    model_generation=self.model_generation,
                )
        if gpu_mode:
            self._remember_gpu_use()
        return values

    def _runtime_live_process_row(
        self,
        row: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        return runtime_process_row_input(
            self._runtime,
            row,
            input_context=self._input_context,
            model_generation=self.model_generation,
        )

    def _runtime_live_candidates(self, candidates: Iterable[Any]) -> tuple[Any, ...]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        materialized = tuple(candidates)
        if not runtime_uses_exact_timestamps(
            self._runtime,
            model_generation=self.model_generation,
        ):
            return materialized
        converted: list[Any] = []
        for seed in materialized:
            row = getattr(seed, "row", None)
            if row is None:
                raise TypeError("RWKV Live Session candidates must expose a row.")
            converted.append(
                replace(
                    seed,
                    row=runtime_live_candidate_row_input(
                        self._runtime,
                        row,
                        input_context=self._input_context,
                        model_generation=self.model_generation,
                    ),
                )
            )
        return tuple(converted)

    def _runtime_live_kwargs(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        values = dict(kwargs)
        runtime = self._runtime
        if runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        if runtime_uses_exact_timestamps(runtime, model_generation=self.model_generation):
            label = model_generation_label(self.model_generation)
            if values.get("target_timestamp_seconds") is not None:
                raise ValueError(
                    f"{label} Live prediction accepts target_timestamp_ms, "
                    "not target_timestamp_seconds."
                )
            values.pop("target_timestamp_seconds", None)
            if values.get("target_timestamp_ms") is None:
                raise ValueError(f"{label} Live prediction requires target_timestamp_ms.")
            values["rollover_phase_ms"] = self._require_input_context().rollover_phase_ms
        else:
            if values.get("target_timestamp_ms") is not None:
                raise ValueError(
                    "v1 Live prediction accepts target_timestamp_seconds, not target_timestamp_ms."
                )
            values.pop("target_timestamp_ms", None)
            if values.get("target_timestamp_seconds") is None:
                raise ValueError("v1 Live prediction requires target_timestamp_seconds.")
        return values

    def _effective_predict_many_batch_size(self, batch_size: int | None) -> int | None:
        if batch_size is not None:
            return _positive_optional_int(batch_size) or self.predict_many_batch_size
        return self.predict_many_batch_size

    def _loaded_runtime_gpu_is_ready(self) -> bool:
        if self._runtime_gpu_ready is not None:
            return self._runtime_gpu_ready
        runtime = self._runtime
        check = getattr(runtime, "gpu_available", None)
        if not callable(check):
            self._disable_gpu_for_loaded_runtime(
                RuntimeError("The loaded rwkv-srs runtime has no GPU availability API.")
            )
            return False
        try:
            ready = bool(check("predict"))
        except (RuntimeError, ValueError) as exc:
            self._disable_gpu_for_loaded_runtime(exc)
            return False
        if not ready:
            self._disable_gpu_for_loaded_runtime(_gpu_refusal(runtime))
            return False
        self._runtime_gpu_ready = True
        self._runtime_gpu_failure = None
        return True

    def _disable_gpu_for_loaded_runtime(self, error: BaseException) -> None:
        self._runtime_gpu_ready = False
        self._runtime_gpu_failure = str(error)
        release = getattr(self._runtime, "release_gpu", None)
        if callable(release):
            with suppress(Exception):
                release()

    def _remember_gpu_use(self) -> None:
        """Keep for GPU Details what the latest predictions in a GPU mode ran on.

        RWKV-SRS has no profile of its GPU predictor when the CPU predicted instead.
        """

        with suppress(Exception):
            remember_gpu_predictions(GPUPredictionUse(
                at=time.time(),
                model_generation=self.model_generation,
                requested_math=self._scope_gpu_prediction_math or self.gpu_prediction_math,
                profile=self._runtime.gpu_profile("predict"),
                failure=self._runtime_gpu_failure or "",
            ))

    def update_live_gpu_use(self) -> bool:
        """The same for a Live Session that is running in a GPU mode; False without one.

        Asked when GPU Details opens and when the session ends, not after every
        answer: RWKV-SRS can move the session to FP32 arithmetic or the CPU at any
        prediction.
        """

        token = self._live_gpu_scope_token
        if token is None or token is not self._active_scope_token:
            return False
        try:
            self._run_scoped_call(token, self._remember_gpu_use)
        except CheckpointError:  # the scope closed in the meantime
            return False
        return True

    def _scoped_predict_many(
        self,
        token: object,
        rows: list[dict[str, Any]],
        *,
        batch_size: int | None,
        allow_gpu: bool,
    ) -> list[float]:
        effective_batch_size = self._effective_predict_many_batch_size(batch_size)
        return self._run_scoped_call(
            token,
            lambda: self._predict_many_impl(
                rows,
                batch_size=effective_batch_size,
                allow_gpu=allow_gpu,
            ),
        )

    def _scoped_benchmark_predict_many(
        self,
        token: object,
        rows: list[dict[str, Any]],
        *,
        mode: str,
        batch_size: int | None,
    ) -> list[float]:
        return self._run_scoped_call(
            token,
            lambda: self._benchmark_predict_many_impl(
                rows,
                mode=mode,
                batch_size=batch_size,
            ),
        )

    def _scoped_predict_many_live_session(
        self,
        token: object,
        candidates: tuple[Any, ...],
        *,
        initial_target_timestamp_seconds: float | None,
        initial_target_timestamp_ms: int | None,
        initial_rollover_phase_ms: int | None,
        initial_target_day_offset: float | None = None,
        order: str,
        mode: str | None,
        batch_size: int | None,
        refresh_limit: int,
        profiling: bool,
        initial_select_limit: int,
    ):
        return self._run_scoped_call(
            token,
            lambda: self._predict_many_live_session_impl(
                candidates,
                initial_target_timestamp_seconds=initial_target_timestamp_seconds,
                initial_target_timestamp_ms=initial_target_timestamp_ms,
                initial_rollover_phase_ms=initial_rollover_phase_ms,
                initial_target_day_offset=initial_target_day_offset,
                order=order,
                mode=mode,
                batch_size=batch_size,
                refresh_limit=refresh_limit,
                profiling=profiling,
                initial_select_limit=initial_select_limit,
                strict_gpu=False,
            ),
        )

    def _scoped_benchmark_predict_many_live_session(
        self,
        token: object,
        candidates: tuple[Any, ...],
        *,
        initial_target_timestamp_seconds: float | None,
        initial_target_timestamp_ms: int | None,
        initial_rollover_phase_ms: int | None,
        initial_target_day_offset: float | None = None,
        order: str,
        mode: str,
        batch_size: int | None,
        refresh_limit: int,
        profiling: bool,
        initial_select_limit: int,
    ):
        return self._run_scoped_call(
            token,
            lambda: self._predict_many_live_session_impl(
                candidates,
                initial_target_timestamp_seconds=initial_target_timestamp_seconds,
                initial_target_timestamp_ms=initial_target_timestamp_ms,
                initial_rollover_phase_ms=initial_rollover_phase_ms,
                initial_target_day_offset=initial_target_day_offset,
                order=order,
                mode=mode,
                batch_size=batch_size,
                refresh_limit=refresh_limit,
                profiling=profiling,
                initial_select_limit=initial_select_limit,
                strict_gpu=True,
            ),
        )

    def _predict_many_live_session_impl(
        self,
        candidates: tuple[Any, ...],
        *,
        initial_target_timestamp_seconds: float | None,
        initial_target_timestamp_ms: int | None,
        initial_rollover_phase_ms: int | None,
        initial_target_day_offset: float | None = None,
        order: str,
        mode: str | None,
        batch_size: int | None,
        refresh_limit: int,
        profiling: bool,
        initial_select_limit: int,
        strict_gpu: bool,
    ):
        runtime = self._runtime
        if runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        factory = getattr(runtime, "predict_many_live_session", None)
        if not callable(factory):
            raise RuntimeError(
                "The bundled RWKV-SRS runtime does not provide predict_many_live_session()."
            )
        if runtime_uses_exact_timestamps(runtime, model_generation=self.model_generation):
            label = model_generation_label(self.model_generation)
            if initial_target_timestamp_seconds is not None:
                raise ValueError(
                    f"{label} Live prediction accepts initial_target_timestamp_ms, "
                    "not initial_target_timestamp_seconds."
                )
            if initial_target_timestamp_ms is None:
                raise ValueError(f"{label} Live prediction requires initial_target_timestamp_ms.")
            target_kwargs: dict[str, Any] = {
                "initial_target_timestamp_ms": initial_target_timestamp_ms,
                "initial_rollover_phase_ms": (self._require_input_context().rollover_phase_ms),
            }
        else:
            if initial_target_timestamp_ms is not None:
                raise ValueError(
                    "v1 Live prediction accepts initial_target_timestamp_seconds, "
                    "not initial_target_timestamp_ms."
                )
            if initial_target_timestamp_seconds is None:
                raise ValueError("v1 Live prediction requires initial_target_timestamp_seconds.")
            if initial_rollover_phase_ms is not None:
                raise ValueError("v1 Live prediction does not accept initial_rollover_phase_ms.")
            target_kwargs = {
                "initial_target_timestamp_seconds": float(initial_target_timestamp_seconds),
            }

        selected_mode = (
            normalize_predict_many_mode(mode)
            if mode is not None
            else self._effective_predict_many_mode
        )
        gpu_mode = predict_many_uses_gpu(selected_mode)
        if gpu_mode and not self._loaded_runtime_gpu_is_ready():
            reason = self._runtime_gpu_failure or "GPU prediction is unavailable."
            if strict_gpu:
                raise RuntimeError(
                    f"GPU Live Session prediction speed test is unavailable: {reason}"
                )
            # A failed production preflight should not prevent review startup.
            selected_mode = PREDICT_MANY_FAST_MODE
        if strict_gpu and predict_many_uses_gpu(selected_mode):
            self._require_benchmark_gpu_math()
        resolved_batch_size = self._effective_predict_many_batch_size(batch_size)
        kwargs: dict[str, Any] = {
            "order": str(order),
            "mode": str(selected_mode),
            "batch_size": resolved_batch_size,
            "refresh_limit": int(refresh_limit),
            "profiling": bool(profiling),
            "initial_select_limit": int(initial_select_limit),
            **target_kwargs,
        }
        if not model_generation_uses_exact_timestamps(self.model_generation):
            kwargs["initial_target_day_offset"] = float(initial_target_day_offset)
        if predict_many_uses_gpu(selected_mode) and not strict_gpu:
            # The native session applies this to construction and every later
            # refresh/reconciliation. Its switch to Fast is sticky, preserving
            # candidate rank and paired undo state.
            kwargs["fallback_mode"] = PREDICT_MANY_FAST_MODE
        seeds = self._runtime_live_candidates(candidates)
        with self._v2o_continued_checkpoint_refusals():
            native = factory(seeds, **kwargs)
        if gpu_mode and not strict_gpu:
            self._live_gpu_scope_token = self._active_scope_token
            self._remember_gpu_use()
        return native

    def _benchmark_predict_many_impl(
        self,
        rows: list[dict[str, Any]],
        *,
        mode: str,
        batch_size: int | None,
    ) -> list[float]:
        if self._runtime is None:
            raise MissingCheckpointError("No RWKV runtime is loaded.")
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in PREDICT_MANY_MODES:
            raise ValueError(f"Unsupported predict_many speed-test mode: {mode!r}.")
        if normalized_mode == "gpu" and not self._loaded_runtime_gpu_is_ready():
            reason = self._runtime_gpu_failure or "GPU prediction is unavailable."
            raise RuntimeError(f"GPU predict_many speed test is unavailable: {reason}")
        if normalized_mode == "gpu":
            self._require_benchmark_gpu_math()
        with self._v2o_continued_checkpoint_refusals():
            values = _call_runtime_predict_many(
                self._runtime,
                rows,
                batch_size=_positive_optional_int(batch_size),
                mode=normalized_mode,
                input_context=self._input_context,
                model_generation=self.model_generation,
            )
        if normalized_mode == "gpu":
            self._require_benchmark_gpu_math(after_prediction=True)
        return values

    def _require_benchmark_gpu_math(self, *, after_prediction: bool = False) -> None:
        """Refuse a benchmark whose runtime computes with other GPU arithmetic.

        Before a measurement this initializes the predictor and reads what it
        runs. RWKV-SRS also checks FP16 arithmetic while it runs (native API
        84) and answers with FP32 arithmetic from the first failed check on,
        so the same question is asked again ``after_prediction``.
        """

        requested = self._scope_gpu_prediction_math or self.gpu_prediction_math
        if getattr(self._runtime, "gpu_prediction_math", "fp32") != requested:
            raise RuntimeError("The benchmark runtime did not honor its GPU arithmetic choice.")
        read_profile = getattr(
            self._runtime, "gpu_profile" if after_prediction else "initialize_gpu", None,
        )
        if not callable(read_profile):
            raise RuntimeError("GPU benchmarks require native GPU profile validation.")
        profile = read_profile("predict") or {}
        if profile.get("prediction_math") != requested:
            label = "GPU (Full FP16)" if requested == "fp16" else "GPU"
            raise RuntimeError(
                f"{label} is unavailable; refusing to benchmark "
                "a different kernel under the requested label. "
                + str(profile.get("prediction_math_fallback_reason") or "Kernel unavailable.")
            )

    def _scoped_process_one(
        self,
        token: object,
        row: dict[str, Any],
    ) -> tuple[float | None, Any]:
        return self._run_scoped_call(token, lambda: self._process_one_impl(row))

    def _scoped_process_simulation_one(
        self,
        token: object,
        row: dict[str, Any],
        *,
        return_curves: bool,
    ) -> tuple[float | None, Any | None]:
        return self._run_scoped_call(
            token,
            lambda: self._process_simulation_one_impl(
                row,
                return_curves=return_curves,
            ),
        )

    def _scoped_process_simulation_many(
        self,
        token: object,
        rows: list[dict[str, Any]],
    ) -> list[float]:
        return self._run_scoped_call(
            token,
            lambda: self._process_simulation_many_impl(rows),
        )

    def _scoped_undoable_process_one(
        self,
        token: object,
        row: dict[str, Any],
    ) -> tuple[float | None, Any]:
        return self._run_scoped_call(
            token,
            lambda: self._undoable_process_one_impl(row),
        )

    def _scoped_undo_last_process(self, token: object) -> int:
        return self._run_scoped_call(token, self._undo_last_process_impl)

    def _scoped_current_undo_depth(self, token: object) -> int:
        return self._run_scoped_call(token, self._current_undo_depth_impl)

    def _scoped_evaluation_prediction_tail(
        self,
        token: object,
    ) -> PredictionTailSnapshot:
        return self._run_scoped_call(token, self._evaluation_prediction_tail_impl)

    def _evaluation_prediction_tail_impl(self) -> PredictionTailSnapshot:
        immediate = tuple(self._unsaved_prediction_records.immediate_predictions)
        predict_ahead = tuple(self._unsaved_prediction_records.predict_ahead_predictions)
        if self.calculate_curves and len(predict_ahead) != len(immediate):
            raise PredictionCacheError(
                "Transient RWKV prediction columns are not aligned with each other."
            )
        if not self.calculate_curves and predict_ahead:
            raise PredictionCacheError(
                "Transient RWKV curve predictions exist while curve calculation is disabled."
            )
        processed_count = self._runtime_processed_count()
        start_index = processed_count - len(immediate)
        if start_index < 0:
            raise PredictionCacheError(
                "Transient RWKV predictions exceed the loaded runtime history."
            )
        return PredictionTailSnapshot(
            start_index=start_index,
            immediate_predictions=immediate,
            predict_ahead_predictions=predict_ahead,
        )

    def _run_scoped_call(self, token: object, op):
        def call():
            self._require_active_scope_token(token)
            return op()

        if self._should_use_runtime_worker():
            return self._run_on_runtime_worker(call)
        return call()

    def _require_active_scope_token(self, token: object) -> None:
        if token is not self._active_scope_token:
            raise MissingCheckpointError(
                "This RWKV runtime scope has already been closed or replaced."
            )

    def _scoped_runtime_contains_card(self, token: object, card_id: int) -> bool:
        with self._scope_condition:
            if token is not self._active_scope_token or self._runtime is None:
                return False
            scope_cards = self._loaded_scope_cards
            if scope_cards is None:
                return True
            return any(int(card.get("card_id", -1)) == int(card_id) for card in scope_cards)

    def _scoped_runtime_contained_card_ids(
        self,
        token: object,
        card_ids: set[int],
    ) -> set[int]:
        with self._scope_condition:
            if token is not self._active_scope_token or self._runtime is None:
                return set()
            scope_cards = self._loaded_scope_cards
            if scope_cards is None:
                return set(card_ids)
            loaded = {
                int(card["card_id"]) for card in scope_cards if card.get("card_id") is not None
            }
            return loaded.intersection(card_ids)

    def _close_scoped_runtime(self, token: object) -> None:
        def close() -> None:
            with self._scope_condition:
                if token is not self._active_scope_token:
                    return
            try:
                self._release_scoped_runtime_state()
            finally:
                # Keep the reservation in place until recurrent state is gone.
                # Otherwise a non-Rust requester could start loading the next
                # scope concurrently with this release.
                self._clear_scope_reservation(token)

        if self._should_use_runtime_worker():
            self._run_on_runtime_worker(close)
        else:
            close()

    def _release_scoped_runtime_state(self, *, preserve_curves: bool = True) -> None:
        with suppress(CheckpointError):
            self.wait_for_pending_save()
        preserve_selected_curves = preserve_curves and not self._latest_curves_complete
        try:
            self._release_loaded_runtime()
            self._clear_runtime_state(
                preserve_review_data=True,
                preserve_curves=preserve_selected_curves,
            )
        finally:
            self._scope_gpu_prediction_math = None

    def unload(self) -> None:
        with self._runtime_worker_condition:
            worker = self._runtime_worker
            on_worker = worker is not None and worker.is_worker_thread()
            if not on_worker:
                if self._runtime_worker_unloading:
                    # A concurrent caller owns teardown. Wait for that teardown
                    # without touching any replacement worker opened afterward.
                    while self._runtime_worker_unloading:
                        self._runtime_worker_condition.wait()
                    return
                self._runtime_worker_unloading = True
        if on_worker:
            self._unload_impl()
            return
        try:
            if worker is None:
                self._unload_impl()
            else:
                # Reject new work before queuing cleanup; previously work could
                # reopen native state between cleanup and the stop sentinel.
                worker.stop(finalize=self._unload_impl)
        finally:
            with self._runtime_worker_condition:
                if self._runtime_worker is worker:
                    self._runtime_worker = None
                self._runtime_worker_unloading = False
                self._runtime_worker_condition.notify_all()

    def _unload_impl(self) -> None:
        with suppress(CheckpointError):
            self.wait_for_pending_save()
        try:
            self._release_loaded_runtime()
            self._clear_runtime_state(preserve_review_data=False)
        finally:
            self._scope_gpu_prediction_math = None
            self._clear_scope_reservation()

    def release_runtime(self, *, preserve_review_data: bool = True) -> None:
        """Release any non-leased runtime after maintenance work."""

        if self._active_scope_token is not None:
            raise CheckpointBusyError("An RWKV runtime scope is still active.")

        def release() -> None:
            with suppress(CheckpointError):
                self.wait_for_pending_save()
            self._release_loaded_runtime()
            self._clear_runtime_state(preserve_review_data=preserve_review_data)

        if self._should_use_runtime_worker():
            self._run_on_runtime_worker(release)
        else:
            release()

    def _clear_runtime_state(
        self,
        *,
        preserve_review_data: bool,
        preserve_curves: bool = False,
    ) -> None:
        self._loaded_path = None
        self._loaded_scope_cards = None
        self._loaded_scope_key = None
        self._v2o_applied_catalog = None
        self._runtime_processed_review_count = None
        self._runtime_last_review_id = None
        self._runtime_dirty = False
        self._runtime_gpu_ready = None
        self._runtime_gpu_failure = None
        self._clear_unsaved_prediction_records()
        if not preserve_curves:
            self._latest_curves_by_card = None
            self._latest_curves_complete = False
        if not preserve_review_data:
            self._invalidate_history_verification()
            self._review_data_cache = None
            self._input_context = None
            self._collection_rollover_phase_ms = None
            self._v2o_context_source = None
            self._review_data_cache_last_review_id = None
            self._review_data_cache_latest_collection_review_id = None

    def _load_runtime(
        self,
        progress: ProgressReporter,
        *,
        cards: list[dict[str, Any]] | None = None,
    ):
        checkpoint_path = self.store.active_checkpoint_path()
        self._require_checkpoint_selection_matches()
        if model_generation_uses_raw_collection(self.model_generation):
            cards = self._v2o_scope_cards(cards)
        scope_key = _scope_key(cards)
        if (
            self._runtime is not None
            and (checkpoint_path is None or self._loaded_path == str(checkpoint_path))
            and self._loaded_scope_key == scope_key
            and getattr(self._runtime, "gpu_prediction_math", "fp32")
            == (self._scope_gpu_prediction_math or self.gpu_prediction_math)
        ):
            return self._runtime
        if checkpoint_path is None:
            raise self._no_checkpoint_error()
        checkpoint_kwargs = self._checkpoint_load_kwargs(checkpoint_path)
        update_checkpoint_load(progress, "Loading RWKV checkpoint")
        runtime = self._open_checkpoint(checkpoint_kwargs, cards)
        self._release_loaded_runtime()
        self._runtime = runtime
        self._runtime_gpu_ready = None
        self._runtime_gpu_failure = None
        self._loaded_path = str(checkpoint_path)
        self._loaded_scope_cards = None if cards is None else list(cards)
        self._loaded_scope_key = scope_key
        self._v2o_applied_catalog = self._v2o_durable_catalog()
        self._remember_runtime_metadata(runtime)
        self._runtime_dirty = False
        self._clear_unsaved_prediction_records()
        update_checkpoint_load(progress, "Loaded RWKV checkpoint")
        return runtime

    def _reload_runtime_from_durable_checkpoint(
        self,
        progress: ProgressReporter,
    ):
        checkpoint_path = self.store.active_checkpoint_path()
        self._require_checkpoint_selection_matches()
        if checkpoint_path is None:
            return self._runtime
        checkpoint_kwargs = self._checkpoint_load_kwargs(checkpoint_path)
        update_checkpoint_consistency(progress, "Reloading durable RWKV checkpoint")
        runtime = self._open_checkpoint(checkpoint_kwargs, self._loaded_scope_cards)
        self._release_loaded_runtime()
        self._runtime = runtime
        self._loaded_path = str(checkpoint_path)
        # The reloaded state has the durable catalog again, whatever an earlier
        # catalog sync applied to the runtime it replaces.
        self._v2o_applied_catalog = self._v2o_durable_catalog()
        self._remember_runtime_metadata(runtime)
        self._runtime_dirty = False
        self._clear_unsaved_prediction_records()
        self._latest_curves_by_card = None
        self._latest_curves_complete = False
        self._invalidate_history_verification()
        update_checkpoint_consistency(progress, "Reloaded durable RWKV checkpoint")
        return runtime

    def _open_checkpoint(self, checkpoint_kwargs: dict[str, Any], cards):
        """A runtime with the saved state of ``cards``, or with all of it for None."""

        RWKV_SRS = require_rwkv_srs()
        if cards is not None:
            checkpoint_kwargs["cards"] = list(cards)
        try:
            return RWKV_SRS(
                **checkpoint_kwargs,
                **_runtime_constructor_kwargs(
                    configured_rwkv_backend(),
                    process_many_mode=self.process_many_mode,
                    state_precision=self.state_precision,
                    gpu_prediction_math=(
                        self._scope_gpu_prediction_math or self.gpu_prediction_math
                    ),
                ),
            )
        except ValueError as exc:
            if _NATIVE_DAMAGED_FILE not in str(exc):
                raise
            raise UnusableCheckpointError(DAMAGED_CHECKPOINT_MESSAGE) from exc

    def _legacy_rust_checkpoint_requires_rebuild(self) -> bool:
        if configured_rwkv_backend() != "rust":
            return False
        checkpoint_path = self.store.active_checkpoint_path()
        if checkpoint_path is None:
            return False
        try:
            metadata = read_rust_checkpoint_metadata(checkpoint_path)
        except CheckpointMetadataError:
            return False
        return self._rust_checkpoint_rebuild_reason(metadata) is not None

    def _require_checkpoint_selection_matches(self) -> None:
        # Never silently quantize a pre-existing FP32 trajectory, even though
        # native loading supports that conversion. Both toggle directions must
        # replay the complete history using the selected recurrent precision.
        if (
            self.store.active_checkpoint_path() is not None
            and self.store.manifest().get("state_precision", "fp32") != self.state_precision
        ):
            raise LegacyCheckpointError(
                "Card/note state precision changed. Rebuild the checkpoint from Anki's "
                "review history before using RWKV."
            )
        if (
            self.store.active_checkpoint_path() is not None
            and not self._checkpoint_model_matches_config()
        ):
            raise LegacyCheckpointError(_MODEL_OR_GENERATION_CHANGED)

    def _checkpoint_load_kwargs(self, checkpoint_path: Path) -> dict[str, Any]:
        """What to open a saved checkpoint with; refuse one that needs a rebuild."""

        kwargs: dict[str, Any] = {"checkpoint": checkpoint_path}
        if configured_rwkv_backend() != "rust":
            return kwargs
        try:
            metadata = read_rust_checkpoint_metadata(checkpoint_path)
        except CheckpointMetadataError:
            return kwargs
        self._raise_if_legacy_rust_checkpoint(metadata)
        model = self._moved_checkpoint_model(metadata)
        if model is not None:
            kwargs["checkpoint_model"] = model
        return kwargs

    def _moved_checkpoint_model(self, metadata: RustCheckpointMetadata) -> Path | None:
        """The bundled model's present path, when the checkpoint names another.

        A checkpoint stores its model's absolute path, so it names the old place
        after Anki's data folder moved. Only the very weights it was built with,
        by their recorded SHA-256, may take its place; RWKV-SRS checks that too.
        Checkpoints written before RWKV4Anki 0.1.3 may not record it.
        """

        stored = metadata.values.get("model_path")
        if metadata.values.get("model_id") is not None or not isinstance(stored, str):
            return None
        bundled = bundled_model_path(self.model_id, model_generation=self.model_generation)
        if bundled is None or stored in (str(bundled), str(bundled.resolve())):
            return None
        recorded = metadata.model_identity.get("artifact_sha256")
        if recorded is None or recorded != hashlib.sha256(bundled.read_bytes()).hexdigest():
            return None
        return bundled

    def _raise_if_legacy_rust_checkpoint(
        self,
        metadata: RustCheckpointMetadata,
    ) -> None:
        reason = self._rust_checkpoint_rebuild_reason(metadata)
        if reason is not None:
            raise LegacyCheckpointError(reason)

    def _rust_checkpoint_rebuild_reason(
        self,
        metadata: RustCheckpointMetadata,
    ) -> str | None:
        if metadata.state_precision != self.state_precision:
            return (
                "This RWKV checkpoint uses a different card/note state precision. "
                "Rebuild it from Anki's review history after changing FP16/FP32."
            )
        if metadata.storage_version < CURRENT_RUST_CHECKPOINT_STORAGE_VERSION:
            return (
                "This RWKV checkpoint uses the obsolete Rust binary-v1 storage "
                "format. Rebuild it from Anki's review history before using RWKV."
            )
        if self._checkpoint_file_is_another_generations(metadata):
            return _MODEL_OR_GENERATION_CHANGED
        if v2o_checkpoint_predates_catalog_fingerprint(metadata):
            # RWKV-SRS 0.1.2 refuses to check or load it (its D39 and D42).
            return (
                "This RWKV v2o checkpoint was written by an earlier development build and "
                "does not record the decks and presets its reviews were processed under. "
                "Rebuild it from Anki's review history before using RWKV."
            )
        if (
            model_generation_uses_exact_timestamps(metadata.model_version)
            and _rollover_phase_from_manifest(self.store.manifest()) is None
        ):
            return (
                "This checkpoint predates its generation's canonical rollover-phase contract. "
                "Rebuild it from Anki's review history before using RWKV."
            )
        if self._checkpoint_model_reference_requires_rebuild(metadata):
            return (
                "This RWKV checkpoint's saved model reference is unavailable to "
                "the bundled Rust runtime. This can happen after the add-on's "
                "model layout changed. Rebuild it from Anki's review history before "
                "using RWKV."
            )
        return None

    def _checkpoint_file_is_another_generations(self, metadata: RustCheckpointMetadata) -> bool:
        """Whether the checkpoint file itself names another raw-collection model.

        v2o and v3o read identical inputs, so only the file's own model version
        tells their states apart before RWKV-SRS is asked to load one; a file of
        the other generation is never loaded, whatever its manifest says (v3o
        goal D8, §7.2). Files of v1 are left to their existing checks.
        """

        if model_generation_uses_raw_collection(self.model_generation):
            expected = raw_collection_model(self.model_generation).model_version
            return metadata.model_version != expected
        return is_raw_collection_model_version(metadata.model_version)

    def _checkpoint_model_reference_requires_rebuild(
        self,
        metadata: RustCheckpointMetadata,
    ) -> bool:
        """Detect model references that cannot be resolved here.

        The runtime resolves a checkpoint ``model_id`` only in the old
        flat ``pretrained/`` directory. New runtimes are constructed with an
        explicit generation-scoped path, so only checkpoints created before
        that switch retain a name-only reference. Rebuilding from authoritative
        review history is safer than rewriting the native checkpoint format.
        """

        configured_model_path = bundled_model_path(
            self.model_id,
            model_generation=self.model_generation,
        )
        if configured_model_path is None:
            return False

        model_id = metadata.values.get("model_id")
        if model_id is not None:
            if not isinstance(model_id, str) or model_id != self.model_id:
                return False
            generation_directory = model_storage_subdirectory(self.model_generation)
            if configured_model_path.parent.name != generation_directory:
                # A legacy flat bundle remains resolvable by the frozen runtime.
                return False
            legacy_flat_path = configured_model_path.parent.parent / f"{model_id}.safetensors"
            return not legacy_flat_path.is_file()

        model_path = metadata.values.get("model_path")
        if model_path is None or self._moved_checkpoint_model(metadata) is not None:
            return False
        try:
            return not Path(model_path).is_file()
        except (OSError, TypeError, ValueError):
            return True

    def _process_pending(
        self,
        runtime,
        pending: list[dict[str, Any]],
        progress: ProgressReporter,
    ) -> PredictionRecordSet:
        prediction_records = PredictionRecordSet.empty()
        try:
            return process_review_rows_with_predictions(
                runtime,
                pending,
                progress,
                label="Updating checkpoint with new reviews",
                record_set=prediction_records,
                latest_curves_by_card=self._latest_curves_by_card,
                process_many_mode=self.process_many_mode,
                calculate_curves=self.calculate_curves,
                input_context=self._input_context,
            )
        except CancelledError:
            if prediction_records.immediate_predictions:
                # Cancellation is observed only at an outer chunk boundary,
                # after the corresponding predictions and curves are aligned.
                # Keep that reconstructible progress in memory for the next
                # checkpoint update instead of replaying it immediately.
                self._remember_runtime_metadata(runtime)
                self._runtime_dirty = True
                self._unsaved_prediction_records.extend(prediction_records)
            raise
        except BaseException:
            # A mutating GPU dispatch can commit an internal prefix without
            # returning the prediction/curve outputs needed by our evaluation
            # cache. Discard the in-memory runtime and reconstruct it from the
            # durable checkpoint on the next attempt instead of replaying rows
            # and risking a double mutation.
            self._release_loaded_runtime()
            self._clear_runtime_state(preserve_review_data=True)
            raise
        finally:
            if process_many_uses_gpu(self.process_many_mode):
                # GPU processing owns a different cache from GPU prediction.
                # The bulk helper releases it after materializing CPU state, so
                # any previous prediction readiness result is now stale.
                self._runtime_gpu_ready = None

    def _prediction_record_prefixes_for_durable_update(
        self,
        rows: list[dict[str, Any]],
        start_count: int,
    ) -> PredictionRecordSet:
        records = self._durable_prediction_record_prefix(rows, start_count)
        if records is None:
            raise PredictionCacheError(_STALE_PREDICTION_CACHE_MESSAGE)
        return records

    def _durable_prediction_record_prefix(
        self,
        rows: list[dict[str, Any]],
        start_count: int,
    ) -> PredictionRecordSet | None:
        """The durable cache's first ``start_count`` records, or None if it lacks them."""
        if not start_count:
            return PredictionRecordSet.empty()

        records = self._load_available_prediction_records(rows)
        if records is None or not _record_set_covers(
            records,
            self._prediction_cache_specs,
            start_count,
        ):
            return None
        return records.slice(start_count)

    def _load_available_prediction_records(
        self,
        rows: list[dict[str, Any]],
    ) -> PredictionRecordSet | None:
        for candidate in _evaluation_cache_candidates(self.store):
            try:
                return load_prediction_record_set(
                    candidate,
                    rows,
                    self._prediction_cache_specs,
                    model_id=self.model_id,
                    validation=self.evaluation_cache_validation(),
                )
            except PredictionCacheError:
                continue
        return None

    def _ensure_latest_curves_loaded(
        self,
        rows: list[dict[str, Any]],
        *,
        card_ids: Iterable[int] | None = None,
    ) -> None:
        if not self.calculate_curves:
            return
        self._discard_stale_selected_curves()
        requested_ids = None if card_ids is None else {int(card_id) for card_id in card_ids}
        if requested_ids is not None and not requested_ids:
            return
        if self._evaluation_cache_validation is None:
            self._restore_evaluation_cache_validation_from_binding()
        if self._latest_curves_complete:
            return
        if (
            requested_ids is not None
            and self._latest_curves_by_card is not None
            and requested_ids <= set(self._latest_curves_by_card)
        ):
            return
        # Evaluation caches describe the durable checkpoint. A scoped runtime
        # may already have replayed a newer, deliberately unsaved review tail,
        # whose updated curves are overlaid below. Comparing the cache with the
        # transient runtime count would incorrectly mark valid durable curve
        # data stale when another card is requested during that lease.
        processed_count = self._manifest_processed_review_count()
        if processed_count == 0:
            if self._latest_curves_by_card is None:
                self._latest_curves_by_card = {}
            if requested_ids is None:
                self._latest_curves_complete = True
            return

        cache = self._load_available_latest_curves(rows, card_ids=requested_ids)
        if cache is None or int(cache.metadata["processed_review_count"]) != processed_count:
            if self._invalid_checkpoint_acknowledged():
                self._latest_curves_by_card = {}
                return
            self._mark_loaded_checkpoint_invalid()
            raise StaleCheckpointDataError(
                "RWKV predict-ahead curve cache is missing or stale. Rebuild the "
                "checkpoint to recreate curve state aligned with the durable checkpoint."
            )
        overlay = dict(cache.latest_curves_by_card)
        overlay.update(self._latest_curves_by_card or {})
        self._latest_curves_by_card = overlay
        self._evaluation_cache_validation = cache.validation
        if requested_ids is None:
            self._latest_curves_complete = True

    def _restore_evaluation_cache_validation_from_binding(self) -> bool:
        if evaluation_cache_validation_is_current(self._evaluation_cache_validation):
            return True
        if not self._checkpoint_lineage_is_current():
            return False

        manifest = self.store.manifest()
        binding = manifest.get(EVALUATION_CACHE_BINDING_MANIFEST_KEY)
        if binding is None:
            return False
        if not isinstance(binding, Mapping):
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache checkpoint binding is malformed. Rebuild "
                "the checkpoint to recreate it."
            )

        try:
            version = int(binding.get("version", -1))
        except (TypeError, ValueError) as exc:
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache checkpoint binding is malformed. Rebuild "
                "the checkpoint to recreate it."
            ) from exc
        if version != EVALUATION_CACHE_BINDING_VERSION or binding.get("algorithm") != "sha256":
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache checkpoint binding is unsupported. Rebuild "
                "the checkpoint to recreate it."
            )

        if binding.get("state_precision", "fp32") != self.state_precision:
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache belongs to a different state precision. "
                "Rebuild the checkpoint to recreate aligned predictions."
            )

        checkpoint_path = self.store.active_checkpoint_path()
        checkpoint_fingerprint = _checkpoint_history_fingerprint(checkpoint_path)
        bound_fingerprint = _normalized_history_fingerprint(
            binding.get("checkpoint_history_fingerprint")
        )
        if checkpoint_fingerprint is None or bound_fingerprint != checkpoint_fingerprint:
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache belongs to a different checkpoint history. "
                "Rebuild the checkpoint to recreate aligned curve data."
            )

        cache_path_value = manifest.get(EVALUATION_CACHE_MANIFEST_KEY)
        if not cache_path_value:
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache checkpoint binding has no cache file. Rebuild "
                "the checkpoint to recreate it."
            )
        processed_count = int(checkpoint_fingerprint["processed_review_count"])
        if processed_count != self._manifest_processed_review_count():
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache checkpoint binding has inconsistent history "
                "metadata. Rebuild the checkpoint to recreate it."
            )
        try:
            validation = validate_evaluation_cache_file_binding(
                Path(cache_path_value),
                model_id=self.model_id,
                expected_sha256=str(binding.get("cache_sha256") or ""),
                expected_size=int(binding.get("cache_size", -1)),
                expected_processed_review_count=processed_count,
            )
        except (PredictionCacheError, TypeError, ValueError) as exc:
            raise CheckpointCacheBindingError(
                "RWKV evaluation cache no longer matches its checkpoint binding. "
                "Rebuild the checkpoint to recreate aligned curve data."
            ) from exc
        self._evaluation_cache_validation = validation
        return True

    def _validate_unbound_evaluation_cache(
        self,
        rows: list[dict[str, Any]],
    ) -> None:
        """Validate and bind a legacy cache, or leave an acknowledged one unbound."""

        manifest = self.store.manifest()
        if manifest.get(EVALUATION_CACHE_BINDING_MANIFEST_KEY) is not None:
            return
        partial = self.store.checkpoint_status() == "partial"
        cache_path = _evaluation_cache_path_from_manifest_or_store(
            manifest,
            self.store,
            partial=partial,
        )
        try:
            validation = validate_evaluation_cache_against_history(
                cache_path,
                rows,
                self._prediction_cache_specs,
                model_id=self.model_id,
            )
        except PredictionCacheError as exc:
            if self._invalid_checkpoint_acknowledged():
                self._latest_curves_by_card = {}
                return
            self._mark_loaded_checkpoint_invalid()
            raise StaleCheckpointDataError(
                "RWKV evaluation cache is not aligned with the durable checkpoint. "
                "Rebuild the checkpoint to recreate its prediction and curve data."
            ) from exc
        self._evaluation_cache_validation = validation
        self._persist_legacy_evaluation_cache_binding()

    def _persist_legacy_evaluation_cache_binding(self) -> None:
        """Upgrade a fully history-validated legacy cache for future starts."""

        validation = self._evaluation_cache_validation
        if (
            validation is None
            or not evaluation_cache_validation_is_current(validation)
            or not self._checkpoint_lineage_is_current()
        ):
            return
        manifest = self.store.manifest()
        if manifest.get(EVALUATION_CACHE_BINDING_MANIFEST_KEY) is not None:
            return
        cache_path_value = manifest.get(EVALUATION_CACHE_MANIFEST_KEY)
        if not cache_path_value:
            return
        cache_path = Path(cache_path_value)
        try:
            if cache_path.resolve() != Path(validation.path):
                return
        except OSError:
            return
        binding = _evaluation_cache_binding(
            checkpoint_path=self.store.active_checkpoint_path(),
            cache_path=cache_path,
        )
        if binding is None or not evaluation_cache_validation_is_current(validation):
            return
        manifest[EVALUATION_CACHE_BINDING_MANIFEST_KEY] = binding
        self.store.write_manifest(manifest)

    def _load_available_latest_curves(
        self,
        rows: list[dict[str, Any]],
        *,
        card_ids: set[int] | None = None,
    ):
        for candidate in _evaluation_cache_candidates(self.store):
            try:
                if card_ids is None:
                    return load_latest_curves_from_evaluation_cache(
                        candidate,
                        rows,
                        model_id=self.model_id,
                        validation=self._evaluation_cache_validation,
                    )
                return load_latest_curves_for_cards_from_evaluation_cache(
                    candidate,
                    rows,
                    model_id=self.model_id,
                    card_ids=card_ids,
                    validation=self._evaluation_cache_validation,
                )
            except PredictionCacheError:
                continue
        return None

    def _require_disk_space(
        self,
        runtime,
        checkpoint_path: Path,
        rows: list[dict[str, Any]],
        *,
        before_build: bool = False,
    ) -> RustCheckpointStorageEstimate | None:
        """Reclaim abandoned writes, then refuse when the checkpoint would not fit.

        Before a build, so that a refusal does not cost its work (v3o goal D33), and
        again when saving: the finished state's size is known, and the disk may have
        filled up since.
        """

        estimate = _rust_checkpoint_storage_estimate(runtime, rows, before_build=before_build)
        self._durable_writer.cleanup_snapshots(runtime)
        _remove_stale_checkpoint_tmp(checkpoint_path)
        _ensure_checkpoint_write_has_disk_space(
            runtime,
            checkpoint_path,
            rows,
            storage_estimate=estimate,
            before_build=before_build,
        )
        return estimate

    def _save_checkpoint_and_cache(
        self,
        runtime,
        rows: list[dict[str, Any]],
        prediction_records: PredictionRecordSet,
        *,
        status: str,
        checkpoint_path: Path,
        progress: ProgressReporter,
        durable_prefix_count: int = 0,
    ) -> CheckpointResult:
        if self.calculate_curves and not self._latest_curves_complete:
            update_checkpoint_curve_data(progress, "Loading complete RWKV curve data")
            self._ensure_latest_curves_loaded(rows)
        storage_estimate = self._require_disk_space(runtime, checkpoint_path, rows)
        staged = self.store.create_checkpoint_snapshot()
        checkpoint_path = (
            staged.partial_checkpoint_path if status == "partial" else staged.latest_checkpoint_path
        )
        write = _DurableCheckpointWrite(
            runtime=runtime,
            rows=rows,
            prediction_records=prediction_records,
            prediction_cache_specs=self._prediction_cache_specs,
            latest_curves_by_card=_copy_curve_map(self._latest_curves_by_card),
            status=status,
            checkpoint_path=checkpoint_path,
            storage_estimate=storage_estimate,
            rollover_phase_ms=(
                self._require_input_context().rollover_phase_ms
                if model_generation_uses_exact_timestamps(self.model_generation)
                else None
            ),
            snapshot_store=staged,
            v2o_catalog=self._v2o_catalog_bytes_for_save(),
            v2o_model_identity=self._v2o_model_identity(),
        )
        result = self._durable_writer.result_for(runtime, status, checkpoint_path)
        self._runtime = runtime
        # Until publication this runtime still represents an unsaved tail on
        # the old durable lineage, even if native save advances its backing path.
        self._loaded_path = str(self.store.active_checkpoint_path() or checkpoint_path)
        self._remember_runtime_metadata(runtime)
        self._runtime_dirty = True
        self._unsaved_prediction_records = prediction_records.slice_from(durable_prefix_count)
        progress.update(0, 1, "Writing RWKV checkpoint and evaluation cache")
        if self.async_saves and _runtime_supports_background_checkpoint_save(runtime):
            self._start_background_save(write)
            progress.update(1, 1, "RWKV checkpoint write is running in the background")
            return result

        result = self._durable_writer.write(write)
        self._loaded_path = result.checkpoint_path
        self._runtime_dirty = False
        self._clear_unsaved_prediction_records()
        self._remember_runtime_metadata(runtime)
        self._evaluation_cache_validation = None
        self._mark_history_verified(rows)
        progress.update(1, 1, "Wrote RWKV checkpoint and evaluation cache")
        return result

    def _start_background_save(
        self,
        write: _DurableCheckpointWrite,
    ) -> None:
        self.wait_for_pending_save()
        token = object()

        def save() -> None:
            error: BaseException | None = None
            pending_review_tail_context: tuple[ReviewData, CollectionRevision] | None = None
            try:
                result = self._durable_writer.write(write)
            except BaseException as exc:
                error = detach_exception_from_thread(exc)
            with self._save_lock:
                if self._save_token is token:
                    self._save_thread = None
                    self._save_token = None
                    self._save_status = None
                    self._save_error = error
                    if error is None:
                        self._runtime_dirty = False
                        self._clear_unsaved_prediction_records()
                        self._loaded_path = result.checkpoint_path
                        self._evaluation_cache_validation = None
                        self._mark_history_verified(write.rows)
                        pending_review_tail_context = self._pending_review_tail_context
                    self._pending_review_tail_context = None
            if pending_review_tail_context is not None:
                self.persist_review_tail_context(*pending_review_tail_context)

        thread = threading.Thread(target=save, name="RWKV checkpoint save", daemon=True)
        with self._save_lock:
            self._save_thread = thread
            self._save_token = token
            self._save_status = write.status
            self._save_error = None
        thread.start()

    def _current_durable_status(self) -> str:
        return "invalid" if self.store.manifest().get("status") == "invalid" else "valid"

    def _should_use_runtime_worker(self) -> bool:
        return configured_rwkv_backend() == "rust" and not self._on_runtime_worker()

    def _run_on_runtime_worker(self, op):
        with self._runtime_worker_condition:
            worker = self._runtime_worker
            if self._runtime_worker_unloading and (
                worker is None or not worker.is_worker_thread()
            ):
                raise CheckpointError("The RWKV runtime worker is shutting down.")
            if worker is None:
                worker = _RuntimeWorker()
                self._runtime_worker = worker
        return worker.call(op)

    def _on_runtime_worker(self) -> bool:
        worker = self._runtime_worker
        return worker is not None and worker.is_worker_thread()

    def _remember_runtime_metadata(self, runtime) -> None:
        self._runtime_processed_review_count = int(getattr(runtime, "processed_review_count", 0))
        self._runtime_last_review_id = _optional_int(getattr(runtime, "last_review_id", None))

    def _runtime_processed_count(self) -> int:
        if self._on_runtime_worker():
            self._remember_runtime_metadata(self._runtime)
        return int(self._runtime_processed_review_count or 0)

    def _runtime_last_review_id_value(self) -> int | None:
        if self._on_runtime_worker():
            self._remember_runtime_metadata(self._runtime)
        return self._runtime_last_review_id

    def _raise_background_save_error(self) -> None:
        with self._save_lock:
            error = self._save_error
            self._save_error = None
        if error is not None:
            if isinstance(error, (CheckpointError, InsufficientCheckpointDiskSpaceError)):
                raise error
            raise CheckpointError(f"RWKV checkpoint save failed: {error}") from error

    def _release_loaded_runtime(self) -> None:
        runtime = self._runtime
        if runtime is None:
            return
        self._runtime = None
        _release_runtime_resources(runtime)

    def _clear_unsaved_prediction_records(self) -> None:
        self._unsaved_prediction_records = PredictionRecordSet.empty()

    def _durable_cache_files_available(
        self,
        status: str,
        manifest: dict[str, Any] | None = None,
    ) -> bool:
        manifest = self.store.manifest() if manifest is None else manifest
        partial = status == "partial"
        path = _evaluation_cache_path_from_manifest_or_store(
            manifest,
            self.store,
            partial=partial,
        )
        processed_review_count = _optional_int(manifest.get("processed_review_count"))
        if not evaluation_cache_has_specs(
            path,
            self._prediction_cache_specs,
            processed_review_count=processed_review_count,
        ):
            return False
        return not self.calculate_curves or evaluation_cache_has_latest_curves(
            path,
            processed_review_count=processed_review_count,
        )

    def _checkpoint_model_matches_config(
        self,
        manifest: dict[str, Any] | None = None,
    ) -> bool:
        manifest = self.store.manifest() if manifest is None else manifest
        manifest_model = manifest.get("model_id")
        manifest_generation = manifest.get("model_generation")
        generation_matches = (
            self.model_generation == DEFAULT_MODEL_GENERATION
            if manifest_generation is None
            else manifest_generation == self.model_generation
        )
        if model_generation_uses_raw_collection(self.model_generation) and generation_matches:
            # D5: a v2o slot is trusted only with every current binding; the
            # retired earlier v2o's manifests never carry them. A v3o slot
            # likewise, and its identity names v3o: a v2o manifest is never a
            # v3o checkpoint, nor the reverse (v3o goal D8).
            if manifest.get(V2O_MODEL_IDENTITY_MANIFEST_KEY) != self._v2o_model_identity():
                return False
            if not _v2o_catalog_binding_is_well_formed(manifest.get(V2O_CATALOG_MANIFEST_KEY)):
                return False
        return (
            manifest.get("state_precision", "fp32") == self.state_precision
            and generation_matches
            and (manifest_model is None or str(manifest_model) == self.model_id)
        )

    def _checkpoint_policy_matches_config(
        self,
        manifest: Mapping[str, Any] | None = None,
    ) -> bool:
        manifest = self.store.manifest() if manifest is None else manifest
        deleted_policy = manifest.get("exclude_deleted_card_revlogs")
        if deleted_policy is not None and deleted_policy != self.exclude_deleted_card_revlogs:
            return False
        if not model_generation_supports_filtered_review_normalization(self.model_generation):
            # The profile's filtered-review interpretation is not an input of
            # this generation, so changing it never invalidates its checkpoint.
            return True
        return checkpoint_policy_matches(
            manifest,
            self.filtered_review_normalization_policy,
        )

    def _invalid_checkpoint_acknowledged(self) -> bool:
        manifest = self.store.manifest()
        return manifest.get("status") == "invalid" and bool(
            manifest.get("inconsistent_acknowledged")
        )

    def _mark_loaded_checkpoint_invalid(self) -> None:
        runtime = self._runtime
        if runtime is not None:
            self._durable_writer.write_manifest(
                runtime,
                "invalid",
                self.store.active_checkpoint_path(),
            )
            return

        manifest = self.store.manifest()
        manifest["status"] = "invalid"
        self.store.write_manifest(manifest)

    def _runtime_history_mismatch(self, runtime, rows: list[dict[str, Any]]) -> str | None:
        """What differs between the state's history and ``rows``; None if nothing.

        The raw-collection generations ask RWKV-SRS, which says what differs
        (v3o goal D4). v1 keeps its check as it was (v3o goal D7):
        any difference, or any error, is ``_HISTORY_DIFFERS``.
        """
        if model_generation_uses_raw_collection(
            getattr(runtime, "model_version", None) or self.model_generation
        ):
            return self._raw_collection_history_mismatch(
                runtime,
                rows,
                input_context=self._input_context,
                model_generation=self.model_generation,
            )
        consistent = self._is_consistent(
            runtime,
            rows,
            input_context=self._input_context,
            model_generation=self.model_generation,
        )
        return None if consistent else _HISTORY_DIFFERS

    @staticmethod
    def _raw_collection_history_mismatch(
        runtime,
        rows: list[dict[str, Any]],
        *,
        input_context: RuntimeInputContext | None,
        model_generation: str,
    ) -> str | None:
        """RWKV-SRS's answer for v2o or v3o: "rows", "catalog" or None.

        An error during the check is raised as an error, not reported as a
        difference (v3o goal D4).
        """
        try:
            answer = runtime.history_mismatch(
                runtime_process_many_input(
                    runtime,
                    rows,
                    input_context=input_context,
                    model_generation=model_generation,
                ),
                **_v2o_history_check_tables(input_context),
            )
        except Exception as exc:
            raise HistoryCheckError(
                f"RWKV could not check the checkpoint against Anki's review history: {exc}"
            ) from exc
        return _rwkv_srs_history_answer(answer)

    @staticmethod
    def _is_consistent(
        runtime,
        rows: list[dict[str, Any]],
        *,
        input_context: RuntimeInputContext | None = None,
        model_generation: str = DEFAULT_MODEL_GENERATION,
    ) -> bool:
        try:
            if not runtime_uses_exact_timestamps(
                runtime,
                model_generation=model_generation,
            ) and bool(getattr(runtime, "supports_native_review_batch_consistency", False)):
                ReviewBatch = require_rwkv_review_batch(backend="rust")
                consistency_input = native_review_batch_for_rows(ReviewBatch, rows)
            else:
                consistency_input = runtime_process_many_input(
                    runtime,
                    rows,
                    input_context=input_context,
                    model_generation=model_generation,
                )
            catalog_tables = (
                _v2o_history_check_tables(input_context)
                if model_generation_uses_raw_collection(
                    getattr(runtime, "model_version", None) or model_generation
                )
                else {}
            )
            return bool(
                runtime.check_history_consistency(consistency_input, **catalog_tables)
            )
        except Exception:
            return False

    def _require_input_context(self) -> RuntimeInputContext:
        if self._input_context is None:
            raise CheckpointError(
                "This generation requires review timestamp context. Reload review data before "
                "using this checkpoint."
            )
        return self._input_context


def write_comparison_checkpoint(
    store: ProfileStore,
    runtime: Any,
    rows,
    records: PredictionRecordSet,
    *,
    model_id: str,
    model_generation: str,
    context: RuntimeInputContext | None,
    normalization_policy: FilteredReviewNormalizationPolicy,
    exclude_deleted_card_revlogs: bool = True,
) -> None:
    """Save an already-built complete comparison state in an unpublished slot.

    Use the normal durable writer so cache digests, native history, catalog and
    rollover contracts remain identical to a normal checkpoint build.
    """
    if store.checkpoint_directory is None:
        raise ValueError("Comparison checkpoints must be staged before publication")
    store.ensure()
    specs = (PER_REVIEW_CACHE_SPEC,)
    writer = _DurableCheckpointWriter(
        store, model_id, model_generation, specs, normalization_policy,
        exclude_deleted_card_revlogs,
        state_precision=getattr(runtime, "state_precision", "fp32"),
    )
    estimate = _rust_checkpoint_storage_estimate(runtime, rows)
    writer.cleanup_snapshots(runtime)
    _ensure_checkpoint_write_has_disk_space(
        runtime, store.latest_checkpoint_path, rows, storage_estimate=estimate
    )
    writer.write(_DurableCheckpointWrite(
        runtime=runtime,
        rows=rows,
        prediction_records=records,
        prediction_cache_specs=specs,
        latest_curves_by_card=None,
        status="valid",
        checkpoint_path=store.latest_checkpoint_path,
        storage_estimate=estimate,
        rollover_phase_ms=(
            context.rollover_phase_ms
            if model_generation_uses_exact_timestamps(model_generation) and context is not None
            else None
        ),
        v2o_catalog=(
            context.catalog.to_bytes() if isinstance(context, V2oInputContext) else None
        ),
        v2o_model_identity=(
            raw_collection_model(model_generation).model_identity(model_id)
            if isinstance(context, V2oInputContext)
            else None
        ),
    ))


class _DurableCheckpointWriter:
    def __init__(
        self,
        store: ProfileStore,
        model_id: str,
        model_generation: str,
        prediction_cache_specs: tuple[PredictionCacheSpec, ...],
        filtered_review_normalization_policy: FilteredReviewNormalizationPolicy,
        exclude_deleted_card_revlogs: bool | None = None,
        *,
        state_precision: str = "fp32",
    ) -> None:
        self.store = store
        self.model_id = model_id
        self.model_generation = normalize_model_generation(model_generation)
        self.prediction_cache_specs = prediction_cache_specs
        self.filtered_review_normalization_policy = filtered_review_normalization_policy
        self.exclude_deleted_card_revlogs = exclude_deleted_card_revlogs
        self.state_precision = state_precision

    def result_for(self, runtime, status: str, checkpoint_path) -> CheckpointResult:
        return CheckpointResult(
            status=status,
            processed_review_count=int(getattr(runtime, "processed_review_count", 0)),
            last_review_id=getattr(runtime, "last_review_id", None),
            checkpoint_path=str(checkpoint_path or self.store.active_checkpoint_path() or ""),
        )

    def cleanup_snapshots(self, runtime, *, keep_paths: Iterable[Path] = ()) -> None:
        """Reclaim abandoned writes only while preserving live native backing."""
        protected = list(keep_paths)
        if getattr(runtime, "_state_scope", None) is not None:
            # The complete file that a partly loaded state saves over. RWKV-SRS has no
            # public name for it: ask without a default, so that a renamed attribute
            # fails here instead of leaving the file to the cleanup.
            backing = runtime._backing_checkpoint
            if backing is not None:
                protected.append(Path(backing.path))
        with suppress(OSError):
            self.store.cleanup_checkpoint_snapshots(keep_paths=protected)

    def write(self, write: _DurableCheckpointWrite) -> CheckpointResult:
        if int(getattr(write.runtime, "processed_review_count", 0)) != len(write.rows):
            raise CheckpointError("Checkpoint state and evaluation rows have different lengths.")
        # The manifest is the commit point for the complete checkpoint/cache
        # pair. Native scoped saves remember their destination as a backing
        # path: allocate its final name now and never rename it after saving.
        # A failed publication may still back a live runtime, so leave that
        # unpublished snapshot until the next safe write/cleanup boundary.
        self.cleanup_snapshots(write.runtime, keep_paths=(write.checkpoint_path,))
        staged = write.snapshot_store or self.store.create_checkpoint_snapshot()
        writer = _DurableCheckpointWriter(
            staged, self.model_id, self.model_generation, self.prediction_cache_specs,
            self.filtered_review_normalization_policy, self.exclude_deleted_card_revlogs,
            state_precision=self.state_precision,
        )
        partial = write.status == "partial"
        checkpoint_path = (
            staged.partial_checkpoint_path if partial else staged.latest_checkpoint_path
        )
        # Materialize the cache before the native disk-space check. The guard
        # then measures actual remaining free space while both the old snapshot
        # and new cache exist, rather than guessing at SQLite/curve sizes.
        write_evaluation_cache(
            _evaluation_cache_path(staged, partial=partial),
            write.rows,
            write.prediction_records,
            write.prediction_cache_specs,
            model_id=self.model_id,
            latest_curves_by_card=write.latest_curves_by_card,
        )
        _write_checkpoint_atomic(
            write.runtime,
            checkpoint_path,
            write.rows,
            storage_estimate=write.storage_estimate,
        )
        fingerprint = _checkpoint_history_fingerprint(checkpoint_path)
        if fingerprint is not None and (
            fingerprint["processed_review_count"] != len(write.rows)
            or fingerprint["last_review_id"] != getattr(write.runtime, "last_review_id", None)
        ):
            raise CheckpointError("Saved checkpoint history does not match its evaluation rows.")
        v2o_catalog_binding = None
        if model_generation_uses_raw_collection(self.model_generation):
            if write.v2o_catalog is None or write.v2o_model_identity is None:
                raise CheckpointError(
                    f"A {model_generation_label(self.model_generation)} checkpoint requires "
                    "its catalog and model identity."
                )
            v2o_catalog_binding = _write_v2o_catalog_sidecar(
                checkpoint_path.parent / V2O_CATALOG_FILE_NAME, write.v2o_catalog,
            )
        result = writer.write_manifest(
            write.runtime,
            write.status,
            checkpoint_path,
            day_offset_origin=_day_offset_origin_from_rows(write.rows),
            evaluation_cache_written=True,
            rollover_phase_ms=write.rollover_phase_ms,
            v2o_catalog_binding=v2o_catalog_binding,
            v2o_model_identity=write.v2o_model_identity,
            previous_manifest=self.store.manifest(),
        )
        if self.store.publish_checkpoint_snapshot(staged):
            # Publication succeeded. Cleanup is only garbage collection: failure
            # must not turn a committed save into a reported save failure.
            with suppress(OSError):
                self.store.cleanup_checkpoint_snapshots()
            self._remove_legacy_durable_files()
        return result

    def write_manifest(
        self,
        runtime,
        status: str,
        checkpoint_path,
        *,
        day_offset_origin: int | None = None,
        evaluation_cache_written: bool = False,
        rollover_phase_ms: int | None = None,
        v2o_catalog_binding: Mapping[str, Any] | None = None,
        v2o_model_identity: Mapping[str, Any] | None = None,
        previous_manifest: dict[str, Any] | None = None,
    ) -> CheckpointResult:
        result = self.result_for(runtime, status, checkpoint_path)
        old_manifest = self.store.manifest() if previous_manifest is None else previous_manifest
        partial = status == "partial"
        evaluation_cache_path = _existing_evaluation_cache_path_for_manifest(
            self.store,
            partial=partial,
        )
        if not evaluation_cache_written and old_manifest.get(EVALUATION_CACHE_MANIFEST_KEY):
            # A status-only invalidation may describe a partial snapshot. Its
            # files do not change names when status changes to "invalid".
            evaluation_cache_path = old_manifest[EVALUATION_CACHE_MANIFEST_KEY]
        evaluation_cache_binding = old_manifest.get(EVALUATION_CACHE_BINDING_MANIFEST_KEY)
        if evaluation_cache_written:
            evaluation_cache_binding = _evaluation_cache_binding(
                checkpoint_path=(Path(result.checkpoint_path) if result.checkpoint_path else None),
                cache_path=Path(evaluation_cache_path) if evaluation_cache_path else None,
            )
        manifest = {
            "status": status,
            "model_id": self.model_id,
            "model_generation": self.model_generation,
            "state_precision": self.state_precision,
            "exclude_deleted_card_revlogs": self.exclude_deleted_card_revlogs,
            FILTERED_REVIEW_NORMALIZATION_MANIFEST_KEY: (
                self.filtered_review_normalization_policy.semantic_signature()
            ),
            "checkpoint_path": result.checkpoint_path,
            EVALUATION_CACHE_MANIFEST_KEY: evaluation_cache_path,
            EVALUATION_CACHE_BINDING_MANIFEST_KEY: evaluation_cache_binding,
            "prediction_cache_path": None,
            "predict_ahead_prediction_cache_path": None,
            "predict_ahead_curve_cache_path": None,
            "processed_review_count": result.processed_review_count,
            "last_review_id": result.last_review_id,
            "day_offset_origin": (
                int(day_offset_origin)
                if day_offset_origin is not None
                else old_manifest.get("day_offset_origin")
            ),
            "updated_at": int(time.time()),
            "inconsistent_acknowledged": (
                bool(old_manifest.get("inconsistent_acknowledged"))
                if status == "invalid"
                else False
            ),
        }
        if model_generation_uses_exact_timestamps(self.model_generation):
            rollover_phase_ms = (
                rollover_phase_ms
                if rollover_phase_ms is not None
                else _rollover_phase_from_manifest(old_manifest)
            )
            if rollover_phase_ms is not None:
                manifest[V2O_ROLLOVER_PHASE_MS_MANIFEST_KEY] = int(rollover_phase_ms)
        if model_generation_uses_raw_collection(self.model_generation):
            catalog = v2o_catalog_binding or old_manifest.get(V2O_CATALOG_MANIFEST_KEY)
            identity = v2o_model_identity or old_manifest.get(V2O_MODEL_IDENTITY_MANIFEST_KEY)
            if catalog is not None:
                manifest[V2O_CATALOG_MANIFEST_KEY] = dict(catalog)
            if identity is not None:
                manifest[V2O_MODEL_IDENTITY_MANIFEST_KEY] = dict(identity)
        # Status-only updates must keep pointing at the same immutable snapshot.
        # A newly staged manifest gets its own ID at publication, never the old
        # snapshot's ID.
        if previous_manifest is None and "snapshot_id" in old_manifest:
            manifest["snapshot_id"] = old_manifest["snapshot_id"]
        self.store.write_manifest(manifest)
        return result

    def _remove_legacy_durable_files(self) -> None:
        # Snapshot-aware store properties now select the newly committed files.
        # Clean only the old, explicitly known flat-layout files, not arbitrary
        # files in the profile or the selected snapshot.
        directory = self.store.checkpoints_dir
        cache_directory = directory / "evaluation_cache"
        cache_is_link = cache_directory.is_symlink() or (
            hasattr(cache_directory, "is_junction") and cache_directory.is_junction()
        )
        for path in (
            directory / f"latest{rwkv_checkpoint_suffix()}",
            directory / f"partial{rwkv_checkpoint_suffix()}",
            *(cache_directory / name for name in (
                "rwkv_evaluation_cache.sqlite",
                "rwkv_evaluation_cache.partial.sqlite",
                "rwkv_review_predictions.jsonl.gz",
                "rwkv_review_predictions.partial.jsonl.gz",
                "rwkv_predict_ahead_predictions.jsonl.gz",
                "rwkv_predict_ahead_predictions.partial.jsonl.gz",
                "rwkv_predict_ahead_curves.pkl",
                "rwkv_predict_ahead_curves.partial.pkl",
            ) if not cache_is_link),
        ):
            with suppress(Exception):
                path.unlink(missing_ok=True)


def _write_checkpoint_atomic(
    runtime,
    path: Path,
    rows: list[dict[str, Any]],
    *,
    storage_estimate: RustCheckpointStorageEstimate | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_checkpoint_write_has_disk_space(
        runtime,
        path,
        rows,
        storage_estimate=storage_estimate,
    )
    if getattr(runtime, "_state_scope", None) is not None:
        # Current RWKV-SRS scoped saves already merge through their own adjacent
        # temporary file and atomically replace ``path``. Saving to our secondary
        # temporary name would make the runtime remember a backing path that we
        # immediately rename away.
        try:
            runtime.save_checkpoint(path)
        except ValueError as exc:
            if _NATIVE_FILE_REPLACED not in str(exc):
                raise
            raise CheckpointError(CHECKPOINT_FILE_REPLACED_MESSAGE) from exc
        return

    tmp = _remove_stale_checkpoint_tmp(path)
    try:
        runtime.save_checkpoint(tmp)
        os.replace(tmp, path)
    except BaseException:
        with suppress(Exception):
            tmp.unlink(missing_ok=True)
        raise


def _runtime_supports_background_checkpoint_save(runtime) -> bool:
    return not _runtime_is_rust(runtime)


def _remove_stale_checkpoint_tmp(path: Path) -> Path:
    tmp = path.with_name(f"{path.name}.tmp{path.suffix}")
    with suppress(FileNotFoundError):
        tmp.unlink()
    return tmp


def _ensure_checkpoint_write_has_disk_space(
    runtime,
    path: Path,
    rows: list[dict[str, Any]],
    *,
    storage_estimate: RustCheckpointStorageEstimate | None = None,
    before_build: bool = False,
) -> None:
    if configured_rwkv_backend() == "rust" or _runtime_is_rust(runtime):
        try:
            estimate = storage_estimate or _rust_checkpoint_storage_estimate(
                runtime, rows, before_build=before_build
            )
            if estimate is None:  # pragma: no cover - guarded by the Rust branch
                return
            ensure_rust_checkpoint_disk_space_for_estimate(
                estimate, path, before_build=before_build
            )
        except StorageDiskSpaceError as exc:
            raise InsufficientCheckpointDiskSpaceError(str(exc)) from exc


def _rust_checkpoint_storage_estimate(
    runtime,
    rows: list[dict[str, Any]],
    *,
    before_build: bool = False,
) -> RustCheckpointStorageEstimate | None:
    if configured_rwkv_backend() != "rust" and not _runtime_is_rust(runtime):
        return None
    counts = rust_checkpoint_identity_counts(rows)
    return estimate_rust_checkpoint_storage_from_counts(
        counts,
        expected_checkpoint_bytes=_expected_checkpoint_bytes(
            runtime, counts, before_build=before_build
        ),
    )


def _gpu_refusal(runtime: Any) -> BaseException:
    """Why the runtime's ``gpu_available("predict")`` said no."""

    initialize = getattr(runtime, "initialize_gpu", None)
    if callable(initialize):
        try:
            initialize("predict")
        except (RuntimeError, ValueError) as exc:
            return exc
    return RuntimeError("The selected checkpoint scope could not initialize on the GPU.")


def _expected_checkpoint_bytes(
    runtime,
    counts: RustCheckpointIdentityCounts,
    *,
    before_build: bool,
) -> int | None:
    """RWKV-SRS's size for a checkpoint of ``runtime`` with these counts.

    It respects the storage precision and counts v3o's creation blocks in the
    state (all of the checkpoint's, also when only part of it is loaded). Before
    a build there are none to count, so the usual number of them is added (v3o
    goal D32). None: a test backend without this estimate.
    """

    expected_checkpoint_size = getattr(runtime, "expected_checkpoint_size", None)
    if not callable(expected_checkpoint_size):
        return None
    expected = int(expected_checkpoint_size(**counts.as_kwargs()))
    raw_collection = raw_collection_model_for_version(getattr(runtime, "model_version", None))
    if before_build and raw_collection is not None:
        expected += raw_collection.expected_block_bytes(counts, runtime.state_precision)
    return expected


def _runtime_is_rust(runtime) -> bool:
    return runtime_is_rust(runtime)


def _release_runtime_resources(runtime) -> None:
    release_runtime_resources(runtime)


def _existing_evaluation_cache_path_for_manifest(
    store: ProfileStore,
    *,
    partial: bool,
) -> str | None:
    path = _evaluation_cache_path(store, partial=partial)
    return str(path) if path.exists() else None


def _evaluation_cache_path(store: ProfileStore, *, partial: bool) -> Path:
    return store.partial_evaluation_cache_path if partial else store.evaluation_cache_path


def _evaluation_cache_path_from_manifest_or_store(
    manifest: dict[str, Any],
    store: ProfileStore,
    *,
    partial: bool,
) -> Path:
    value = manifest.get(EVALUATION_CACHE_MANIFEST_KEY)
    if value:
        path = Path(value)
        if path.exists():
            return path
    return _evaluation_cache_path(store, partial=partial)


def _evaluation_cache_binding(
    *,
    checkpoint_path: Path | None,
    cache_path: Path | None,
) -> dict[str, Any] | None:
    fingerprint = _checkpoint_history_fingerprint(checkpoint_path)
    if fingerprint is None or cache_path is None:
        return None
    try:
        precision = read_rust_checkpoint_metadata(checkpoint_path).state_precision
    except CheckpointMetadataError:
        return None
    try:
        cache_sha256, cache_size = evaluation_cache_file_digest(cache_path)
    except PredictionCacheError:
        return None
    return {
        "version": EVALUATION_CACHE_BINDING_VERSION,
        "algorithm": "sha256",
        "state_precision": precision,
        "cache_sha256": cache_sha256,
        "cache_size": cache_size,
        "checkpoint_history_fingerprint": fingerprint,
    }


def _checkpoint_history_fingerprint(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        metadata = read_rust_checkpoint_metadata(path)
    except CheckpointMetadataError:
        return None
    return _normalized_history_fingerprint(metadata.history_fingerprint)


def _normalized_history_fingerprint(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        version = int(value["version"])
        algorithm = str(value["algorithm"])
        canonicalization = str(value["canonicalization"])
        fields = [str(field) for field in value["fields"]]
        processed_count = int(value["processed_review_count"])
        last_review_id = _optional_int(value.get("last_review_id"))
        digest = str(value["digest"]).strip().lower()
    except (KeyError, TypeError, ValueError):
        return None
    if processed_count < 0 or len(digest) != 64:
        return None
    try:
        bytes.fromhex(digest)
    except ValueError:
        return None
    return {
        "version": version,
        "algorithm": algorithm,
        "canonicalization": canonicalization,
        "fields": fields,
        "last_review_id": last_review_id,
        "processed_review_count": processed_count,
        "digest": digest,
    }


def _evaluation_cache_candidates(store: ProfileStore) -> list[Path]:
    seen: set[str] = set()
    candidates: list[Path] = []
    manifest_path = store.manifest().get(EVALUATION_CACHE_MANIFEST_KEY)
    for candidate in (
        Path(manifest_path) if manifest_path else None,
        store.evaluation_cache_path,
        store.partial_evaluation_cache_path,
    ):
        if candidate is None:
            continue
        path = str(candidate)
        if path in seen:
            continue
        seen.add(path)
        candidates.append(candidate)
    return candidates


def _legacy_evaluation_cache_paths(store: ProfileStore) -> tuple[Path, ...]:
    return (
        store.prediction_cache_path,
        store.predict_ahead_prediction_cache_path,
        store.predict_ahead_curve_cache_path,
        store.partial_prediction_cache_path,
        store.partial_predict_ahead_prediction_cache_path,
        store.partial_predict_ahead_curve_cache_path,
    )


def _copy_curve_map(curves: dict[int, Any] | None) -> dict[int, Any] | None:
    return None if curves is None else dict(curves)


def _record_set_covers(
    records: PredictionRecordSet,
    specs: tuple[PredictionCacheSpec, ...],
    count: int,
) -> bool:
    return all(len(predictions_for_cache_spec(records, spec)) >= count for spec in specs)


def _normalize_prediction_cache_specs(
    specs: tuple[PredictionCacheSpec, ...] | None,
) -> tuple[PredictionCacheSpec, ...]:
    if specs is None:
        return (PER_REVIEW_CACHE_SPEC, PREDICT_AHEAD_CACHE_SPEC)
    unique: list[PredictionCacheSpec] = []
    for spec in specs:
        if spec not in (PER_REVIEW_CACHE_SPEC, PREDICT_AHEAD_CACHE_SPEC):
            raise ValueError(f"Unsupported RWKV prediction cache spec: {spec}")
        if spec not in unique:
            unique.append(spec)
    if PER_REVIEW_CACHE_SPEC not in unique:
        raise ValueError("RWKV prediction caching requires immediate review predictions.")
    return tuple(
        spec for spec in (PER_REVIEW_CACHE_SPEC, PREDICT_AHEAD_CACHE_SPEC) if spec in unique
    )


def _normalized_scalar_process_result(
    result: Any,
    *,
    return_curves: bool,
) -> tuple[float | None, Any | None]:
    """Keep every add-on live mutation on one stable result contract.

    Current RWKV-SRS returns a float when curves are disabled and a
    ``(prediction, curve)`` pair otherwise. Accepting a pair in no-curve mode
    also makes an in-place add-on upgrade tolerant of an already-loaded native
    adapter that still materializes the curve; the add-on discards it instead
    of failing after the state mutation has already committed.
    """

    if return_curves:
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("RWKV scalar processing did not return a prediction/curve pair.")
        prediction, curve = result
        return float(prediction), curve
    prediction = result[0] if isinstance(result, tuple) and result else result
    return None if prediction is None else float(prediction), None


def _positive_int_or_default(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return int(default)
    return parsed if parsed > 0 else int(default)


def _positive_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _call_runtime_predict_many(
    runtime,
    rows: list[dict[str, Any]],
    *,
    batch_size: int | None,
    mode: str,
    fallback_mode: str | None = None,
    input_context: RuntimeInputContext | None = None,
    model_generation: str | None = None,
) -> list[float]:
    kwargs: dict[str, Any] = {
        "mode": str(mode),
        "batch_size": None if batch_size is None else int(batch_size),
    }
    if fallback_mode is not None:
        kwargs["fallback_mode"] = str(fallback_mode)
    prediction_input = runtime_predict_many_input(
        runtime,
        rows,
        input_context=input_context,
        model_generation=model_generation,
    )

    predictions = list(runtime.predict_many(prediction_input, **kwargs))
    if len(predictions) != len(rows):
        raise RuntimeError(
            f"RWKV-SRS predict_many() returned {len(predictions)} results for {len(rows)} rows."
        )
    return predictions


def _last_review_id_from_rows(rows: list[dict[str, Any]]) -> int | None:
    if not rows:
        return None
    return int(rows[-1]["review_id"])


def _day_offset_origin_from_rows(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    first = rows[0]
    return int(first.get("raw_day_offset", first.get("day_offset", 0)))


def _optional_int(value) -> int | None:
    if value is None:
        return None
    return int(value)






def _v2o_history_check_tables(context: RuntimeInputContext | None) -> dict[str, Any]:
    """The collection's cards and decks, for RWKV-SRS's v2o history checks.

    Since RWKV-SRS 0.1.2 a v2o check compares the review rows and also where the
    collection places each card that has processed reviews: its note, its home
    deck, that deck's preset and its position among its note's cards. A reviewed
    card that was moved or deleted, or whose deck changed preset, fails the
    check, as it does for v1, whose rows carry these IDs. The tables are the
    ones a rebuild replays (``rebuild_v2o_collection``), and RWKV-SRS refuses a
    v2o check without them.
    """

    if not isinstance(context, V2oInputContext):
        raise CheckpointError("v2o requires its raw-collection input context.")
    return {"cards": context.catalog.card_rows(), "decks": context.catalog.deck_rows()}


def v2o_model_identity(model_id: str) -> dict[str, Any]:
    """The manifest-level identity binding of one v2o weight set (D5)."""

    return raw_collection_model("v2o").model_identity(model_id)


def _v2o_catalog_binding_is_well_formed(value: object) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("file") == V2O_CATALOG_FILE_NAME
        and isinstance(value.get("sha256"), str)
        and len(value["sha256"]) == 64
        and isinstance(value.get("size"), int)
    )


def _write_v2o_catalog_sidecar(path: Path, payload: bytes) -> dict[str, Any]:
    """Write the applied v2o catalog next to its checkpoint; return its binding."""

    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {
        "file": V2O_CATALOG_FILE_NAME,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size": len(payload),
    }


def read_v2o_catalog_sidecar(
    checkpoint_path: Path | str, binding: object, *, model_generation: str,
) -> V2oCatalog:
    """Read and verify the catalog bound to a durable v2o or v3o checkpoint.

    Without it the add-on cannot tell which catalog the state was given, so a
    missing or damaged file leaves only a rebuild (``UnusableCheckpointError``).
    The messages name ``model_generation``, the generation whose checkpoint it is.
    """

    label = model_generation_label(model_generation)
    if not _v2o_catalog_binding_is_well_formed(binding):
        raise UnusableCheckpointError(f"This {label} checkpoint has no catalog binding.")
    path = Path(checkpoint_path).parent / V2O_CATALOG_FILE_NAME
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise UnusableCheckpointError(
            f"This {label} checkpoint's catalog file is missing."
        ) from exc
    if len(payload) != binding["size"] or hashlib.sha256(payload).hexdigest() != binding["sha256"]:
        raise UnusableCheckpointError(
            f"This {label} checkpoint's catalog file does not match its manifest."
        )
    try:
        return V2oCatalog.from_bytes(payload)
    except ValueError as exc:
        raise UnusableCheckpointError(
            f"This {label} checkpoint's catalog file is damaged: {exc}."
        ) from exc


_DAY_BOUNDARY_CHANGED_MESSAGE = (
    "Anki's start of day changed after this RWKV checkpoint was built, and some reviews "
    "now fall on a different day. Rebuild the checkpoint, or continue with the old start "
    "of day."
)


def _rollover_phase_from_manifest(manifest: Mapping[str, Any]) -> int | None:
    """The frozen rollover phase of an exact-timestamp checkpoint (v2o, v3o)."""
    value = manifest.get(V2O_ROLLOVER_PHASE_MS_MANIFEST_KEY)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        phase = value
    elif isinstance(value, float) and value.is_integer():
        phase = int(value)
    else:
        return None
    return phase if 0 <= phase < MILLISECONDS_PER_DAY else None


def _checkpoint_file_signature(
    path: Path | None,
) -> tuple[str, int, int, int, int] | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (
        str(path.resolve()),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )


_SCOPE_ID_FIELDS = ("card_id", "note_id", "deck_id", "preset_id")


def _runtime_scope_cards(
    rows: list[dict[str, Any]],
    requested_cards: list[dict[str, Any]] | None,
    *,
    pending_start: int,
) -> list[dict[str, Any]] | None:
    if requested_cards is None:
        return None
    return _dedupe_scope_cards((*requested_cards, *rows[pending_start:]))


def _dedupe_scope_cards(
    cards: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[int | None, ...]] = set()
    for card in cards:
        try:
            card_id = int(card["card_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(
                "RWKV checkpoint scope cards require an integer card_id."
            ) from exc
        values = (
            card_id,
            _scope_optional_int(card.get("note_id")),
            _scope_optional_int(card.get("deck_id")),
            _scope_optional_int(card.get("preset_id")),
        )
        if values in seen:
            continue
        seen.add(values)
        unique.append(dict(zip(_SCOPE_ID_FIELDS, values, strict=True)))
    return unique


def _scope_key(
    cards: list[dict[str, Any]] | None,
) -> tuple[tuple[int | None, ...], ...] | None:
    if cards is None:
        return None
    return tuple(
        tuple(_scope_optional_int(card.get(field)) for field in _SCOPE_ID_FIELDS) for card in cards
    )


def _scope_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed_float = float(value)
    except (TypeError, ValueError):
        return int(value)
    if parsed_float != parsed_float:
        return None
    return int(value)
