from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from aqt import mw
from aqt.qt import Qt

from ..anki_api import find_cards
from ..checkpoint_manager import MissingCheckpointError
from ..checkpoint_progress import update_checkpoint_collection_data
from ..dataset_export import (
    latest_collection_review_timestamp_seconds,
    load_review_data_for_checkpoint,
    open_checkpoint_runtime_from_load,
)
from ..live_prediction_benchmark import open_live_prediction_benchmark_session
from ..model_generation import DEFAULT_MODEL_GENERATION
from ..process_many_benchmark import benchmark_process_many_rows
from ..process_speed_cache import (
    cache_process_many_curve_speed_test,
    cache_process_many_speed_test,
    process_many_speed_cache_path,
)
from ..review_rows import (
    checkpoint_scope_cards_for_card_ids,
    prediction_rows_for_card_ids,
)
from ..runtime import manager_for_mw, store_for_mw
from ..runtime_inputs import RuntimeInputContext, input_context_for_generation
from ..rwkv_performance_modes import prediction_mode_math
from ..setup_wizard_benchmarks import (
    SETUP_MODE_REPETITIONS,
    SETUP_PREDICTION_COUNT_LIMIT,
    PredictionRefreshSearchResult,
    search_prediction_refresh_count,
)
from ..speed_test import (
    PREDICT_MANY_SPEED_TEST_SIZES,
    capped_curve_speed_test_rows,
    capped_process_speed_test_rows,
    predictable_state_backed_card_ids,
    run_live_prediction_speed_test,
    run_predict_many_speed_test,
    run_process_many_curve_speed_test,
    run_process_many_speed_test,
    speed_test_checkpoint_is_usable,
    speed_test_modes,
)
from ..speed_test_html import (
    render_curve_speed_test_html,
    render_live_prediction_speed_test_html,
    render_predict_many_speed_test_html,
    render_process_many_speed_test_html,
)
from ..timestamp_context import (
    millisecond_aligned_timestamp_seconds,
)
from ..web_dialog_controller import CloseOnlyReportController
from .checkpoint_failure import handle_checkpoint_failure
from .common import ProgressStage, run_action_with_progress_stages
from .web_dialog import WebDialogHost, widget_uses_dark_palette

_PROGRESS_CLEANUP_DELAY_MS = 50
_is_dark_widget = widget_uses_dark_palette


@dataclass(frozen=True)
class _PredictSpeedTestInput:
    review_load: object
    card_ids: tuple[int, ...]
    collection_card_count: int
    eligible_card_count: int
    target_timestamp_seconds: float


@dataclass(frozen=True)
class _ProcessSpeedTestInput:
    rows: tuple[dict[str, Any], ...]
    available_review_count: int
    input_context: RuntimeInputContext | None = None


class SpeedTestResultsDialog(WebDialogHost):
    def __init__(
        self,
        parent,
        *,
        title: str,
        render_html: Callable[[int], str],
    ) -> None:
        self._report_controller = CloseOnlyReportController(render_html)
        super().__init__(
            parent,
            title=title,
            controller=self._report_controller,
            size=(860, 560),
            web_minimum_height=440,
            modality=Qt.WindowModality.WindowModal,
        )


def _show_results_after_progress_cleanup(
    parent,
    *,
    title: str,
    render_html: Callable[[int], str],
) -> None:
    _show_dialog_after_progress_cleanup(
        parent,
        lambda: SpeedTestResultsDialog(parent, title=title, render_html=render_html),
    )


def _show_dialog_after_progress_cleanup(parent, create: Callable[[], WebDialogHost]) -> None:
    """Open results after the preceding progress presentation has been released.

    The shared progress adapter is asynchronous and uses no nested event loop.
    Retain the short handoff so a standalone progress host can finish its Qt
    deletion/modality cleanup before its result host is opened. In-page
    progress overlays use the same path for deterministic parent checks.
    """

    def show() -> None:
        if _result_parent_is_visible(parent):
            create().open()

    mw.progress.single_shot(
        _PROGRESS_CLEANUP_DELAY_MS,
        show,
        requires_collection=False,
    )


def _result_parent_is_visible(parent) -> bool:
    is_visible = getattr(parent, "isVisible", None)
    if not callable(is_visible):
        return True
    try:
        return bool(is_visible())
    except RuntimeError:
        return False


def show_predict_many_speed_test(
    *,
    parent,
    button,
    batch_sizes: dict[str, int | None],
    gpu_available: bool,
    generation_gpu_available: Mapping[str, bool] | None = None,
) -> None:
    """``generation_gpu_available``: each generation's own GPU answer for
    prediction (v3o goal D12); the test offers GPU modes by the answer of the
    generation it runs, the loaded checkpoint's, else by ``gpu_available``."""

    manager = manager_for_mw(mw)
    store = store_for_mw(mw)

    def collect_op(col, progress, _previous):
        _require_usable_checkpoint(manager)
        review_load = load_review_data_for_checkpoint(
            col,
            store,
            manager,
            progress,
            allow_incremental=True,
        )
        update_checkpoint_collection_data(
            progress,
            "Finding cards with processed RWKV state for speed test",
        )
        all_card_ids = sorted(int(card_id) for card_id in find_cards(col, ""))
        eligible_card_ids = predictable_state_backed_card_ids(
            all_card_ids,
            review_load.review_data,
        )
        maximum = max(PREDICT_MANY_SPEED_TEST_SIZES)
        latest_review = latest_collection_review_timestamp_seconds(col)
        target_timestamp = millisecond_aligned_timestamp_seconds(
            max(
                time.time(),
                0.0 if latest_review is None else float(latest_review),
            )
        )
        return _PredictSpeedTestInput(
            review_load=review_load,
            card_ids=eligible_card_ids[:maximum],
            collection_card_count=len(all_card_ids),
            eligible_card_count=len(eligible_card_ids),
            target_timestamp_seconds=target_timestamp,
        )

    def benchmark_op(_col, progress, previous):
        input_data = previous
        lease = None
        try:
            readiness, lease = open_checkpoint_runtime_from_load(
                manager,
                input_data.review_load,
                progress,
                scope_cards=checkpoint_scope_cards_for_card_ids(
                    input_data.card_ids,
                    input_data.review_load.review_data,
                ),
                gpu_prediction_math="fp32",
            )
            rows = prediction_rows_for_card_ids(
                input_data.card_ids,
                readiness.review_data,
                target_timestamp_seconds=input_data.target_timestamp_seconds,
            )
            input_context = _input_context_for_runtime(
                readiness.review_data,
                lease,
            )
            current_math = "fp32"

            def open_session(batch, mode, batch_size, refresh_limit):
                nonlocal lease, current_math
                requested_math = prediction_mode_math(mode)
                if current_math != requested_math:
                    lease.close()
                    lease = None
                    _readiness, lease = open_checkpoint_runtime_from_load(
                        manager,
                        input_data.review_load,
                        progress,
                        scope_cards=checkpoint_scope_cards_for_card_ids(
                            input_data.card_ids, input_data.review_load.review_data,
                        ),
                        gpu_prediction_math=requested_math,
                    )
                    current_math = requested_math
                return open_live_prediction_benchmark_session(
                    lease, batch, mode=mode, batch_size=batch_size,
                    refresh_limit=refresh_limit,
                    target_timestamp_seconds=input_data.target_timestamp_seconds,
                    input_context=input_context,
                )

            generation = _requested_model_generation(None, manager)
            return run_predict_many_speed_test(
                rows,
                collection_card_count=input_data.collection_card_count,
                eligible_card_count=input_data.eligible_card_count,
                model_id=lease.model_id,
                modes=speed_test_modes(
                    gpu_available=(generation_gpu_available or {}).get(
                        generation, gpu_available,
                    ),
                    model_generation=generation,
                ),
                batch_sizes=batch_sizes,
                open_session=open_session,
                progress=progress,
            )
        finally:
            # The lease token is the speed test's ownership boundary. Closing
            # it releases only the scoped native runtime opened above. A
            # manager-wide unload could tear down a Browser/Live scope that
            # acquired the manager while this staged operation was finishing.
            if lease is not None:
                lease.close()

    def success(result) -> None:
        is_dark = _is_dark_widget(parent)
        _show_results_after_progress_cleanup(
            parent,
            title="Prediction Throughput Speed Test",
            render_html=lambda generation: render_predict_many_speed_test_html(
                result,
                is_dark=is_dark,
                generation=generation,
            ),
        )

    def failure(exc: Exception) -> None:
        handle_checkpoint_failure(
            exc,
            lambda: show_predict_many_speed_test(
                parent=parent,
                button=button,
                batch_sizes=batch_sizes,
                gpu_available=gpu_available,
                generation_gpu_available=generation_gpu_available,
            ),
            parent=parent,
        )

    run_action_with_progress_stages(
        button=button,
        parent=parent,
        title="Prediction Throughput Speed Test",
        label="Preparing prediction throughput speed test",
        stages=[
            ProgressStage(collect_op, uses_collection=True),
            ProgressStage(benchmark_op, uses_collection=False),
        ],
        on_success=success,
        on_failure=failure,
        on_finish=lambda: _finish_speed_test(button),
    )


def show_process_many_speed_test(
    *,
    parent,
    button,
    gpu_available: bool,
    calculate_curves: bool,
    model_id: str | None = None,
    model_generation: str | None = None,
    state_precision: str | None = None,
) -> None:
    manager = manager_for_mw(mw)
    store = store_for_mw(mw)
    selected_model_id = str(model_id or manager.model_id)
    selected_generation = _requested_model_generation(model_generation, manager)
    selected_precision = state_precision or getattr(manager, "state_precision", "fp32")

    def collect_op(col, progress, _previous):
        _require_usable_checkpoint(manager)
        review_load = load_review_data_for_checkpoint(
            col,
            store,
            manager,
            progress,
            allow_incremental=True,
            model_generation=selected_generation,
        )
        update_checkpoint_collection_data(progress, "Preparing review rows for speed test")
        review_rows = review_load.review_data.rows
        return _ProcessSpeedTestInput(
            rows=tuple(capped_process_speed_test_rows(review_rows)),
            available_review_count=len(review_rows),
            input_context=_input_context_for_generation(
                review_load.review_data,
                selected_generation,
            ),
        )

    def benchmark_op(_col, progress, previous):
        input_data = previous
        modes = speed_test_modes(gpu_available=gpu_available, process=True)
        slot = manager.reserve_runtime_slot(progress)
        try:
            result = run_process_many_speed_test(
                review_count=len(input_data.rows),
                available_review_count=input_data.available_review_count,
                model_id=selected_model_id,
                return_curves=bool(calculate_curves),
                modes=modes,
                run_mode=lambda mode, review_count: benchmark_process_many_rows(
                    input_data.rows[:review_count],
                    model_id=selected_model_id,
                    model_generation=selected_generation,
                    state_precision=selected_precision,
                    mode=mode,
                    return_curves=bool(calculate_curves),
                    input_context=input_data.input_context,
                ),
                progress=progress,
            )
        finally:
            slot.close()
        # This is a disposable optimization cache. A read-only or unavailable
        # cache directory must not turn a successful benchmark into a failure.
        with suppress(OSError, TypeError, ValueError):
            cache_process_many_speed_test(
                process_many_speed_cache_path(store.cache_dir),
                result,
                state_precision=selected_precision,
            )
        return result

    def success(result) -> None:
        is_dark = _is_dark_widget(parent)
        _show_results_after_progress_cleanup(
            parent,
            title="State Building Speed Test",
            render_html=lambda generation: render_process_many_speed_test_html(
                result,
                is_dark=is_dark,
                generation=generation,
            ),
        )

    def failure(exc: Exception) -> None:
        handle_checkpoint_failure(
            exc,
            lambda: show_process_many_speed_test(
                parent=parent,
                button=button,
                gpu_available=gpu_available,
                calculate_curves=calculate_curves,
                model_id=selected_model_id,
                model_generation=selected_generation,
                state_precision=selected_precision,
            ),
            parent=parent,
        )

    run_action_with_progress_stages(
        button=button,
        parent=parent,
        title="State Building Speed Test",
        label="Preparing state-building speed test",
        stages=[
            ProgressStage(collect_op, uses_collection=True),
            ProgressStage(benchmark_op, uses_collection=False),
        ],
        on_success=success,
        on_failure=failure,
        on_finish=lambda: _finish_speed_test(button),
    )


def show_curve_calculation_speed_test(
    *,
    parent,
    button,
    mode: str,
    model_id: str | None = None,
    model_generation: str | None = None,
    state_precision: str | None = None,
) -> None:
    manager = manager_for_mw(mw)
    store = store_for_mw(mw)
    selected_model_id = str(model_id or manager.model_id)
    selected_generation = _requested_model_generation(model_generation, manager)
    selected_precision = state_precision or getattr(manager, "state_precision", "fp32")

    def collect_op(col, progress, _previous):
        _require_usable_checkpoint(manager)
        review_load = load_review_data_for_checkpoint(
            col,
            store,
            manager,
            progress,
            allow_incremental=True,
            model_generation=selected_generation,
        )
        update_checkpoint_collection_data(
            progress,
            "Preparing 10,000 review rows for the curve comparison",
        )
        review_rows = review_load.review_data.rows
        return _ProcessSpeedTestInput(
            rows=tuple(capped_curve_speed_test_rows(review_rows)),
            available_review_count=len(review_rows),
            input_context=_input_context_for_generation(
                review_load.review_data,
                selected_generation,
            ),
        )

    def benchmark_op(_col, progress, previous):
        input_data = previous
        slot = manager.reserve_runtime_slot(progress)
        try:
            result = run_process_many_curve_speed_test(
                review_count=len(input_data.rows),
                available_review_count=input_data.available_review_count,
                model_id=selected_model_id,
                mode=mode,
                run_once=lambda return_curves: benchmark_process_many_rows(
                    input_data.rows,
                    model_id=selected_model_id,
                    model_generation=selected_generation,
                    state_precision=selected_precision,
                    mode=mode,
                    return_curves=return_curves,
                    input_context=input_data.input_context,
                ),
                progress=progress,
            )
        finally:
            slot.close()
        # Retain the exact on/off measurements so a later checkpoint estimate
        # does not substitute a generic curve-overhead assumption for data the
        # user has already measured. Cache failure must not fail the benchmark.
        with suppress(OSError, TypeError, ValueError):
            cache_process_many_curve_speed_test(
                process_many_speed_cache_path(store.cache_dir),
                result,
                state_precision=selected_precision,
            )
        return result

    def success(result) -> None:
        is_dark = _is_dark_widget(parent)
        _show_results_after_progress_cleanup(
            parent,
            title="Forgetting Curve Speed Test",
            render_html=lambda generation: render_curve_speed_test_html(
                result,
                is_dark=is_dark,
                generation=generation,
            ),
        )

    def failure(exc: Exception) -> None:
        handle_checkpoint_failure(
            exc,
            lambda: show_curve_calculation_speed_test(
                parent=parent,
                button=button,
                mode=mode,
                model_id=selected_model_id,
                model_generation=selected_generation,
                state_precision=selected_precision,
            ),
            parent=parent,
        )

    run_action_with_progress_stages(
        button=button,
        parent=parent,
        title="Forgetting Curve Speed Test",
        label="Preparing curve calculation speed test",
        stages=[
            ProgressStage(collect_op, uses_collection=True),
            ProgressStage(benchmark_op, uses_collection=False),
        ],
        on_success=success,
        on_failure=failure,
        on_finish=lambda: _finish_speed_test(button),
    )


def show_live_prediction_speed_test(
    *,
    parent,
    button,
    mode: str,
    card_count: int,
    batch_size: int | None,
    on_auto_count: Callable[[PredictionRefreshSearchResult], None] | None = None,
) -> None:
    manager = manager_for_mw(mw)
    store = store_for_mw(mw)
    requested_card_count = max(1, int(card_count))
    scope_limit = SETUP_PREDICTION_COUNT_LIMIT if on_auto_count else requested_card_count
    title = "Auto Cards Checked Between Reviews" if on_auto_count else (
        "Between-Review Prediction Speed Test"
    )

    def collect_op(col, progress, _previous):
        _require_usable_checkpoint(manager)
        review_load = load_review_data_for_checkpoint(
            col,
            store,
            manager,
            progress,
            allow_incremental=True,
        )
        update_checkpoint_collection_data(
            progress,
            "Finding state-backed cards for the Live Session speed test",
        )
        all_card_ids = sorted(int(card_id) for card_id in find_cards(col, ""))
        eligible_card_ids = predictable_state_backed_card_ids(
            all_card_ids,
            review_load.review_data,
        )
        latest_review = latest_collection_review_timestamp_seconds(col)
        target_timestamp = millisecond_aligned_timestamp_seconds(
            max(
                time.time(),
                0.0 if latest_review is None else float(latest_review),
            )
        )
        return _PredictSpeedTestInput(
            review_load=review_load,
            card_ids=eligible_card_ids[:scope_limit],
            collection_card_count=len(all_card_ids),
            eligible_card_count=len(eligible_card_ids),
            target_timestamp_seconds=target_timestamp,
        )

    def benchmark_op(_col, progress, previous):
        input_data = previous
        lease = None
        try:
            readiness, lease = open_checkpoint_runtime_from_load(
                manager,
                input_data.review_load,
                progress,
                scope_cards=checkpoint_scope_cards_for_card_ids(
                    input_data.card_ids,
                    input_data.review_load.review_data,
                ),
                gpu_prediction_math=prediction_mode_math(mode),
            )
            rows = prediction_rows_for_card_ids(
                input_data.card_ids,
                readiness.review_data,
                target_timestamp_seconds=input_data.target_timestamp_seconds,
            )
            input_context = _input_context_for_runtime(
                readiness.review_data,
                lease,
            )

            def open_session(batch, selected_mode, _selected_batch_size, refresh_limit):
                return open_live_prediction_benchmark_session(
                    lease,
                    batch,
                    mode=selected_mode,
                    batch_size=batch_size,
                    refresh_limit=refresh_limit,
                    target_timestamp_seconds=input_data.target_timestamp_seconds,
                    input_context=input_context,
                )

            if on_auto_count is not None:
                return search_prediction_refresh_count(
                    rows,
                    eligible_card_count=input_data.eligible_card_count,
                    mode=mode,
                    open_session=open_session,
                    progress=progress,
                    repetitions=SETUP_MODE_REPETITIONS,
                    require_under_target=True,
                )
            return run_live_prediction_speed_test(
                rows,
                requested_card_count=requested_card_count,
                eligible_card_count=input_data.eligible_card_count,
                model_id=lease.model_id,
                mode=mode,
                batch_size=batch_size,
                open_session=open_session,
                progress=progress,
            )
        finally:
            if lease is not None:
                lease.close()

    def success(result) -> None:
        if on_auto_count is not None:
            if _result_parent_is_visible(parent):
                on_auto_count(result)
            return
        is_dark = _is_dark_widget(parent)
        _show_results_after_progress_cleanup(
            parent,
            title="Between-Review Prediction Speed Test",
            render_html=lambda generation: render_live_prediction_speed_test_html(
                result,
                is_dark=is_dark,
                generation=generation,
            ),
        )

    def failure(exc: Exception) -> None:
        handle_checkpoint_failure(
            exc,
            lambda: show_live_prediction_speed_test(
                parent=parent,
                button=button,
                mode=mode,
                card_count=requested_card_count,
                batch_size=batch_size,
                on_auto_count=on_auto_count,
            ),
            parent=parent,
        )

    run_action_with_progress_stages(
        button=button,
        parent=parent,
        title=title,
        label="Preparing Live Session prediction speed test",
        stages=[
            ProgressStage(collect_op, uses_collection=True),
            ProgressStage(benchmark_op, uses_collection=False),
        ],
        on_success=success,
        on_failure=failure,
        on_finish=lambda: _finish_speed_test(button),
    )


def _input_context_for_runtime(review_data, runtime) -> RuntimeInputContext | None:
    generation = getattr(
        runtime,
        "model_generation",
        getattr(runtime, "model_version", "v1"),
    )
    bound = getattr(runtime, "input_context", None)
    return bound or input_context_for_generation(review_data, generation)


def _requested_model_generation(value: str | None, runtime) -> str:
    return str(
        getattr(runtime, "model_generation", DEFAULT_MODEL_GENERATION)
        if value is None
        else value
    )


def _input_context_for_generation(
    review_data,
    model_generation: str,
) -> RuntimeInputContext | None:
    return input_context_for_generation(review_data, model_generation)


def _require_usable_checkpoint(manager) -> None:
    if not speed_test_checkpoint_is_usable(manager):
        raise MissingCheckpointError("No usable RWKV checkpoint is available for a speed test.")


def _finish_speed_test(button) -> None:
    # Manager resources are deliberately not touched here. The prediction
    # benchmark closes its own lease, while process_many releases its disposable
    # runtime before this callback. A staged operation may finish after another
    # owner acquires the shared manager.
    with suppress(RuntimeError):
        button.setEnabled(True)
