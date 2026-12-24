from __future__ import annotations

from ..addon_config import (
    addon_config_for_mw,
    exclude_deleted_card_revlogs,
    retain_multiple_model_generations,
)
from ..anki_api import find_cards
from ..dataset_export import ensure_checkpoint_ready_from_load, load_review_data_for_checkpoint
from ..evaluation_comparison import (
    ComparisonCheckpointRequired,
    ComparisonEvaluationError,
    GenerationEvaluation,
)
from ..evaluation_predictions import load_current_evaluation_prediction_rows
from ..live_review_comparison import (
    LiveGenerationPredictions,
    compare_live_sessions,
    live_comparison_card_ids,
    live_comparison_generations,
    live_comparison_label,
    live_comparison_records,
    pair_live_generation_predictions,
)
from ..live_review_history import load_live_review_history
from ..live_review_history_controller import (
    LiveReviewHistoryController,
    LiveReviewHistorySearchUnavailable,
)
from ..live_review_rmse import load_live_rmse_bin_context
from ..live_review_stats import summarize_live_retention_records
from ..metrics import RWKVPredictionMode
from ..progress import CancelledError, ProgressReporter
from ..runtime import manager_for_mw
from .web_dialog import WebDialogHost, widget_uses_dark_palette


def open_live_review_history(parent, store) -> None:
    """Prepare the saved snapshot before constructing the modeless report."""
    from .common import run_with_progress
    from .web_message import show_web_warning

    collection = getattr(parent, "col", None)
    is_dark = widget_uses_dark_palette(parent)
    cutoff = _collection_day_cutoff(collection)
    comparison_generations = live_comparison_generations(
        include_deleted_reviews=not exclude_deleted_card_revlogs(addon_config_for_mw(parent)),
    )

    def search_card_ids(query: str) -> tuple[int, ...]:
        if collection is None or getattr(parent, "col", None) is not collection:
            raise LiveReviewHistorySearchUnavailable("collection unavailable")
        return tuple(int(card_id) for card_id in find_cards(collection, query))

    def operation(_col, progress):
        overview = load_live_review_history(
            store.live_review_history_path, session_limit=None, progress=progress,
        )
        controller = LiveReviewHistoryController(
            overview=overview,
            search_card_ids=search_card_ids,
            include_fsrs=True,
            is_dark=is_dark,
            next_day_at_seconds=cutoff,
            comparison_generations=comparison_generations,
        )
        progress.update(0, 1, "Preparing Live Review History display…")
        controller.prepare_display(progress)
        progress.update(1, 1, "Live Review History ready")
        return controller

    def success(controller):
        if getattr(parent, "col", None) is not collection:
            return
        dialog = LiveReviewHistoryDialog(parent, store, controller=controller)
        dialog.show()

    def failure(exc):
        if getattr(parent, "col", None) is collection:
            show_web_warning(
                f"Unable to open RWKV Live Review History: {exc}",
                title="RWKV", parent=parent,
            )

    run_with_progress(
        parent=parent,
        title="Live Review History",
        label="Loading saved Live Review History…",
        op=operation,
        uses_collection=False,
        on_success=success,
        on_failure=failure,
    )


class LiveReviewHistoryDialog(WebDialogHost):
    def __init__(self, parent, store, *, controller: LiveReviewHistoryController) -> None:
        self.col = getattr(parent, "col", None)
        self._collection_owner = parent
        self.store = store
        self._rmse_loading = False
        self._rmse_prepared_snapshot = None
        self._rmse_context = {}
        self._rmse_message = ""
        self.overview = controller.overview
        self._history_controller = controller
        super().__init__(
            parent,
            title="RWKV Live Review History",
            controller=self._history_controller,
            size=(1040, 700),
            requires_collection=True,
        )
        self._history_controller.attach_rerender(self.rerender)
        self._history_controller.attach_metrics_loader(self.prepare_rmse_bins)
        self._history_controller.attach_comparison_loader(self.load_comparison)

    @property
    def history_controller(self) -> LiveReviewHistoryController:
        return self._history_controller

    def load_comparison(self, generation: str, *, allow_build: bool = False) -> None:
        """Read one generation's forecasts for the saved answers, off the main thread.

        This is the Calibration Graph's comparison path: that generation's
        checkpoint is brought up to date, and its evaluation cache supplies one
        forecast per review. A missing checkpoint is built only after the user
        confirms, and kept only with Retain Multiple Model Generations. The
        active generation uses the active checkpoint and its usual recovery.
        """
        from .common import ProgressStage, run_with_progress_stages
        from .web_message import show_web_warning

        controller = self._history_controller
        if self.cleaned_up or controller.pending_compare_with != generation:
            return
        snapshot = controller.overview
        records = live_comparison_records(snapshot)
        if not records:
            # Nothing saved to compare, so no model state is needed.
            controller.finish_comparison(compare_live_sessions(
                snapshot, LiveGenerationPredictions(generation, {}), progress=ProgressReporter(),
            ))
            return
        if _live_session_active():
            # The session keeps the model runtime until it ends; loading would
            # wait for that without saying so.
            controller.cancel_comparison(generation)
            show_web_warning(
                "Stop the Live Session before comparing with an RWKV generation.",
                title=self.windowTitle(),
                parent=self,
            )
            return
        owner = self._collection_owner
        collection = self.col
        comparison = None
        try:
            manager = manager_for_mw(owner)
            retain = retain_multiple_model_generations(addon_config_for_mw(owner))
            if manager.model_generation != generation:
                comparison = GenerationEvaluation(
                    manager, generation, prediction_mode=RWKVPredictionMode.PER_REVIEW,
                )
                if comparison.needs_build and not allow_build:
                    self._confirm_comparison_build(comparison, retain=retain)
                    return
        except Exception as exc:  # The choice must never stay pending.
            controller.cancel_comparison(generation)
            show_web_warning(str(exc), title=self.windowTitle(), parent=self)
            return
        card_ids = live_comparison_card_ids(snapshot)

        def load_op(col, progress, _previous):
            if col is None or col is not collection:
                raise RuntimeError("The collection is no longer available.")
            if comparison is not None:
                return comparison.load_review_data(col, progress)
            return load_review_data_for_checkpoint(
                col, manager.store, manager, progress, allow_incremental=True,
            )

        def compare_op(_col, progress, review_load):
            def compared(rows):
                predictions = pair_live_generation_predictions(
                    records, rows, generation=generation, progress=progress,
                )
                return compare_live_sessions(snapshot, predictions, progress=progress)

            if comparison is not None:
                return comparison.consume_prediction_rows(
                    review_load, progress, card_ids=card_ids, consume=compared,
                    allow_build=allow_build, retain=retain,
                )
            readiness = ensure_checkpoint_ready_from_load(
                manager, review_load, progress, wait_for_save=True, capture_prediction_tail=True,
            )
            return compared(load_current_evaluation_prediction_rows(
                readiness, manager.store, manager, progress,
                prediction_mode=RWKVPredictionMode.PER_REVIEW, card_ids=card_ids,
            ))

        def success(result) -> None:
            if not self.cleaned_up:
                controller.finish_comparison(result)

        def failure(exc: Exception) -> None:
            if self.cleaned_up:
                return
            if isinstance(exc, ComparisonCheckpointRequired) and comparison is not None:
                self._confirm_comparison_build(comparison, retain=retain)
                return
            controller.cancel_comparison(generation)
            if comparison is not None or isinstance(exc, ComparisonEvaluationError):
                # An alternate generation's failure never enters the active
                # checkpoint's recovery.
                show_web_warning(str(exc), title=self.windowTitle(), parent=self)
                return
            from .checkpoint_failure import handle_checkpoint_failure

            handle_checkpoint_failure(
                exc, lambda: self._retry_comparison(generation), parent=self,
            )

        def cancelled() -> None:
            if not self.cleaned_up:
                controller.cancel_comparison(generation)

        run_with_progress_stages(
            parent=self,
            title="Live Review History",
            label=f"Loading RWKV {live_comparison_label(generation)} predictions…",
            stages=[
                ProgressStage(load_op, uses_collection=True),
                ProgressStage(compare_op, uses_collection=False),
            ],
            on_success=success,
            on_failure=failure,
            on_cancel=cancelled,
        )

    def _confirm_comparison_build(self, comparison, *, retain: bool) -> None:
        from .web_message import ask_web_confirmation

        generation = comparison.generation

        def confirmed(accepted: bool) -> None:
            if self.cleaned_up:
                return
            controller = self._history_controller
            if accepted and controller.pending_compare_with == generation:
                self.load_comparison(generation, allow_build=True)
            else:
                controller.cancel_comparison(generation)

        ask_web_confirmation(
            parent=self,
            title="Build comparison model",
            message=comparison.build_warning(retain=retain),
            confirm_label="Okay",
            cancel_label="Cancel",
            on_result=confirmed,
        )

    def _retry_comparison(self, generation: str) -> None:
        """After Continue Anyway, choose the generation again as the page would."""
        controller = self._history_controller
        if not self.cleaned_up and controller.pending_compare_with is None:
            controller.choose_compare_with(generation)

    def prepare_rmse_bins(self) -> None:
        """On demand, load bins once and calculate the selected metrics off-thread."""
        from .common import run_with_progress

        if self.cleaned_up or self._rmse_loading:
            return
        controller = self._history_controller
        request = controller.metrics_request()
        if request is None:
            return
        snapshot = controller.overview
        needs_context = self._rmse_prepared_snapshot is not snapshot
        context = self._rmse_context
        message = self._rmse_message
        self._rmse_loading = True
        collection = self.col

        def operation(col, progress):
            prepared_context, notice = context, message
            if needs_context:
                prepared_context, notice = {}, ""
                if snapshot.summary.records:
                    try:
                        if col is None or col is not collection:
                            raise RuntimeError("The collection is no longer available.")
                        prepared_context = load_live_rmse_bin_context(
                            col, self.store, snapshot.summary.records, progress,
                        )
                    except CancelledError:
                        raise
                    except Exception as exc:
                        # LogLoss/AUC require no Anki history and remain usable.
                        notice = (
                            f"RMSE(bins) is unavailable: {str(exc)[:500]}. Reopen History to retry."
                        )
            summaries = []
            for selected, label in (
                (request.summary, "Calculating All Reviews evaluation metrics…"),
                (request.session_summary, "Calculating session evaluation metrics…"),
            ):
                progress.check_cancelled()
                if selected is None:
                    summaries.append(None)
                    continue
                progress.update(0, 1, label)
                summaries.append(summarize_live_retention_records(
                    selected.records, skipped_count=selected.skipped_count,
                    rmse_bin_context=prepared_context, include_auc=True, progress=progress,
                ))
            progress.check_cancelled()
            progress.update(1, 1, "Live evaluation metrics ready")
            return prepared_context, notice, *summaries

        def still_current():
            return (
                not self.cleaned_up and controller.overview is snapshot
                and getattr(self._collection_owner, "col", None) is collection
            )

        def finish(result):
            self._rmse_loading = False
            if not still_current():
                return
            self._rmse_context, self._rmse_message, summary, session_summary = result
            self._rmse_prepared_snapshot = snapshot
            if not controller.finish_metrics(
                request, summary, session_summary=session_summary, message=self._rmse_message,
            ):
                # A newer session/filter selection may have arrived while busy.
                self.prepare_rmse_bins()

        def unsuccessful(message):
            self._rmse_loading = False
            if still_current() and not controller.cancel_metrics(request, message):
                self.prepare_rmse_bins()

        run_with_progress(
            parent=self,
            title="Live Review History",
            label="Preparing evaluation metrics…",
            op=operation,
            uses_collection=needs_context and bool(snapshot.summary.records),
            on_success=finish,
            on_failure=lambda exc: unsuccessful(
                f"Evaluation metrics are unavailable: {str(exc)[:500]}. "
                "Switch to Retention and back to Evaluation Metrics to retry.",
            ),
            on_cancel=lambda: unsuccessful(
                "Evaluation metrics cancelled. Switch to Retention and back "
                "to Evaluation Metrics to retry.",
            ),
        )


def _live_session_active() -> bool:
    """Whether a Live Session holds the model runtime (it does until it ends)."""
    from .live_review_bridge import active_live_review_session

    return active_live_review_session() is not None


def _collection_day_cutoff(col) -> int | None:
    if col is None:
        return None
    try:
        value = int(col.sched.day_cutoff)
    except (AttributeError, TypeError, ValueError):
        return None
    return value if value > 0 else None
