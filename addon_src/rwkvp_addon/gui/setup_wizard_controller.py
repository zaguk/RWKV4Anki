from __future__ import annotations

# Inline wizard HTML is intentionally kept readable as browser source.
# ruff: noqa: E501
# This controller intentionally keeps Qt wiring thin.  The wizard's durable
# choices are ordinary config values, benchmark work runs through background
# stages, and the webview receives only escaped presentation fragments.
import html
import json
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from aqt import mw

from ..addon_config import (
    EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY,
    LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY,
    MODEL_CONFIG_KEY,
    MODEL_GENERATION_CONFIG_KEY,
    PREDICT_MANY_MODE_CONFIG_KEY,
    PROCESS_MANY_MODE_CONFIG_KEY,
    USE_FP16_STATE_CONFIG_KEY,
    calculate_forgetting_curves,
    configured_model_generation,
    configured_runtime_model_id,
    default_addon_config,
    predict_many_batch_size,
    predict_many_mode,
    rwkv_immediate_enabled,
    state_precision,
)
from ..anki_api import find_cards
from ..checkpoint_storage import format_storage_bytes
from ..dataset_export import (
    latest_collection_review_timestamp_seconds,
    load_review_data_for_checkpoint,
    load_review_data_from_collection,
    open_checkpoint_runtime_from_load,
)
from ..glossary import GlossaryRenderer
from ..live_prediction_benchmark import open_live_prediction_benchmark_session
from ..metrics import MetricResult
from ..model_generation import (
    FRESH_INSTALL_MODEL_GENERATION,
    MODEL_GENERATIONS,
    V1_MODEL_GENERATION,
    history_generation_for_model_generation,
    model_generation_label,
    model_generation_supports_curves,
    model_generation_uses_exact_timestamps,
    model_generation_uses_raw_collection,
    normalize_model_generation,
)
from ..model_storage import default_model_id_for_generation
from ..precision_comparison import (
    StatePrecisionComparisonResult,
    run_state_precision_comparison,
    state_precision_comparison_plan,
)
from ..precision_comparison_html import state_precision_comparison_payload
from ..process_many_benchmark import benchmark_process_many_rows
from ..process_speed_cache import (
    cache_setup_process_mode_benchmark,
    process_many_speed_cache_path,
)
from ..progress import CoalescedProgressCallback, TimedProgressReporter, format_eta
from ..review_rows import (
    checkpoint_scope_cards_for_card_ids,
    prediction_rows_for_card_ids,
)
from ..review_type_normalization import (
    filtered_review_normalization_policy_for_store,
    filtered_review_policy_from_config_values,
)
from ..runtime_inputs import RuntimeInputContext, input_context_for_generation
from ..rwkv_performance_modes import (
    DEFAULT_PREDICTION_MODE,
    PREDICT_MANY_FAST_MODE,
    PROCESS_MANY_FAST_MODE,
    predict_many_uses_gpu,
    prediction_mode_label,
    prediction_mode_math,
    process_many_uses_gpu,
)
from ..rwkv_processing import (
    _begin_bulk_gpu_process,
    _finish_bulk_gpu_process,
    _runtime_process_many,
    new_rwkvp_runtime,
)
from ..rwkv_runtime_resources import release_runtime_resources
from ..setup_view import SetupContent
from ..setup_wizard import (
    METRIC_DISPLAY_DECIMAL_PLACES,
    apply_setup_feature_choices,
    apply_setup_immediate_choice,
    estimate_optimization_durations,
    lower_is_better_improvement_percent,
    metric_values_tie_at_display_precision,
    select_metric_winner,
    summarize_setup_config,
    valid_metric_candidate_keys,
)
from ..setup_wizard_benchmarks import (
    SETUP_PROCESS_REVIEW_LIMIT,
    NoProcessableReviewsError,
    PredictionRefreshSearchResult,
    SetupPredictionModeBenchmarkResult,
    SetupProcessModeBenchmarkResult,
    process_history_state_only,
    run_prediction_mode_benchmark,
    run_process_mode_benchmark,
    search_prediction_refresh_count,
)
from ..speed_test import (
    ProcessManyCurveSpeedTestResult,
    capped_curve_speed_test_rows,
    predictable_state_backed_card_ids,
    run_process_many_curve_speed_test,
    speed_test_checkpoint_is_usable,
)
from ..state_comparison import (
    ImmediateStateComparisonMeasurement,
    ImmediateStateComparisonPlan,
    ImmediateStateComparisonResult,
    current_review_rows_from_included_history,
    deleted_review_comparison_plan,
    generation_comparison_plan,
    generation_model_deleted_review_matrix_plan,
    model_comparison_plan,
    run_immediate_state_comparison,
)
from ..timestamp_context import millisecond_aligned_timestamp_seconds
from ..v2o_inputs import V2oInputContext
from ..v2o_runtime import rebuild_v2o_with_fallback
from .background_stages import ProgressStage, run_background_stages
from .web_dialog import widget_uses_dark_palette

if TYPE_CHECKING:
    from .config_dialog import RWKVConfigDialog


_MAX_TUNED_PREDICTION_CARDS = 99_999
_SETUP_SPEED_TEST_EVENTS = frozenset(
    {"run-performance", "run-process-performance", "run-curve-test"}
)
_NO_PROCESSABLE_SPEED_TESTS_REASON = (
    "Unavailable for the rest of this setup session because this collection has no "
    "processable reviews to benchmark. Setup will use the recommended defaults."
)
_SETUP_HISTORY_EXCLUDED_EVENTS = frozenset(
    {
        "back",
        "cancel-run",
        "exit",
        "exit-discard",
        "exit-keep",
        "exit-resume",
        "finish",
        "initial-build",
        "initial-done",
        "retry",
    }
)


@dataclass(frozen=True)
class _PerformanceInput:
    review_load: object
    process_rows: Sequence[Mapping[str, Any]]
    prediction_rows: tuple[dict[str, Any], ...]
    eligible_card_ids: tuple[int, ...]
    eligible_card_count: int
    collection_card_count: int
    target_timestamp_seconds: float


@dataclass(frozen=True)
class _PerformanceResult:
    process: SetupProcessModeBenchmarkResult
    prediction: SetupPredictionModeBenchmarkResult | None
    refresh_search: PredictionRefreshSearchResult | None
    available_review_count: int = 0


@dataclass(frozen=True)
class _OptimizationCounts:
    current_review_count: int
    all_review_count: int
    selected_history_review_count: int
    approximate: bool = False


@dataclass
class _ComparisonInput:
    plan: ImmediateStateComparisonPlan

    def release_rows(self) -> None:
        seen: set[int] = set()
        for variant in self.plan.variants:
            identity = id(variant.rows)
            if identity in seen:
                continue
            seen.add(identity)
            variant.rows.clear()


@dataclass(frozen=True)
class _WizardHistoryEntry:
    """Restorable state from immediately before one forward wizard action."""

    step: str
    working_config: dict[str, Any]
    immediate_enabled: bool | None
    curves_enabled: bool | None
    process_mode_decided: bool
    process_result: SetupProcessModeBenchmarkResult | None
    prediction_result: SetupPredictionModeBenchmarkResult | None
    refresh_result: PredictionRefreshSearchResult | None
    curve_result: ProcessManyCurveSpeedTestResult | None
    selected_history_review_count: int | None
    optimization_counts: _OptimizationCounts | None
    model_result: ImmediateStateComparisonResult | None
    generation_result: ImmediateStateComparisonResult | None
    deleted_result: ImmediateStateComparisonResult | None
    matrix_result: ImmediateStateComparisonResult | None
    storage_result: StatePrecisionComparisonResult | None
    interruption_message: str | None
    interruption_retryable: bool


@dataclass
class _WizardSession:
    entry_config: dict[str, Any]
    working_config: dict[str, Any]
    initial_launch: bool = False
    immediate_enabled: bool | None = None
    curves_enabled: bool | None = None
    step: str = "immediate"
    return_step: str | None = None
    process_mode_decided: bool = False
    process_result: SetupProcessModeBenchmarkResult | None = None
    prediction_result: SetupPredictionModeBenchmarkResult | None = None
    refresh_result: PredictionRefreshSearchResult | None = None
    curve_result: ProcessManyCurveSpeedTestResult | None = None
    selected_history_review_count: int | None = None
    optimization_counts: _OptimizationCounts | None = None
    model_result: ImmediateStateComparisonResult | None = None
    generation_result: ImmediateStateComparisonResult | None = None
    deleted_result: ImmediateStateComparisonResult | None = None
    matrix_result: ImmediateStateComparisonResult | None = None
    storage_result: StatePrecisionComparisonResult | None = None
    interruption_message: str | None = None
    interruption_retryable: bool = True
    speed_tests_unavailable_reason: str | None = None
    history: list[_WizardHistoryEntry] = field(default_factory=list)


def _checkpoint_matches_requested_model(
    manager: object,
    *,
    model_id: object,
    model_generation: object,
    state_precision: str = "fp32",
) -> bool:
    """Return whether a durable checkpoint can back this tuning request."""

    return getattr(manager, "state_precision", "fp32") == state_precision and (
        str(getattr(manager, "model_id", "")) == str(model_id)
    ) and (
        normalize_model_generation(getattr(manager, "model_generation", None))
        == normalize_model_generation(model_generation)
    )


class SetupWizardController:
    def __init__(
        self,
        dialog: RWKVConfigDialog,
        *,
        predict_gpu_available: bool,
        process_gpu_available: bool,
        model_ids: Sequence[str] = (),
        model_ids_by_generation: Mapping[str, Sequence[str]] | None = None,
        gpu_by_generation: Mapping[str, tuple[bool, bool]] | None = None,
    ) -> None:
        self.dialog = dialog
        self._mw = mw
        self._machine_gpu = (bool(predict_gpu_available), bool(process_gpu_available))
        # Each generation's own answer, (predict, process); a generation left
        # out has the machine's (v3o goal D12).
        self._gpu_by_generation = {
            str(generation): (bool(predict), bool(process))
            for generation, (predict, process) in (gpu_by_generation or {}).items()
        }
        self._fallback_model_ids = tuple(
            dict.fromkeys(str(model_id) for model_id in model_ids)
        )
        self._model_ids_by_generation = {
            generation: tuple(
                dict.fromkeys(
                    str(model_id)
                    for model_id in (
                        model_ids_by_generation.get(generation, ())
                        if model_ids_by_generation is not None
                        else ()
                    )
                )
            )
            for generation in MODEL_GENERATIONS
        }
        self.session: _WizardSession | None = None
        self._reporter: TimedProgressReporter | None = None
        self._action_name: str | None = None
        self._action_generation = 0
        self._progress_callback: CoalescedProgressCallback | None = None
        self._exit_after_cancel = False
        self._shutting_down = False

    @property
    def active(self) -> bool:
        return self.session is not None

    @property
    def predict_gpu_available(self) -> bool:
        """Whether the generation being set up can predict on this GPU (D12)."""

        return self._generation_gpu()[0]

    @property
    def process_gpu_available(self) -> bool:
        """Whether the generation being set up can build state on this GPU (D12)."""

        return self._generation_gpu()[1]

    def _generation_gpu(self) -> tuple[bool, bool]:
        config = (
            self.session.working_config
            if self.session is not None
            else getattr(self.dialog, "_draft", {})
        )
        return self._gpu_by_generation.get(
            configured_model_generation(config), self._machine_gpu,
        )

    @property
    def running(self) -> bool:
        return self._reporter is not None

    @property
    def model_ids(self) -> tuple[str, ...]:
        config = (
            self.session.working_config
            if self.session is not None
            else getattr(self.dialog, "_draft", {})
        )
        generation = configured_model_generation(config)
        return self._model_ids_for_generation(generation)

    @property
    def generation_model_ids(self) -> dict[str, tuple[str, ...]]:
        """The generations Setup offers, compares and can select."""

        return {
            generation: model_ids
            for generation in MODEL_GENERATIONS
            if (model_ids := self._model_ids_for_generation(generation))
        }

    def _offered_generations_text(self) -> str:
        """The offered generations as running text: "v1 and v2o", "v1, v2o and v3o"."""
        labels = [model_generation_label(g) for g in self.generation_model_ids]
        if len(labels) < 2:
            return "".join(labels)
        return f"{', '.join(labels[:-1])} and {labels[-1]}"

    def _model_ids_for_generation(self, model_generation: object) -> tuple[str, ...]:
        generation = normalize_model_generation(model_generation)
        model_ids = self._model_ids_by_generation.get(generation, ())
        if model_ids:
            return model_ids
        if not any(self._model_ids_by_generation.values()):
            return self._fallback_model_ids
        return ()

    def _default_model_id_for_generation(self, model_generation: object) -> str:
        generation = normalize_model_generation(model_generation)
        model_ids = self._model_ids_for_generation(generation)
        if not model_ids:
            raise ValueError(f"No models are available for {generation}.")
        preferred = default_model_id_for_generation(generation)
        return preferred if preferred in model_ids else model_ids[0]

    def _default_model_id(self) -> str:
        session = self._require_session()
        return self._default_model_id_for_generation(
            configured_model_generation(session.working_config)
        )

    def _select_model_generation(
        self,
        model_generation: object,
        *,
        use_default_model: bool = False,
    ) -> None:
        session = self._require_session()
        generation = normalize_model_generation(model_generation)
        available_models = self._model_ids_for_generation(generation)
        selected_model = str(session.working_config.get(MODEL_CONFIG_KEY) or "")
        session.working_config[MODEL_GENERATION_CONFIG_KEY] = generation
        session.working_config[MODEL_CONFIG_KEY] = (
            self._default_model_id_for_generation(generation)
            if use_default_model or selected_model not in available_models
            else selected_model
        )
        if not model_generation_supports_curves(generation):
            session.curves_enabled = False
            session.working_config = apply_setup_feature_choices(
                session.working_config,
                immediate_enabled=self._effective_immediate_choice(),
                curves_enabled=False,
            )
        self._fit_modes_to_generation()

    def _fit_modes_to_generation(self) -> None:
        """Keep a GPU mode only if the generation now selected can run it here.

        Performance tuning times the recommended generation; the accuracy
        comparison may then select one whose own GPU answer is narrower (v3o
        goal D12). Its mode becomes CPU Fast, as Settings would save it.
        """

        config = self._require_session().working_config
        if (
            predict_many_uses_gpu(config.get(PREDICT_MANY_MODE_CONFIG_KEY))
            and not self.predict_gpu_available
        ):
            config[PREDICT_MANY_MODE_CONFIG_KEY] = PREDICT_MANY_FAST_MODE
        if (
            process_many_uses_gpu(config.get(PROCESS_MANY_MODE_CONFIG_KEY))
            and not self.process_gpu_available
        ):
            config[PROCESS_MANY_MODE_CONFIG_KEY] = PROCESS_MANY_FAST_MODE

    def _recommended_generation(self) -> str:
        """What new installations start on, when bundled; otherwise v1.

        Setup uses it for Immediate predictions, times it, and prefers it when an
        accuracy comparison ends in a tie.
        """
        generations = self.generation_model_ids
        if FRESH_INSTALL_MODEL_GENERATION in generations:
            return FRESH_INSTALL_MODEL_GENERATION
        if V1_MODEL_GENERATION in generations:
            return V1_MODEL_GENERATION
        if not generations:
            raise ValueError("No RWKV generations are available.")
        return next(iter(generations))

    def _apply_generation_measurement(
        self,
        measurement: ImmediateStateComparisonMeasurement,
    ) -> None:
        session = self._require_session()
        generation = normalize_model_generation(measurement.model_generation)
        session.working_config[MODEL_GENERATION_CONFIG_KEY] = generation
        session.working_config[MODEL_CONFIG_KEY] = str(measurement.model_id)
        if not model_generation_supports_curves(generation):
            session.curves_enabled = False
        session.working_config = apply_setup_feature_choices(
            session.working_config,
            immediate_enabled=self._effective_immediate_choice(),
            curves_enabled=self._effective_curve_choice(),
        )
        self._fit_modes_to_generation()

    def _effective_immediate_choice(self) -> bool:
        session = self._require_session()
        if session.immediate_enabled is not None:
            return bool(session.immediate_enabled)
        return rwkv_immediate_enabled(session.working_config)

    def _effective_curve_choice(self) -> bool:
        session = self._require_session()
        if session.curves_enabled is not None:
            return bool(session.curves_enabled)
        return calculate_forgetting_curves(session.working_config)

    def handle(self, event: str, value: object | None = None) -> None:
        event = str(event).strip().lower()
        if event == "open":
            self.open(initial_launch=str(value or "").strip().lower() == "initial")
            return
        if self.session is None:
            raise ValueError("The RWKV Setup Wizard is not open.")
        if self.running and event not in {"cancel-run", "exit"}:
            return
        if event == "back":
            self._go_back()
            return
        if event.startswith("choose-generation-"):
            generation = event.removeprefix("choose-generation-")
            if generation not in self.generation_model_ids:
                raise ValueError("That RWKV generation is unavailable.")
            self._select_model_generation(generation, use_default_model=True)
            self._show_summary()
            return

        handlers = {
            "initial-start": self._show_immediate_question,
            "initial-build": lambda: self._finish_initial_window(build_state=True),
            "initial-done": lambda: self._finish_initial_window(build_state=False),
            "immediate-yes": lambda: self._choose_immediate(True),
            "immediate-no": lambda: self._choose_immediate(False),
            "run-performance": lambda: self._run_performance(include_predictions=True),
            "continue-performance": self._show_curve_question,
            "skip-performance": self._skip_performance,
            "curves-yes": lambda: self._choose_curves(True),
            "curves-no": lambda: self._choose_curves(False),
            "run-process-performance": lambda: self._run_performance(include_predictions=False),
            "continue-process-performance": self._after_process_performance,
            "skip-process-performance": self._skip_process_performance,
            "run-curve-test": self._run_curve_test,
            "disable-curves-after-test": lambda: self._finish_curve_test(False),
            "keep-curves-after-test": lambda: self._finish_curve_test(True),
            "skip-curve-test": self._skip_curve_test,
            "optimize-deleted-only": self._show_deleted_test_intro,
            "optimize-models-only": self._show_model_test_intro,
            "optimize-generations-only": self._show_generation_test_intro,
            "optimize-storage-only": self._show_storage_test_intro,
            "optimize-all": self._show_matrix_test_intro,
            "optimize-no": self._show_summary,
            "run-model-test": self._run_model_test,
            "continue-model-test": self._show_summary,
            "skip-model-test": self._skip_model_test,
            "run-generation-test": self._run_generation_test,
            "continue-generation-test": self._show_summary,
            "skip-generation-test": self._skip_generation_test,
            "run-deleted-test": self._run_deleted_test,
            "continue-deleted-test": self._show_summary,
            "show-summary": self._show_summary,
            "skip-deleted-test": self._skip_deleted_test,
            "run-matrix-test": self._run_matrix_test,
            "continue-matrix-test": self._show_summary,
            "skip-matrix-test": self._skip_matrix_test,
            "run-storage-test": self._run_storage_test,
            "skip-storage-test": self._show_summary,
            "use-storage-fp16": lambda: self._choose_storage_precision(True),
            "use-storage-fp32": lambda: self._choose_storage_precision(False),
            "retry": self._retry_current_action,
            "skip-current": self._skip_current_action,
            "cancel-run": self.cancel_running,
            "exit": self.request_exit,
            "exit-keep": self._keep_and_exit,
            "exit-discard": self._discard_and_exit,
            "exit-resume": self._resume_from_exit,
            "finish": self._finish,
        }
        handler = handlers.get(event)
        if handler is None:
            raise ValueError(f"Unknown RWKV Setup Wizard action: {event!r}.")
        history_entry = (
            self._remember_current_step()
            if event not in _SETUP_HISTORY_EXCLUDED_EVENTS
            else None
        )
        starting_step = self.session.step
        try:
            handler()
        except Exception:
            self._discard_history_entry(history_entry)
            raise
        if (
            history_entry is not None
            and self.session is not None
            and not self.running
            and self.session.step == starting_step
        ):
            # A disabled/no-op action may simply rerender its current page. It
            # must not manufacture a duplicate Back destination.
            self._discard_history_entry(history_entry)

    def open(self, *, initial_launch: bool = False) -> None:
        if self.session is not None:
            if initial_launch:
                self.session.initial_launch = True
            self._render_current_step()
            return
        entry = deepcopy(self.dialog._draft)
        self.session = _WizardSession(
            entry_config=entry,
            working_config=deepcopy(entry),
            initial_launch=bool(initial_launch),
            step="welcome" if initial_launch else "immediate",
        )
        self.dialog._set_setup_active(True)
        if initial_launch:
            self._show_initial_welcome()
        else:
            self._show_immediate_question()

    def request_exit(self) -> None:
        if self.session is None:
            return
        if self.running:
            self._exit_after_cancel = True
            self.cancel_running(label="Cancelling before exiting setup…")
            return
        if self.session.step.startswith("initial-complete"):
            self._finish_initial_window(build_state=False)
            return
        if self.session.step == "exit":
            self._render_exit_review()
            return
        if self.session.history and self.session.history[-1].step == self.session.step:
            # Cancelling an in-flight action in order to exit leaves the
            # action's intro as both the current page and the latest history
            # entry. Remove that duplicate so Continue Setup followed by Back
            # advances to the genuinely preceding page in one click.
            self.session.history.pop()
        self.session.return_step = self.session.return_step or self.session.step
        self.session.step = "exit"
        self._render_exit_review()

    def cancel_running(self, *, label: str = "Cancelling after the current operation…") -> None:
        reporter = self._reporter
        if reporter is None:
            return
        reporter.cancel()
        if self._progress_callback is not None:
            self._progress_callback.close()
        self._eval_progress(0, 0, label, None)

    def shutdown(self) -> None:
        self._shutting_down = True
        if self._reporter is not None:
            self._reporter.cancel()
        if self._progress_callback is not None:
            self._progress_callback.close()
        self.session = None

    def _remember_current_step(self) -> _WizardHistoryEntry:
        session = self._require_session()
        entry = _WizardHistoryEntry(
            step=session.step,
            working_config=deepcopy(session.working_config),
            immediate_enabled=session.immediate_enabled,
            curves_enabled=session.curves_enabled,
            process_mode_decided=session.process_mode_decided,
            process_result=session.process_result,
            prediction_result=session.prediction_result,
            refresh_result=session.refresh_result,
            curve_result=session.curve_result,
            selected_history_review_count=session.selected_history_review_count,
            optimization_counts=session.optimization_counts,
            model_result=session.model_result,
            generation_result=session.generation_result,
            deleted_result=session.deleted_result,
            matrix_result=session.matrix_result,
            storage_result=session.storage_result,
            interruption_message=session.interruption_message,
            interruption_retryable=session.interruption_retryable,
        )
        session.history.append(entry)
        return entry

    def _discard_history_entry(self, entry: _WizardHistoryEntry | None) -> None:
        if entry is None or self.session is None:
            return
        if self.session.history and self.session.history[-1] is entry:
            self.session.history.pop()

    def _go_back(self) -> None:
        session = self._require_session()
        if (
            self.running
            or not session.history
            or session.step == "exit"
            or session.step.startswith("initial-complete")
        ):
            return
        previous = session.history.pop()
        session.step = previous.step
        session.working_config = deepcopy(previous.working_config)
        session.immediate_enabled = previous.immediate_enabled
        session.curves_enabled = previous.curves_enabled
        session.process_mode_decided = previous.process_mode_decided
        session.process_result = previous.process_result
        session.prediction_result = previous.prediction_result
        session.refresh_result = previous.refresh_result
        session.curve_result = previous.curve_result
        session.selected_history_review_count = previous.selected_history_review_count
        session.optimization_counts = previous.optimization_counts
        session.model_result = previous.model_result
        session.generation_result = previous.generation_result
        session.deleted_result = previous.deleted_result
        session.matrix_result = previous.matrix_result
        session.storage_result = previous.storage_result
        session.interruption_message = previous.interruption_message
        session.interruption_retryable = previous.interruption_retryable
        session.return_step = None
        self._render_current_step()

    def _back_is_available(self) -> bool:
        session = self.session
        return bool(
            session is not None
            and session.history
            and not self.running
            and session.step != "exit"
            and not session.step.startswith("initial-complete")
        )

    # ------------------------------------------------------------------
    # Questions and step transitions

    def _show_initial_welcome(self) -> None:
        session = self._require_session()
        session.step = "welcome"
        glossary = GlossaryRenderer("setup-initial-welcome")
        body = (
            '<div class="setup-callout"><strong>Why this opened</strong><br>'
            "This is the first time RWKV4Anki has opened with this Anki profile, "
            "so Guided Setup is being offered once after installation.</div>"
            f'<p class="setup-copy">{glossary.render("The wizard explains RWKV Immediate and RWKV Forgetting Curve, runs short speed tests with your collection, and recommends settings for this computer.")}</p>'
            f'<p class="setup-copy">{glossary.render("The tests use RWKV state built from your review history. They do not change cards. You will review proposed settings before saving them.")}</p>'
            + self._generation_retention_notice()
            + '<p class="setup-help-hint">Hover or focus a dotted term for a quick explanation.</p>'
            '<p class="setup-copy">If you close setup, it will not open automatically '
            "again for this profile. You can always rerun it from "
            "<strong>RWKV → Settings → General → Guided Setup</strong>.</p>"
        )
        self._show(
            "Welcome",
            "Set up RWKV4Anki",
            body,
            self._buttons(
                ("Not Now", "exit", "secondary"),
                ("Start Guided Setup", "initial-start", "primary"),
            ),
        )

    def _show_immediate_question(self) -> None:
        session = self._require_session()
        session.step = "immediate"
        glossary = GlossaryRenderer("setup-immediate")
        gpu_note = (
            "Setup can compare CPU Fast with the available GPU modes, then choose how "
            "many cards RWKV can check in about 100 ms between reviews."
            if self.predict_gpu_available or self.process_gpu_available
            else "Setup will measure CPU Fast and choose how many cards RWKV can check "
            "in about 100 ms between reviews."
        )
        body = (
            f'<p class="setup-copy"><strong>{glossary.render("RWKV Immediate")}</strong>'
            f"{glossary.render(' estimates the chance that you would remember a card if Anki showed it now. In benchmark tests, it has been this add-on’s most accurate way to choose what you study next.')}</p>"
            f'<p class="setup-copy">{glossary.render("Live Session updates RWKV state after every answer, estimates recall for a group of available cards just before the next review, and uses each card’s retrievability to choose what to show. Card Info can display the same estimate.")}</p>'
            '<p class="setup-help-hint">Hover or focus a dotted term for a quick explanation.</p>'
            f'<div class="setup-callout">{glossary.render(gpu_note)}</div>'
            + self._choice_grid(
                (
                    (
                        "No, not right now",
                        "Hide Immediate evaluation, retrievability reports, filtered decks, Live Session, and Card Info fields, then continue to the Forgetting Curve choice.",
                        "immediate-no",
                    ),
                    (
                        "Yes, enable RWKV Immediate",
                        "Show all Immediate tools, turn on Live Session and Immediate Card Info, then tune performance.",
                        "immediate-yes",
                    ),
                ),
                initial_focus_event="immediate-yes",
            )
        )
        self._show("Step 1 of 4", "RWKV Immediate", body)

    def _choose_immediate(self, enabled: bool) -> None:
        session = self._require_session()
        session.immediate_enabled = bool(enabled)
        if enabled:
            # Immediate-only setup starts on the recommended generation; the accuracy
            # comparison can select another.
            session.curves_enabled = None
            self._select_model_generation(
                self._recommended_generation(),
                use_default_model=True,
            )
            session.working_config = apply_setup_feature_choices(
                session.working_config,
                immediate_enabled=True,
                curves_enabled=False,
            )
            self._show_performance_intro(include_predictions=True)
        else:
            session.working_config = apply_setup_immediate_choice(
                session.working_config,
                immediate_enabled=False,
            )
            self._show_curve_question()

    def _show_performance_intro(self, *, include_predictions: bool) -> None:
        session = self._require_session()
        session.step = "performance" if include_predictions else "process-performance"
        glossary = GlossaryRenderer(
            "setup-immediate-performance" if include_predictions else "setup-curve-performance"
        )
        if include_predictions:
            title = "Tune Immediate performance"
            if self.predict_gpu_available and self.process_gpu_available:
                mode_purpose = (
                    "Setup will compare CPU Fast and GPU for State Building, and CPU Fast "
                    "and GPU (Full FP16) for Live Session predictions, then use the fastest "
                    "successful mode for each job. "
                )
            elif self.process_gpu_available:
                mode_purpose = (
                    "For State Building, Setup will compare CPU Fast and GPU and use the "
                    "fastest successful mode. Live Session predictions will use CPU Fast. "
                )
            elif self.predict_gpu_available:
                mode_purpose = (
                    "For Live Session predictions, Setup will compare CPU Fast and "
                    "GPU (Full FP16) and use the fastest successful mode. "
                    "State Building will use CPU Fast. "
                )
            else:
                mode_purpose = (
                    "CPU Fast is the only available mode for both jobs, so this test "
                    "calibrates performance rather than choosing between modes. "
                )
            default_label = model_generation_label(
                self._require_session().working_config.get(MODEL_GENERATION_CONFIG_KEY)
            )
            text = glossary.render(
                f"Setup will use RWKV {default_label} by default and measure CPU Fast for two jobs: "
                "State Building with a sample "
                "of up to 10,000 reviews, and a between-review Live Session update "
                "using up to 1,000 reviewed cards. "
                + mode_purpose
                + "Successful State Building results are saved to improve future "
                "build-time estimates."
            )
            detail = glossary.render(
                "Setup will also try several card counts and choose one that takes roughly "
                "100 ms between reviews. This determines how many cards Live Session "
                "checks after each answer. Each measurement includes a representative "
                "answer and prediction refresh; Live Session setup and its initial full "
                "prediction are not included."
            )
            action = "run-performance"
        else:
            title = "Choose a State Building mode"
            text = glossary.render(
                "Your computer can use its GPU for State Building. Setup will process "
                "up to 10,000 reviews once with CPU Fast and once with GPU, then select "
                "the faster successful mode."
            )
            detail = glossary.render(
                "Because you enabled RWKV Forgetting Curve, both runs calculate "
                "forgetting curves so this comparison matches your state builds."
            )
            action = "run-process-performance"
        body = (
            f'<p class="setup-copy">{text}</p>'
            f'<p class="setup-copy">{detail}</p>'
            f'<p class="setup-copy">Card/note state storage: <strong>{state_precision(session.working_config).upper()}</strong>. '
            'Setup preserves this Advanced setting; storage precision is separate from GPU prediction math.</p>'
            f'<div class="setup-callout warning">{glossary.render("The test uses temporary RWKV state. It does not change your cards or save a checkpoint. If no usable checkpoint exists yet, preparing the test may take about as long as processing the collection once.")}</div>'
        )
        self._show(
            "Performance check",
            title,
            body,
            (
                self._buttons(
                    ("Exit Setup", "exit", "secondary"),
                    ("Start Speed Test", action, "primary"),
                    (
                        "Use Recommended Defaults",
                        ("skip-performance" if include_predictions else "skip-process-performance"),
                        "primary",
                    ),
                )
                if session.speed_tests_unavailable_reason
                else self._buttons(
                    ("Exit Setup", "exit", "secondary"),
                    ("Start Speed Test", action, "primary"),
                )
            ),
        )

    def _show_curve_question(self) -> None:
        session = self._require_session()
        session.step = "curves"
        glossary = GlossaryRenderer("setup-forgetting-curve")
        selected_process = str(
            session.working_config.get(PROCESS_MANY_MODE_CONFIG_KEY, PROCESS_MANY_FAST_MODE)
        )
        cpu_note = (
            '<div class="setup-callout">'
            + glossary.render(
                "Because CPU Fast was selected, the next step can measure how much "
                "forgetting-curve calculation affects State Building speed."
            )
            + "</div>"
            if selected_process != "gpu" and session.process_result is not None
            else ""
        )
        body = (
            f'<p class="setup-copy"><strong>{glossary.render("RWKV Forgetting Curve")}</strong>'
            f"{glossary.render(' estimates how a card’s retrievability is expected to change as time passes after an answer. It adds stability, suggested interval, and graph details to Card Info.')}</p>"
            f'<p class="setup-copy">{glossary.render("On benchmark data, it has outperformed known FSRS versions at both short and long intervals.")}</p>'
            '<div class="setup-callout warning"><strong>Generation tradeoff:</strong> '
            'enabling forgetting curves locks this setup to RWKV v1. For Immediate '
            f'predictions, compare {html.escape(self._offered_generations_text())} using '
            'your review history.</div>'
            '<div class="setup-callout warning">This feature has received less add-on '
            "testing than RWKV Immediate and can sometimes produce surprising results.</div>"
            + cpu_note
            + self._choice_grid(
                (
                    (
                        "Yes, calculate forgetting curves",
                        "Use RWKV v1, turn on curve calculation, and enable all curve-related Card Info fields.",
                        "curves-yes",
                    ),
                    (
                        "No, turn forgetting curves off",
                        "Skip curve calculation and hide curve-dependent features.",
                        "curves-no",
                    ),
                ),
                initial_focus_event="curves-no",
            )
        )
        self._show("Step 2 of 4", "RWKV Forgetting Curve", body)

    def _choose_curves(self, enabled: bool) -> None:
        session = self._require_session()
        session.curves_enabled = bool(enabled)
        if session.curves_enabled:
            self._select_model_generation(V1_MODEL_GENERATION)
        elif session.immediate_enabled:
            self._select_model_generation(
                self._recommended_generation(),
                use_default_model=True,
            )
        session.working_config = apply_setup_feature_choices(
            session.working_config,
            immediate_enabled=bool(session.immediate_enabled),
            curves_enabled=bool(session.curves_enabled),
        )
        if not session.immediate_enabled and not session.curves_enabled:
            self._show_neither_selected()
            return
        if session.curves_enabled and not session.process_mode_decided:
            if self.process_gpu_available:
                self._show_performance_intro(include_predictions=False)
            else:
                # There is no hardware choice to benchmark. CPU Fast is the safe
                # setup default; continue to the curve-cost explanation directly.
                self._skip_process_performance()
            return
        self._after_process_performance()

    def _after_process_performance(self) -> None:
        session = self._require_session()
        if session.curves_enabled and self._selected_process_mode() != "gpu":
            self._show_curve_test_intro()
            return
        self._prepare_optimization_estimate()

    def _show_neither_selected(self) -> None:
        session = self._require_session()
        session.step = "neither"
        glossary = GlossaryRenderer("setup-no-features")
        body = (
            f'<div class="setup-callout">{glossary.render("RWKV Immediate, Live Session, RWKV Card Info, RWKV Forgetting Curve, and curve-dependent experimental features will all be turned off.")}</div>'
            '<p class="setup-copy">Nothing else needs to be measured. You can review '
            "these proposed changes before applying them, and run Guided Setup again "
            "whenever you are ready to use RWKV.</p>"
        )
        self._show(
            "Setup paused",
            "RWKV features are disabled",
            body,
            self._buttons(
                ("Exit Setup", "exit", "secondary"),
                ("Review Settings", "show-summary", "primary"),
            ),
        )

    def _show_curve_test_intro(self) -> None:
        session = self._require_session()
        session.step = "curve-test"
        glossary = GlossaryRenderer("setup-curve-speed")
        body = (
            f'<p class="setup-copy">{glossary.render("On a CPU, calculating forgetting curves can slow State Building. This quick test processes up to 3,000 reviews once with curves and once without them in CPU Fast mode.")}</p>'
            '<p class="setup-copy">The test will not change any cards. After seeing the '
            "result, you can keep forgetting curves enabled or turn them off.</p>"
        )
        self._show(
            "Curve performance",
            "Measure curve calculation cost",
            body,
            (
                self._buttons(
                    ("Run Quick Speed Test", "run-curve-test", "primary"),
                    ("Skip Test", "skip-curve-test", "primary"),
                )
                if session.speed_tests_unavailable_reason
                else self._buttons(
                    ("Skip Test", "skip-curve-test", "secondary"),
                    ("Run Quick Speed Test", "run-curve-test", "primary"),
                )
            ),
        )

    # ------------------------------------------------------------------
    # Hardware and prediction performance

    def _run_performance(self, *, include_predictions: bool) -> None:
        session = self._require_session()
        if session.speed_tests_unavailable_reason:
            self._show_performance_intro(include_predictions=include_predictions)
            return
        if self._rwkv_busy():
            self._render_inline_error(
                "Stop the active RWKV operation, Browser load, Live Session, or checkpoint write before running setup tests.",
                retry_action=("performance" if include_predictions else "process-performance"),
            )
            return

        manager, store = self._manager_and_store()
        model_id = configured_runtime_model_id(session.working_config)
        model_generation = configured_model_generation(session.working_config)
        return_curves = bool(
            not include_predictions
            and session.curves_enabled
            and calculate_forgetting_curves(session.working_config)
        )

        def collect(col, progress, _previous):
            progress.update(0, 1, "Reading review history and current cards")
            review_load = load_review_data_for_checkpoint(
                col,
                store,
                manager,
                progress,
                allow_incremental=True,
                model_generation=model_generation,
            )
            all_card_ids = sorted(int(card_id) for card_id in find_cards(col, ""))
            eligible_ids = predictable_state_backed_card_ids(
                all_card_ids,
                review_load.review_data,
            )
            selected_ids = eligible_ids[:_MAX_TUNED_PREDICTION_CARDS]
            target_timestamp = millisecond_aligned_timestamp_seconds(
                max(
                    time.time(),
                    float(latest_collection_review_timestamp_seconds(col) or 0.0),
                )
            )
            prediction_rows = (
                prediction_rows_for_card_ids(
                    selected_ids,
                    review_load.review_data,
                    target_timestamp_seconds=target_timestamp,
                )
                if include_predictions
                else []
            )
            progress.update(1, 1, "Review history ready")
            return _PerformanceInput(
                review_load=review_load,
                process_rows=review_load.review_data.rows,
                prediction_rows=tuple(prediction_rows),
                eligible_card_ids=tuple(selected_ids),
                eligible_card_count=len(eligible_ids),
                collection_card_count=len(all_card_ids),
                target_timestamp_seconds=target_timestamp,
            )

        def benchmark(_col, progress, previous):
            input_data: _PerformanceInput = previous
            process_rows = input_data.process_rows[:SETUP_PROCESS_REVIEW_LIMIT]
            input_context = self._input_context_for_review_data(
                getattr(input_data.review_load, "review_data", None),
            )
            slot = manager.reserve_runtime_slot(progress)
            try:
                process_result = run_process_mode_benchmark(
                    process_rows,
                    gpu_available=self.process_gpu_available,
                    run_once=lambda mode, rows, *, return_curves: (
                        benchmark_process_many_rows(
                            rows,
                            model_id=model_id,
                            model_generation=model_generation,
                            state_precision=state_precision(session.working_config),
                            mode=mode,
                            return_curves=return_curves,
                            warm_gpu_before_timing=True,
                            input_context=input_context,
                        )
                    ),
                    progress=progress,
                    return_curves=return_curves,
                )
                # This disposable estimate cache must never turn a successful
                # setup benchmark into a user-visible failure. Store every
                # successful mode under the exact workload that was measured so
                # "Build State Now" can immediately use the selected rate.
                with suppress(OSError, TypeError, ValueError):
                    cache_setup_process_mode_benchmark(
                        process_many_speed_cache_path(store.cache_dir),
                        process_result,
                        model_id=model_id,
                        return_curves=return_curves,
                        state_precision=state_precision(session.working_config),
                    )
            finally:
                slot.close()
            if not include_predictions or not input_data.prediction_rows:
                return _PerformanceResult(
                    process_result,
                    None,
                    None,
                    available_review_count=len(input_data.process_rows),
                )
            prediction_result, refresh_result = self._benchmark_predictions(
                input_data,
                progress=progress,
                manager=manager,
                model_id=model_id,
                process_many_mode=process_result.selected_mode,
            )
            return _PerformanceResult(
                process=process_result,
                prediction=prediction_result,
                refresh_search=refresh_result,
                available_review_count=len(input_data.process_rows),
            )

        self._start_action(
            "performance" if include_predictions else "process-performance",
            title="Testing RWKV performance",
            stages=[
                ProgressStage(collect, uses_collection=True),
                ProgressStage(benchmark, uses_collection=False),
            ],
            on_success=lambda result: self._performance_succeeded(
                result,
                include_predictions=include_predictions,
            ),
        )

    def _benchmark_predictions(
        self,
        input_data: _PerformanceInput,
        *,
        progress,
        manager,
        model_id: str,
        process_many_mode: str,
    ) -> tuple[SetupPredictionModeBenchmarkResult, PredictionRefreshSearchResult]:
        lease = None
        runtime = None
        slot = None
        input_context = self._input_context_for_review_data(
            getattr(input_data.review_load, "review_data", None),
        )
        try:
            if speed_test_checkpoint_is_usable(manager) and _checkpoint_matches_requested_model(
                manager,
                model_id=model_id,
                model_generation=configured_model_generation(
                    self._require_session().working_config
                ),
                state_precision=state_precision(self._require_session().working_config),
            ):
                _readiness, lease = open_checkpoint_runtime_from_load(
                    manager,
                    input_data.review_load,
                    progress,
                    scope_cards=checkpoint_scope_cards_for_card_ids(
                        input_data.eligible_card_ids,
                        input_data.review_load.review_data,
                    ),
                    # CPU Fast is unaffected by GPU arithmetic. Both candidates
                    # share identical state with Full FP16 selected for GPU.
                    gpu_prediction_math=prediction_mode_math(self._default_prediction_mode()),
                )

                def open_session(rows, mode, _batch_size, refresh_limit):
                    return open_live_prediction_benchmark_session(
                        lease,
                        rows,
                        mode=mode,
                        batch_size=predict_many_batch_size(
                            self._require_session().working_config,
                            str(mode),
                        ),
                        refresh_limit=refresh_limit,
                        target_timestamp_seconds=input_data.target_timestamp_seconds,
                        input_context=input_context,
                    )

            else:
                slot = manager.reserve_runtime_slot(progress)
                progress.update(0, 1, "Preparing temporary data for prediction tuning")
                runtime = new_rwkvp_runtime(
                    model_id=str(model_id),
                    model_generation=configured_model_generation(
                        self._require_session().working_config
                    ),
                    process_many_mode=process_many_mode,
                    state_precision=state_precision(self._require_session().working_config),
                    gpu_prediction_math=prediction_mode_math(self._default_prediction_mode()),
                )
                if isinstance(input_context, V2oInputContext):
                    # A v2o runtime starts from a whole-collection replay (D18):
                    # RWKV-SRS refuses incremental processing on an empty one.
                    rebuild_v2o_with_fallback(
                        runtime,
                        input_data.process_rows,
                        input_context,
                        use_gpu=process_many_uses_gpu(process_many_mode),
                    )
                else:
                    use_gpu = _begin_bulk_gpu_process(
                        runtime,
                        process_many_mode=process_many_mode,
                        row_count=len(input_data.process_rows),
                    )
                    try:
                        process_history_state_only(
                            input_data.process_rows,
                            process=lambda chunk: _runtime_process_many(
                                runtime,
                                list(chunk),
                                return_curves=False,
                                use_gpu=use_gpu,
                                input_context=input_context,
                            ),
                            progress=progress,
                            label="Preparing temporary prediction data",
                        )
                    finally:
                        if use_gpu:
                            _finish_bulk_gpu_process(runtime)

                def open_session(rows, mode, _batch_size, refresh_limit):
                    return open_live_prediction_benchmark_session(
                        runtime,
                        rows,
                        mode=mode,
                        batch_size=predict_many_batch_size(
                            self._require_session().working_config,
                            str(mode),
                        ),
                        refresh_limit=refresh_limit,
                        target_timestamp_seconds=input_data.target_timestamp_seconds,
                        input_context=input_context,
                    )

            prediction_result = run_prediction_mode_benchmark(
                input_data.prediction_rows,
                eligible_card_count=min(
                    input_data.eligible_card_count,
                    len(input_data.prediction_rows),
                ),
                gpu_available=self.predict_gpu_available,
                open_session=open_session,
                progress=progress,
            )
            selected_measurement = prediction_result.measurement(prediction_result.selected_mode)
            seeded = (
                {prediction_result.card_count: float(selected_measurement.average_seconds)}
                if selected_measurement.average_seconds is not None
                else None
            )
            refresh_result = search_prediction_refresh_count(
                input_data.prediction_rows,
                eligible_card_count=min(
                    input_data.eligible_card_count,
                    len(input_data.prediction_rows),
                ),
                mode=prediction_result.selected_mode,
                open_session=open_session,
                progress=progress,
                seeded_durations=seeded,
            )
            return prediction_result, refresh_result
        finally:
            if lease is not None:
                lease.close()
            if runtime is not None:
                release_runtime_resources(runtime)
            if slot is not None:
                slot.close()

    def _performance_succeeded(
        self,
        result: _PerformanceResult,
        *,
        include_predictions: bool,
    ) -> None:
        session = self._require_session()
        session.process_result = result.process
        session.process_mode_decided = True
        available_review_count = max(0, int(result.available_review_count))
        session.selected_history_review_count = available_review_count or None
        session.working_config[PROCESS_MANY_MODE_CONFIG_KEY] = result.process.selected_mode
        if include_predictions:
            # A rerun replaces the complete performance decision. Do not let a
            # cancelled/partial rerun retain measurements from an older run.
            session.prediction_result = result.prediction
            session.refresh_result = result.refresh_search
        if session.prediction_result is not None:
            session.working_config[PREDICT_MANY_MODE_CONFIG_KEY] = (
                session.prediction_result.selected_mode
            )
        if session.refresh_result is not None:
            session.working_config[LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY] = (
                session.refresh_result.selected_card_count
            )
        elif include_predictions:
            defaults = default_addon_config()
            session.working_config[PREDICT_MANY_MODE_CONFIG_KEY] = self._default_prediction_mode()
            session.working_config[LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY] = int(
                defaults[LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY]
            )
        session.step = "performance-result" if include_predictions else "process-result"
        body = self._render_performance_result(result, include_predictions=include_predictions)
        next_event = (
            "continue-performance" if include_predictions else "continue-process-performance"
        )
        self._show(
            "Performance result",
            "Performance settings selected",
            body,
            self._buttons(
                (
                    "Run Again",
                    "run-performance" if include_predictions else "run-process-performance",
                    "secondary",
                ),
                ("Continue", next_event, "primary"),
            ),
        )

    def _skip_performance(self) -> None:
        session = self._require_session()
        defaults = default_addon_config()
        session.process_mode_decided = True
        session.process_result = None
        session.prediction_result = None
        session.refresh_result = None
        session.selected_history_review_count = None
        session.working_config[PROCESS_MANY_MODE_CONFIG_KEY] = PROCESS_MANY_FAST_MODE
        session.working_config[PREDICT_MANY_MODE_CONFIG_KEY] = self._default_prediction_mode()
        session.working_config[LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY] = int(
            defaults[LIVE_REVIEW_PREDICTION_REFRESH_LIMIT_CONFIG_KEY]
        )
        self._show_curve_question()

    def _skip_process_performance(self) -> None:
        session = self._require_session()
        session.process_mode_decided = True
        session.process_result = None
        session.selected_history_review_count = None
        session.working_config[PROCESS_MANY_MODE_CONFIG_KEY] = PROCESS_MANY_FAST_MODE
        self._after_process_performance()

    def _default_prediction_mode(self) -> str:
        return DEFAULT_PREDICTION_MODE if self.predict_gpu_available else PREDICT_MANY_FAST_MODE

    # ------------------------------------------------------------------
    # Curves and optional accuracy comparisons

    def _run_curve_test(self) -> None:
        session = self._require_session()
        if not model_generation_supports_curves(
            session.working_config.get(MODEL_GENERATION_CONFIG_KEY)
        ):
            self._choose_curves(False)
            return
        if session.speed_tests_unavailable_reason:
            self._show_curve_test_intro()
            return
        if self._rwkv_busy():
            self._render_inline_error(
                "Stop the active RWKV operation before testing curve calculation.",
                retry_action="curve-test",
            )
            return
        manager, store = self._manager_and_store()
        model_id = configured_runtime_model_id(session.working_config)
        model_generation = configured_model_generation(session.working_config)

        def collect(col, progress, _previous):
            progress.update(0, 1, "Preparing 3,000 reviews")
            review_load = load_review_data_for_checkpoint(
                col,
                store,
                manager,
                progress,
                allow_incremental=True,
            )
            rows = tuple(capped_curve_speed_test_rows(review_load.review_data.rows)[:3000])
            progress.update(1, 1, "Curve speed-test rows ready")
            return (
                rows,
                len(review_load.review_data.rows),
                self._input_context_for_review_data(review_load.review_data),
            )

        def benchmark(_col, progress, previous):
            rows, available_count, input_context = previous
            slot = manager.reserve_runtime_slot(progress)
            try:
                return run_process_many_curve_speed_test(
                    review_count=len(rows),
                    available_review_count=available_count,
                    model_id=model_id,
                    mode=PROCESS_MANY_FAST_MODE,
                    run_once=lambda curves: benchmark_process_many_rows(
                        rows,
                        model_id=model_id,
                        model_generation=model_generation,
                        state_precision=state_precision(session.working_config),
                        mode=PROCESS_MANY_FAST_MODE,
                        return_curves=curves,
                        input_context=input_context,
                    ),
                    progress=progress,
                    repetitions=1,
                )
            finally:
                slot.close()

        self._start_action(
            "curve-test",
            title="Testing curve calculation",
            stages=[
                ProgressStage(collect, uses_collection=True),
                ProgressStage(benchmark, uses_collection=False),
            ],
            on_success=self._curve_test_succeeded,
        )

    def _curve_test_succeeded(self, result: ProcessManyCurveSpeedTestResult) -> None:
        session = self._require_session()
        session.curve_result = result
        available_review_count = max(0, int(result.available_review_count))
        session.selected_history_review_count = available_review_count or None
        session.step = "curve-result"
        glossary = GlossaryRenderer("setup-curve-speed-result")
        with_curves = result.measurement(True)
        without_curves = result.measurement(False)
        gain = lower_is_better_improvement_percent(
            with_curves.average_seconds,
            without_curves.average_seconds,
        )
        direction = (
            f"{abs(gain):.1f}% faster"
            if gain is not None and gain >= 0
            else f"{abs(gain or 0):.1f}% slower"
        )
        body = (
            SetupContent.results((
                self._result_row(
                    "Forgetting curves on",
                    self._format_duration(with_curves.average_seconds),
                    f"{with_curves.reviews_per_minute:,.0f} reviews/minute",
                ),
                self._result_row(
                    "Forgetting curves off",
                    self._format_duration(without_curves.average_seconds),
                    f"{without_curves.reviews_per_minute:,.0f} reviews/minute",
                ),
            ))
            + f'<div class="setup-callout">{glossary.render("On this sample, turning forgetting curves off was")} <strong>{html.escape(direction)}</strong>. '
            "Your feature choice has not changed.</div>"
            '<p class="setup-copy">Choose whether to keep forgetting curves enabled '
            "before continuing.</p>"
        )
        self._show(
            "Curve performance",
            "Curve calculation measured",
            body,
            self._buttons(
                ("Run Again", "run-curve-test", "secondary"),
                ("Disable Forgetting Curves", "disable-curves-after-test", "secondary"),
                ("Keep Forgetting Curves Enabled", "keep-curves-after-test", "primary"),
            ),
        )

    def _finish_curve_test(self, curves_enabled: bool) -> None:
        session = self._require_session()
        session.curves_enabled = bool(curves_enabled)
        if session.curves_enabled:
            self._select_model_generation(V1_MODEL_GENERATION)
        elif session.immediate_enabled:
            self._select_model_generation(
                self._recommended_generation(),
                use_default_model=True,
            )
        session.working_config = apply_setup_feature_choices(
            session.working_config,
            immediate_enabled=bool(session.immediate_enabled),
            curves_enabled=bool(session.curves_enabled),
        )
        if not session.immediate_enabled and not session.curves_enabled:
            self._show_neither_selected()
            return
        self._prepare_optimization_estimate()

    def _skip_curve_test(self) -> None:
        self._prepare_optimization_estimate()

    def _prepare_optimization_estimate(self) -> None:
        session = self._require_session()
        if not session.immediate_enabled and not session.curves_enabled:
            self._show_summary()
            return
        measured_count = session.selected_history_review_count
        counts = (
            _OptimizationCounts(
                current_review_count=measured_count,
                all_review_count=measured_count,
                selected_history_review_count=measured_count,
                approximate=True,
            )
            if measured_count is not None
            else None
        )
        self._show_optimization_choices(counts)

    def _show_optimization_choices(self, counts: _OptimizationCounts | None) -> None:
        session = self._require_session()
        session.optimization_counts = counts
        rate = self._selected_process_reviews_per_minute()
        generation_model_ids = self.generation_model_ids
        generation_count = len(generation_model_ids)
        all_generation_model_count = sum(
            len(model_ids) for model_ids in generation_model_ids.values()
        )
        estimate = (
            estimate_optimization_durations(
                reviews_per_minute=rate,
                model_count=len(self.model_ids),
                generation_count=generation_count,
                all_generation_model_count=all_generation_model_count,
                model_review_count=counts.selected_history_review_count,
                without_deleted_review_count=counts.current_review_count,
                with_deleted_review_count=counts.all_review_count,
            )
            if counts is not None
            else None
        )
        session.step = "optimization"
        glossary = GlossaryRenderer("setup-accuracy-choice")
        if estimate is None or estimate.matrix_comparison_seconds is None:
            estimate_copy = (
                "The setup speed test was skipped or did not produce a usable rate, so "
                "a time estimate is unavailable. Comparisons remain cancellable."
            )
        elif counts is not None and counts.approximate:
            estimate_copy = (
                "Based on the review history already measured: "
                f"Models only, about {self._format_duration(estimate.model_comparison_seconds)}. "
                f"Generations, about {self._format_duration(estimate.generation_comparison_seconds)}. "
                f"Deleted history only, roughly {self._format_duration(estimate.deleted_reviews_comparison_seconds)}. "
                f"Test All, roughly {self._format_duration(estimate.matrix_comparison_seconds)}. "
                "The latter two may change because including deleted-card history changes "
                "how many reviews are processed."
            )
        else:
            estimate_copy = (
                f"Models only: about {self._format_duration(estimate.model_comparison_seconds)}. "
                f"Generations: about {self._format_duration(estimate.generation_comparison_seconds)}. "
                f"Deleted history only: about {self._format_duration(estimate.deleted_reviews_comparison_seconds)}. "
                f"Test All: about {self._format_duration(estimate.matrix_comparison_seconds)}."
            )
        generation_disabled_reason = self._generation_accuracy_disabled_reason(
            require_multiple=True
        )
        matrix_disabled_reason = self._generation_accuracy_disabled_reason(
            require_multiple=False
        )
        body = (
            '<p class="setup-copy">RWKV is already configured. These optional tests '
            "process your full review history several times to look for small, "
            "collection-specific accuracy gains. <strong>Skipping them is recommended "
            "for most users.</strong></p>"
            f'<div class="setup-callout warning">{html.escape(estimate_copy)}</div>'
            f'<p class="setup-copy">{glossary.render("RWKV generations use different model architectures and input features. RWKV models within a generation were trained on different subsets of benchmark data, and deleted-card history can also affect the result. Test All checks every valid generation, model, and history combination at the current storage precision. Storage sizes are compared separately. Setup compares LogLoss and then RMSE(bins), both as shown to four decimal places; Test All uses the smaller checkpoint for any remaining tie. Lower metric scores are better.")}</p>'
            + self._choice_grid(
                (
                    (
                        "Compare Deleted-Card History",
                        "Test with and without deleted-card history using the current model.",
                        "optimize-deleted-only",
                    ),
                    (
                        "Test Models Only",
                        "Compare every bundled model in the selected generation using the current deleted-card history setting.",
                        "optimize-models-only",
                    ),
                    (
                        "Test RWKV Generations",
                        f"Compare the default bundled models from {self._offered_generations_text()} using the selected deleted-card history setting.",
                        "optimize-generations-only",
                        generation_disabled_reason,
                    ),
                    (
                        "Compare Storage Sizes (FP16 vs FP32)",
                        "Compare card/note storage size, build time, accuracy, and prediction speed using the current model and history settings.",
                        "optimize-storage-only",
                    ),
                    (
                        "Test All",
                        "Test every valid generation/model pairing with and without deleted-card history.",
                        "optimize-all",
                        matrix_disabled_reason,
                    ),
                    (
                        "Skip accuracy tuning (recommended)",
                        "Keep the current model, deleted-card history, and storage precision settings.",
                        "optimize-no",
                    ),
                ),
                initial_focus_event="optimize-no",
            )
        )
        self._show("Step 3 of 4", "Optional accuracy tuning", body)

    def _show_storage_test_intro(self) -> None:
        session = self._require_session()
        session.step = "storage-test"
        current = state_precision(session.working_config).upper()
        self._show(
            "Accuracy tuning", "Compare Storage Sizes (FP16 vs FP32)",
            '<p class="setup-copy">Build two disposable full-history states with this '
            "setup's model, deleted-card history policy, curves and performance modes. "
            "Compare state calculation time, checkpoint and tensor sizes, Immediate "
            "LogLoss and RMSE(bins) for all eligible reviews and the most recent 25%, "
            "and warmed predict_many() speed.</p>"
            '<p class="setup-copy">FP16 storage makes checkpoints about half the size and '
            "uses less RAM. Rounding can slightly change predictions and "
            "accuracy. GPU prediction math is held at FP32 for both builds to isolate "
            "storage precision; your Prediction Mode is not changed.</p>"
            '<div class="setup-callout warning">This can take substantial time, RAM '
            "and temporary disk space. It is cancellable and needs no existing "
            "checkpoint. Neither state is retained, even if Retain Multiple Model "
            "Generations is on. Saved checkpoints and Anki reviews are unchanged.</div>"
            f'<p class="setup-copy">Current storage: <strong>{current}</strong>. '
            "After comparing, choose which precision to include in your Setup draft. "
            "Changing storage precision requires a checkpoint rebuild.</p>",
            self._buttons(
                (f"Skip and Keep {current}", "skip-storage-test", "secondary"),
                ("Compare FP16 vs FP32", "run-storage-test", "primary"),
            ),
        )

    def _run_storage_test(self) -> None:
        if self._rwkv_busy():
            self._render_inline_error(
                "Stop the active RWKV operation before starting this comparison.",
                retry_action="storage-test",
            )
            return
        manager, store = self._manager_and_store()
        draft = deepcopy(self._require_session().working_config)

        def collect(col, progress, _previous):
            progress.check_cancelled()
            progress.update(0, 1, "Reading full review history for FP16 and FP32")
            policy = filtered_review_policy_from_config_values(
                draft, fallback=filtered_review_normalization_policy_for_store(store),
            )
            data = load_review_data_from_collection(
                col, store,
                exclude_deleted_card_revlogs=bool(draft[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]),
                model_generation=configured_model_generation(draft),
                filtered_review_normalization_policy=policy,
            )
            progress.check_cancelled()
            return state_precision_comparison_plan(
                data, model_id=configured_runtime_model_id(draft),
                model_generation=configured_model_generation(draft),
                process_many_mode=str(draft[PROCESS_MANY_MODE_CONFIG_KEY]),
                predict_many_mode=predict_many_mode(draft),
                predict_batch_size=predict_many_batch_size(draft),
                calculate_curves=calculate_forgetting_curves(draft),
                target_timestamp_ms=time.time_ns() // 1_000_000,
                temporary_directory=store.cache_dir,
            )

        def compare(_col, progress, plan):
            slot = None
            try:
                progress.check_cancelled()
                slot = manager.reserve_runtime_slot(progress)
                return run_state_precision_comparison(plan, progress)
            finally:
                if slot is not None:
                    slot.close()

        self._start_action(
            "storage-test", title="Comparing FP16 and FP32 storage",
            stages=[
                ProgressStage(collect, uses_collection=True),
                ProgressStage(compare, uses_collection=False),
            ],
            on_success=self._storage_test_succeeded,
        )

    def _storage_test_succeeded(self, result: StatePrecisionComparisonResult) -> None:
        session = self._require_session()
        session.storage_result = result
        session.step = "storage-result"
        current = state_precision(session.working_config)
        other = "fp32" if current == "fp16" else "fp16"
        body = SetupContent.report(state_precision_comparison_payload(
            result, is_dark=widget_uses_dark_palette(self.dialog),
        )) + (
            f'<p class="setup-copy">Current storage: <strong>{current.upper()}</strong>. '
            "No precision was selected automatically. Your choice below changes only "
            "the Setup draft; switching precision requires rebuilding your checkpoint.</p>"
        )
        self._show(
            "Accuracy tuning", "FP16 vs FP32 storage results", body,
            self._buttons(
                (f"Use {other.upper()}", f"use-storage-{other}", "secondary"),
                (f"Keep {current.upper()}", f"use-storage-{current}", "primary"),
            ),
        )

    def _choose_storage_precision(self, fp16: bool) -> None:
        session = self._require_session()
        if session.step != "storage-result" or session.storage_result is None:
            raise ValueError("Complete the storage comparison before selecting a precision.")
        session.working_config[USE_FP16_STATE_CONFIG_KEY] = fp16
        self._show_summary()

    def _generation_accuracy_disabled_reason(
        self,
        *,
        require_multiple: bool,
    ) -> str | None:
        session = self._require_session()
        if session.curves_enabled:
            return (
                "Unavailable because this setup enables RWKV Forgetting Curves, "
                "which lock the generation to v1."
            )
        if require_multiple and len(self.generation_model_ids) < 2:
            return "Unavailable because fewer than two RWKV generations are bundled."
        return None

    def _show_model_test_intro(self) -> None:
        session = self._require_session()
        session.step = "model-test"
        glossary = GlossaryRenderer("setup-model-comparison")
        history_policy = (
            "with deleted-card history"
            if not bool(
                session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]
            )
            else "without deleted-card history"
        )
        body = (
            f'<p class="setup-copy">Setup will test all {len(self.model_ids):,} bundled '
            f"{glossary.render(f'RWKV models one at a time, {history_policy}. Only reviews belonging to cards still in your collection are scored. Each temporary state is discarded before the next model is tested.')}</p>"
            f'<p class="setup-copy">{glossary.render("The model with the lowest LogLoss shown to four decimal places wins. RMSE(bins) is used only when LogLoss is tied; if both scores tie, Setup prefers the default model. Lower scores are better.")}</p>'
        )
        self._show(
            "Accuracy tuning",
            "Compare RWKV models",
            body,
            self._buttons(
                ("Skip and Use Default Model", "skip-model-test", "secondary"),
                ("Compare Models", "run-model-test", "primary"),
            ),
        )

    def _run_model_test(self) -> None:
        if len(self.model_ids) < 2:
            self._skip_model_test()
            return
        manager, store = self._manager_and_store()
        session = self._require_session()
        include_deleted = not bool(session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY])

        def collect(col, progress, _previous):
            progress.update(0, 2, "Finding current cards")
            current_ids = frozenset(int(card_id) for card_id in find_cards(col, ""))
            progress.update(1, 2, "Reading review history for model comparison")
            data = load_review_data_from_collection(
                col,
                store,
                exclude_deleted_card_revlogs=not include_deleted,
                **self._history_generation_kwargs(),
            )
            reviewed_ids: set[int] = set()
            current_review_count = 0
            for row in data.rows:
                card_id = int(row["card_id"])
                if card_id in current_ids:
                    reviewed_ids.add(card_id)
                    current_review_count += 1
            plan = model_comparison_plan(
                rows=data.rows,
                current_card_ids=reviewed_ids,
                model_ids=self.model_ids,
                current_model_id=(
                    str(session.working_config.get(MODEL_CONFIG_KEY))
                    if str(session.working_config.get(MODEL_CONFIG_KEY)) in self.model_ids
                    else self.model_ids[0]
                ),
                model_generation=configured_model_generation(session.working_config),
                include_deleted_reviews=include_deleted,
                current_review_count=current_review_count,
                process_many_mode=self._selected_process_mode(),
                state_precision=state_precision(session.working_config),
                input_context=self._input_context_for_review_data(data),
            )
            progress.update(2, 2, "Model comparison ready")
            return _ComparisonInput(plan)

        self._start_comparison_action(
            "model-test",
            title="Comparing RWKV models",
            collect=collect,
            on_success=self._model_test_succeeded,
            manager=manager,
        )

    def _model_test_succeeded(self, result: ImmediateStateComparisonResult) -> None:
        session = self._require_session()
        session.model_result = result
        metrics = {measurement.key: measurement.metrics for measurement in result.measurements}
        default_key = self._default_model_id()
        selection = select_metric_winner(metrics, default_key=default_key)
        winner = selection.winner_key
        valid_keys = valid_metric_candidate_keys(metrics)
        session.working_config[MODEL_CONFIG_KEY] = winner
        session.step = "model-result"
        glossary = GlossaryRenderer("setup-model-result")
        rows = list(
            self._result_row(
                measurement.label,
                self._metric_pair(measurement.metrics),
                "Selected" if measurement.key == winner else "",
                selected=measurement.key == winner,
            )
            for measurement in result.measurements
        )
        if not valid_keys:
            selection_copy = (
                "No model produced usable metrics. Setup retained the default model "
                f"<strong>{html.escape(winner)}</strong>."
            )
            callout_class = "warning"
        elif len(valid_keys) == 1:
            selection_copy = (
                f"Selected <strong>{html.escape(winner)}</strong>. It was the only model "
                "that produced usable metrics; failed results were not treated as ties."
            )
            callout_class = "success"
        else:
            alternative = result.measurement(str(selection.comparison_key))
            selected = result.measurement(winner)
            metric_changes = self._metric_change_summary(
                selected.metrics,
                alternative.metrics,
            )
            selection_copy = (
                f"Selected <strong>{html.escape(winner)}</strong>. "
                f"{self._metric_selection_reason(selection.reason)}<br>"
                f"Compared with <strong>{html.escape(alternative.label)}</strong>, "
                f"{html.escape(metric_changes)}."
            )
            callout_class = "success"
        body = (
            f'<div class="setup-callout {callout_class}">{selection_copy}</div>'
            + SetupContent.results(rows)
            +
            f'<p class="setup-copy">{glossary.render("Scores are compared as shown, to four decimal places. LogLoss is considered first; RMSE(bins) is a tiebreaker only when LogLoss is tied. Lower scores are better.")}</p>'
        )
        buttons = []
        if len(valid_keys) < len(metrics):
            buttons.append(("Retry Comparison", "run-model-test", "secondary"))
        buttons.append(("Continue", "continue-model-test", "primary"))
        self._show(
            "Accuracy tuning",
            "Model selected",
            body,
            self._buttons(*buttons),
        )

    def _skip_model_test(self) -> None:
        session = self._require_session()
        session.working_config[MODEL_CONFIG_KEY] = self._default_model_id()
        self._show_summary()

    def _show_generation_test_intro(self) -> None:
        if self._generation_accuracy_disabled_reason(require_multiple=True) is not None:
            self._show_optimization_choices(self._require_session().optimization_counts)
            return
        session = self._require_session()
        session.step = "generation-test"
        glossary = GlossaryRenderer("setup-generation-comparison")
        history_policy = (
            "with deleted-card history"
            if not bool(
                session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]
            )
            else "without deleted-card history"
        )
        candidates = ", ".join(
            f"{model_generation_label(generation)} "
            f"({self._default_model_id_for_generation(generation)})"
            for generation in self.generation_model_ids
        )
        comparison_copy = (
            "Setup will compare the default bundled model from each RWKV generation on a "
            "common current-card scoring set, using the selected deleted-card history setting."
        )
        preferred = model_generation_label(self._recommended_generation())
        body = (
            f'<p class="setup-copy">{glossary.render(comparison_copy)}</p>'
            f'<p class="setup-copy">Candidates: <strong>{html.escape(candidates)}</strong>, '
            f"{html.escape(history_policy)}. Each runtime is released before "
            "the next generation is tested.</p>"
            f'<p class="setup-copy">{glossary.render(f"The generation with the lowest LogLoss shown to four decimal places wins. RMSE(bins) breaks a LogLoss tie; if both scores tie, Setup prefers {preferred}. Lower scores are better.")}</p>'
            + self._generation_retention_notice()
        )
        self._show(
            "Accuracy tuning",
            "Compare RWKV generations",
            body,
            self._buttons(
                *(
                    (
                        f"Use {model_generation_label(g)}",
                        f"choose-generation-{g}",
                        "secondary",
                    )
                    for g in self.generation_model_ids
                ),
                ("Compare Generations", "run-generation-test", "primary"),
            ),
        )

    def _run_generation_test(self) -> None:
        if self._generation_accuracy_disabled_reason(require_multiple=True) is not None:
            self._show_optimization_choices(self._require_session().optimization_counts)
            return
        manager, store = self._manager_and_store()
        session = self._require_session()
        include_deleted = not bool(
            session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]
        )

        def collect(col, progress, _previous):
            progress.update(0, 2, "Finding current cards")
            current_ids = frozenset(int(card_id) for card_id in find_cards(col, ""))
            progress.update(1, 2, "Reading review history for generation comparison")
            data = load_review_data_from_collection(
                col,
                store,
                exclude_deleted_card_revlogs=not include_deleted,
            )
            reviewed_ids: set[int] = set()
            current_review_count = 0
            for row in data.rows:
                card_id = int(row["card_id"])
                if card_id in current_ids:
                    reviewed_ids.add(card_id)
                    current_review_count += 1
            plan = generation_comparison_plan(
                rows=data.rows,
                current_card_ids=reviewed_ids,
                model_ids_by_generation=self.generation_model_ids,
                current_model_generation=configured_model_generation(
                    session.working_config
                ),
                include_deleted_reviews=include_deleted,
                current_review_count=current_review_count,
                process_many_mode=self._selected_process_mode(),
                state_precision=state_precision(session.working_config),
                # One history policy: the loader applies it.
                v2o_review_data=self._collect_v2o_comparison_data(
                    col, store, include_deleted_reviews=include_deleted,
                ),
                v2o_rows_follow_policy=True,
            )
            progress.update(2, 2, "Generation comparison ready")
            return _ComparisonInput(plan)

        self._start_comparison_action(
            "generation-test",
            title="Comparing RWKV generations",
            collect=collect,
            on_success=self._generation_test_succeeded,
            manager=manager,
        )

    def _generation_test_succeeded(
        self,
        result: ImmediateStateComparisonResult,
    ) -> None:
        session = self._require_session()
        session.generation_result = result
        metrics = {
            measurement.key: measurement.metrics
            for measurement in result.measurements
        }
        default_generation = self._recommended_generation()
        # The tie-break default is the recommended generation when it was
        # measured, otherwise the first (baseline) measurement.
        default_measurement = next(
            (
                measurement
                for measurement in result.measurements
                if measurement.model_generation == default_generation
            ),
            result.measurements[0],
        )
        selection = select_metric_winner(
            metrics,
            default_key=default_measurement.key,
        )
        winner = result.measurement(selection.winner_key)
        valid_keys = valid_metric_candidate_keys(metrics)
        self._apply_generation_measurement(winner)
        session.step = "generation-result"
        rows = list(
            self._result_row(
                measurement.label,
                self._metric_pair(measurement.metrics),
                "Selected" if measurement.key == winner.key else "",
                selected=measurement.key == winner.key,
            )
            for measurement in result.measurements
        )
        if not valid_keys:
            selection_copy = (
                "No generation produced usable metrics. Setup retained the recommended "
                f"<strong>{html.escape(winner.label)}</strong>."
            )
            callout_class = "warning"
        elif len(valid_keys) == 1:
            selection_copy = (
                f"Selected <strong>{html.escape(winner.label)}</strong>. It was the "
                "only generation that produced usable metrics."
            )
            callout_class = "success"
        else:
            alternative = result.measurement(str(selection.comparison_key))
            metric_changes = self._metric_change_summary(
                winner.metrics,
                alternative.metrics,
            )
            selection_copy = (
                f"Selected <strong>{html.escape(winner.label)}</strong>. "
                f"{self._metric_selection_reason(selection.reason)}<br>"
                f"Compared with <strong>{html.escape(alternative.label)}</strong>, "
                f"{html.escape(metric_changes)}."
            )
            callout_class = "success"
        body = (
            f'<div class="setup-callout {callout_class}">{selection_copy}</div>'
            + SetupContent.results(rows)
            +
            '<p class="setup-copy">Scores are compared as shown, to four decimal '
            "places. LogLoss is considered first; RMSE(bins) is a tiebreaker only "
            "when LogLoss is tied. Lower scores are better.</p>"
        )
        buttons = []
        if len(valid_keys) < len(metrics):
            buttons.append(("Retry Comparison", "run-generation-test", "secondary"))
        buttons.append(("Review Setup", "continue-generation-test", "primary"))
        self._show(
            "Accuracy tuning",
            "RWKV generation selected",
            body,
            self._buttons(*buttons),
        )

    def _skip_generation_test(self) -> None:
        session = self._require_session()
        self._select_model_generation(
            self._recommended_generation(),
            use_default_model=True,
        )
        session.curves_enabled = False
        session.working_config = apply_setup_feature_choices(
            session.working_config,
            immediate_enabled=self._effective_immediate_choice(),
            curves_enabled=False,
        )
        self._show_summary()

    def _show_deleted_test_intro(self) -> None:
        session = self._require_session()
        session.step = "deleted-test"
        glossary = GlossaryRenderer("setup-deleted-history")
        model_id = html.escape(str(session.working_config[MODEL_CONFIG_KEY]))
        body = (
            f'<p class="setup-copy">{glossary.render("Deleted-card history can give RWKV more context and may improve predictions for cards you still have. Including it also means more State Building work and may make the checkpoint larger.")}</p>'
            f'<p class="setup-copy">Using <strong>{model_id}</strong>, {glossary.render("Setup will score the same current-card reviews once without deleted history and once with it, then estimate each checkpoint’s disk space.")}</p>'
            f'<p class="setup-copy">{glossary.render("The lower LogLoss wins. RMSE(bins) breaks a LogLoss tie. If both scores tie at four decimal places, Setup excludes deleted-card history to save space.")}</p>'
        )
        self._show(
            "Accuracy tuning",
            "Compare deleted-card history",
            body,
            self._buttons(
                ("Skip and Exclude Deleted History", "skip-deleted-test", "secondary"),
                ("Run Comparison", "run-deleted-test", "primary"),
            ),
        )

    def _run_deleted_test(self) -> None:
        manager, store = self._manager_and_store()
        session = self._require_session()

        def collect(col, progress, _previous):
            current_rows, all_rows, reviewed_ids, adjustment, review_data = (
                self._collect_deleted_history_comparison_rows(
                    col,
                    progress,
                    store,
                    model_generation=configured_model_generation(session.working_config),
                )
            )
            plan = deleted_review_comparison_plan(
                current_rows=current_rows,
                all_rows=all_rows,
                current_card_ids=reviewed_ids,
                model_id=configured_runtime_model_id(session.working_config),
                model_generation=configured_model_generation(session.working_config),
                current_includes_deleted_reviews=not bool(
                    session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]
                ),
                process_many_mode=self._selected_process_mode(),
                state_precision=state_precision(session.working_config),
                without_deleted_day_offset_adjustment=adjustment,
                input_context=self._input_context_for_review_data(review_data),
            )
            progress.update(2, 2, "Deleted-history comparison ready")
            return _ComparisonInput(plan)

        self._start_comparison_action(
            "deleted-test",
            title="Comparing deleted-card history",
            collect=collect,
            on_success=self._deleted_test_succeeded,
            manager=manager,
        )

    @staticmethod
    def _collect_deleted_history_comparison_rows(col, progress, store, *, model_generation="v1"):
        progress.update(0, 2, "Finding current cards")
        current_ids = frozenset(int(card_id) for card_id in find_cards(col, ""))
        progress.update(1, 2, "Reading history including deleted cards")
        data = load_review_data_from_collection(
            col,
            store,
            exclude_deleted_card_revlogs=False,
            # v2o and v3o prepare their own history contract (every raw row;
            # v3o reads v2o's, v3o goal D21).
            **(
                {"model_generation": history_generation_for_model_generation(model_generation)}
                if model_generation_uses_exact_timestamps(model_generation) else {}
            ),
        )
        current_rows, adjustment = current_review_rows_from_included_history(
            data.rows,
            current_ids,
            source_day_offset_origin=data.day_offset_origin,
        )
        reviewed_ids = frozenset(int(row["card_id"]) for row in current_rows)
        return current_rows, data.rows, reviewed_ids, adjustment, data

    def _deleted_test_succeeded(self, result: ImmediateStateComparisonResult) -> None:
        session = self._require_session()
        session.deleted_result = result
        session.step = "deleted-result"
        glossary = GlossaryRenderer("setup-deleted-history-result")
        metrics = {measurement.key: measurement.metrics for measurement in result.measurements}
        default_key = "without-deleted-reviews"
        selection = select_metric_winner(metrics, default_key=default_key)
        winner = selection.winner_key
        valid_keys = valid_metric_candidate_keys(metrics)
        session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY] = (
            winner != "with-deleted-reviews"
        )
        selected = result.measurement(winner)
        alternative = next(
            measurement for measurement in result.measurements if measurement.key != winner
        )
        size_without = result.measurement("without-deleted-reviews").expected_checkpoint_bytes
        size_with = result.measurement("with-deleted-reviews").expected_checkpoint_bytes
        size_text = self._checkpoint_size_comparison(size_without, size_with)
        rows = list(
            self._result_row(
                measurement.label,
                self._metric_pair(measurement.metrics),
                self._format_storage(measurement.expected_checkpoint_bytes),
                selected=measurement.key == winner,
            )
            for measurement in result.measurements
        )
        if not valid_keys:
            improvement_text = (
                "Neither policy produced usable metrics. Setup retained the default "
                "policy of excluding deleted-card history."
            )
            callout_class = "warning"
        elif len(valid_keys) == 1:
            improvement_text = (
                f"Only {selected.label} produced usable metrics; the unavailable result "
                "was not treated as a tie."
            )
            callout_class = "success"
        else:
            metric_changes = self._metric_change_summary(
                selected.metrics,
                alternative.metrics,
            )
            selection_reason = (
                "Both metrics tied at four decimal places, so Setup excluded "
                "deleted-card history to save checkpoint space."
                if selection.reason == "default-tie"
                else self._metric_selection_reason(selection.reason)
            )
            improvement_text = (
                f"{selection_reason} Compared with {alternative.label}, {metric_changes}."
            )
            callout_class = "success"
        body = (
            f'<div class="setup-callout {callout_class}">Selected <strong>{html.escape(selected.label)}</strong>. '
            f"{html.escape(improvement_text)}</div>"
            + SetupContent.results(rows)
            +
            f'<div class="setup-callout">{html.escape(size_text)}</div>'
            f'<p class="setup-copy">{glossary.render("Scores are compared as shown, to four decimal places. LogLoss is considered first; RMSE(bins) is a tiebreaker only when LogLoss is tied. Lower scores are better.")}</p>'
        )
        buttons = []
        if len(valid_keys) < len(metrics):
            buttons.append(("Retry Comparison", "run-deleted-test", "secondary"))
        buttons.append(("Review Setup", "continue-deleted-test", "primary"))
        self._show(
            "Accuracy tuning",
            "Deleted-card history selected",
            body,
            self._buttons(*buttons),
        )

    def _skip_deleted_test(self) -> None:
        session = self._require_session()
        session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY] = True
        self._show_summary()

    def _show_matrix_test_intro(self) -> None:
        if self._generation_accuracy_disabled_reason(require_multiple=False) is not None:
            self._show_optimization_choices(self._require_session().optimization_counts)
            return
        session = self._require_session()
        session.step = "matrix-test"
        glossary = GlossaryRenderer("setup-model-history-matrix")
        combination_count = sum(
            len(model_ids) * 2 for model_ids in self.generation_model_ids.values()
        )
        preferred = model_generation_label(self._recommended_generation())
        body = (
            f'<p class="setup-copy">Setup will build and score all {combination_count:,} '
            f"{glossary.render('valid combinations of RWKV generation, its bundled RWKV models, and the setting for deleted-card history. Models are tested only with the generation they belong to. Each runtime is released before the next combination is tested.')}</p>"
            f'<p class="setup-copy">{glossary.render(f"The lowest LogLoss shown to four decimal places wins. RMSE(bins) breaks a LogLoss tie; if both metrics tie, the smaller expected checkpoint wins. If every value still ties, Setup prefers {preferred}’s default model without deleted-card history.")}</p>'
            + self._generation_retention_notice()
        )
        self._show(
            "Accuracy tuning",
            "Test all generation, model, and history combinations",
            body,
            self._buttons(
                ("Skip and Use Defaults", "skip-matrix-test", "secondary"),
                ("Test All Combinations", "run-matrix-test", "primary"),
            ),
        )

    def _run_matrix_test(self) -> None:
        if self._generation_accuracy_disabled_reason(require_multiple=False) is not None:
            self._show_optimization_choices(self._require_session().optimization_counts)
            return
        manager, store = self._manager_and_store()
        session = self._require_session()

        def collect(col, progress, _previous):
            current_rows, all_rows, reviewed_ids, adjustment, review_data = (
                self._collect_deleted_history_comparison_rows(
                    col,
                    progress,
                    store,
                )
            )
            selected_generation = configured_model_generation(session.working_config)
            selected_models = self._model_ids_for_generation(selected_generation)
            selected_model = str(session.working_config.get(MODEL_CONFIG_KEY))
            if selected_model not in selected_models:
                selected_model = self._default_model_id_for_generation(
                    selected_generation
                )
            plan = generation_model_deleted_review_matrix_plan(
                current_rows=current_rows,
                all_rows=all_rows,
                current_card_ids=reviewed_ids,
                model_ids_by_generation=self.generation_model_ids,
                current_model_generation=selected_generation,
                current_model_id=selected_model,
                current_includes_deleted_reviews=not bool(
                    session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY]
                ),
                process_many_mode=self._selected_process_mode(),
                state_precision=state_precision(session.working_config),
                without_deleted_day_offset_adjustment=adjustment,
                v2o_review_data=self._collect_v2o_comparison_data(
                    col, store, include_deleted_reviews=True,
                ),
                # Both history policies are compared. When deleted-card reviews
                # exist, v2o's history without them is loaded as well, so that
                # no variant filters the whole history row by row (D32).
                v2o_current_review_data=(
                    self._collect_v2o_comparison_data(
                        col, store, include_deleted_reviews=False,
                    )
                    if len(all_rows) != len(current_rows)
                    else None
                ),
            )
            progress.update(2, 2, "Full accuracy comparison ready")
            return _ComparisonInput(plan)

        self._start_comparison_action(
            "matrix-test",
            title="Testing every generation, model, and history combination",
            collect=collect,
            on_success=self._matrix_test_succeeded,
            manager=manager,
        )

    def _matrix_test_succeeded(self, result: ImmediateStateComparisonResult) -> None:
        session = self._require_session()
        session.matrix_result = result
        session.step = "matrix-result"
        metrics = {
            measurement.key: measurement.metrics
            for measurement in result.measurements
        }
        checkpoint_sizes = {
            measurement.key: measurement.expected_checkpoint_bytes
            for measurement in result.measurements
        }
        default_generation = self._recommended_generation()
        default_model = (
            self._default_model_id_for_generation(default_generation)
            if self._model_ids_for_generation(default_generation)
            else ""
        )
        default_measurement = next(
            (
                measurement
                for measurement in result.measurements
                if measurement.model_generation == default_generation
                if measurement.model_id == default_model
                and not measurement.include_deleted_reviews
            ),
            result.measurements[0],
        )
        selection = select_metric_winner(
            metrics,
            default_key=default_measurement.key,
            checkpoint_sizes_by_key=checkpoint_sizes,
        )
        winner = result.measurement(selection.winner_key)
        valid_keys = valid_metric_candidate_keys(metrics)
        self._apply_generation_measurement(winner)
        session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY] = (
            not winner.include_deleted_reviews
        )
        rows = list(
            self._result_row(
                measurement.label,
                self._metric_pair(measurement.metrics),
                self._format_storage(measurement.expected_checkpoint_bytes),
                selected=measurement.key == winner.key,
            )
            for measurement in result.measurements
        )
        if not valid_keys:
            selection_copy = (
                "No combination produced usable metrics. Setup retained the default "
                "v1 model without deleted-card history."
            )
            callout_class = "warning"
        elif len(valid_keys) == 1:
            selection_copy = (
                f"Selected <strong>{html.escape(winner.label)}</strong>. It was the "
                "only combination that produced usable metrics."
            )
            callout_class = "success"
        else:
            alternative = result.measurement(str(selection.comparison_key))
            metric_changes = self._metric_change_summary(
                winner.metrics,
                alternative.metrics,
            )
            selection_copy = (
                f"Selected <strong>{html.escape(winner.label)}</strong>. "
                f"{self._metric_selection_reason(selection.reason)}<br>"
                f"Compared with <strong>{html.escape(alternative.label)}</strong>, "
                f"{html.escape(metric_changes)}."
            )
            callout_class = "success"
        body = (
            f'<div class="setup-callout {callout_class}">{selection_copy}</div>'
            + SetupContent.results(rows)
            +
            '<p class="setup-copy">Scores are compared as shown, to four decimal '
            "places. Lower scores are better. Checkpoint size is considered only "
            "after both displayed metrics tie.</p>"
        )
        buttons = []
        if len(valid_keys) < len(metrics):
            buttons.append(("Retry Comparison", "run-matrix-test", "secondary"))
        buttons.append(("Review Setup", "continue-matrix-test", "primary"))
        self._show(
            "Accuracy tuning",
            "Generation, model, and history selected",
            body,
            self._buttons(*buttons),
        )

    def _skip_matrix_test(self) -> None:
        session = self._require_session()
        self._select_model_generation(
            self._recommended_generation(),
            use_default_model=True,
        )
        session.curves_enabled = False
        session.working_config = apply_setup_feature_choices(
            session.working_config,
            immediate_enabled=self._effective_immediate_choice(),
            curves_enabled=False,
        )
        session.working_config[EXCLUDE_DELETED_CARD_REVLOGS_CONFIG_KEY] = True
        self._show_summary()

    def _generation_retention_notice(self) -> str:
        from ..addon_config import retain_multiple_model_generations

        if retain_multiple_model_generations(self._require_session().working_config):
            return (
                '<p class="setup-copy">Retain Multiple Model Generations is on. Successful '
                'generation comparisons save one checkpoint and Immediate evaluation cache '
                'per generation; Test All keeps the best candidate in each generation. '
                'These replace previous checkpoints and remain even if you abandon Setup. '
                'v1 curve features require rebuilding with curves enabled.</p>'
            )
        return '<p class="setup-copy">Comparison states are temporary; no checkpoints are saved.</p>'

    def _start_comparison_action(
        self,
        action_name: str,
        *,
        title: str,
        collect,
        on_success,
        manager,
    ) -> None:
        if self._rwkv_busy():
            self._render_inline_error(
                "Stop the active RWKV operation before starting this comparison.",
                retry_action=action_name,
            )
            return

        from ..addon_config import retain_multiple_model_generations

        retain_generations = retain_multiple_model_generations(self._require_session().working_config)

        def compare(_col, progress, previous):
            input_data: _ComparisonInput = previous
            slot = None
            try:
                slot = manager.reserve_runtime_slot(progress)
                return run_immediate_state_comparison(
                    input_data.plan, progress,
                    **({"retention_store": manager.store} if retain_generations else {}),
                )
            finally:
                input_data.release_rows()
                if slot is not None:
                    slot.close()

        self._start_action(
            action_name,
            title=title,
            stages=[
                ProgressStage(collect, uses_collection=True),
                ProgressStage(compare, uses_collection=False),
            ],
            on_success=on_success,
        )

    # ------------------------------------------------------------------
    # Transaction summary and exit

    def _show_summary(self) -> None:
        session = self._require_session()
        session.step = "summary"
        summary = summarize_setup_config(
            session.entry_config,
            session.working_config,
            restart_context=self.dialog._restart_requirement_context(),
        )
        changes = self._change_list(summary.changes)
        notices = self._summary_notices(
            summary,
            checkpoint_exists=self.dialog._checkpoint_exists(),
        )
        if session.initial_launch:
            introduction = (
                '<p class="setup-copy">Review the suggested settings below. Choosing '
                "<strong>Save Setup</strong> saves them for this profile. You will then "
                "see whether Anki needs to restart or whether RWKV can build its state "
                "immediately.</p>"
            )
            finish_label = "Save Setup"
        else:
            introduction = (
                '<p class="setup-copy">Review the suggested settings below. Choosing '
                "<strong>Use These Settings</strong> copies them to the main Settings page; "
                "nothing is saved until you choose <strong>Apply</strong> or <strong>OK</strong>.</p>"
            )
            finish_label = "Use These Settings"
        body = introduction + changes + notices + SetupContent.faq_link()
        self._show(
            "Step 4 of 4",
            "Review setup",
            body,
            self._buttons(
                ("Discard Setup", "exit-discard", "danger"),
                (finish_label, "finish", "primary"),
            ),
        )

    def _finish(self) -> None:
        session = self._require_session()
        if session.initial_launch:
            summary = summarize_setup_config(
                session.entry_config,
                session.working_config,
                restart_context=self.dialog._restart_requirement_context(),
            )
            if not self.dialog._save_initial_setup_config(session.working_config):
                return
            if not self.dialog._record_initial_setup_seen():
                return
            self._render_initial_completion(summary)
            return
        self.dialog._accept_setup_config(session.working_config)
        self._close()

    def _render_initial_completion(self, summary) -> None:
        session = self._require_session()
        features_enabled = bool(session.immediate_enabled or session.curves_enabled)
        restart_required = bool(summary.restart_required_labels)
        if restart_required:
            session.step = "initial-complete-restart"
            restart_items = "".join(
                f"<li>{html.escape(label)}</li>" for label in summary.restart_required_labels
            )
            rebuild_guidance = (
                '<p class="setup-copy">After restarting, open '
                "<strong>RWKV → Manage Checkpoint</strong>. Choose "
                "<strong>Initialize Checkpoint</strong> if this profile has no RWKV "
                "state yet, or <strong>Rebuild Checkpoint</strong> when replacing an "
                "existing state.</p>"
                if features_enabled
                else (
                    '<p class="setup-copy">No RWKV state needs to be built while both '
                    "Immediate and Forgetting Curve features remain off.</p>"
                )
            )
            body = (
                '<div class="setup-callout success"><strong>Your setup choices are saved for this profile.</strong></div>'
                '<div class="setup-callout warning"><strong>Restart Anki before using these changes:</strong>'
                f'<ul class="setup-change-list">{restart_items}</ul></div>'
                '<p class="setup-copy">Building now could still use the old State '
                "Building Mode or other settings held by the current Anki process, so "
                "setup will wait until after the restart.</p>" + rebuild_guidance
            )
            title = "Restart Anki to finish"
        elif features_enabled:
            session.step = "initial-complete-build"
            body = (
                '<div class="setup-callout success"><strong>Your setup choices are saved for this profile.</strong></div>'
                '<p class="setup-copy">RWKV now needs a local state built from your '
                "review history. <strong>Build State Now</strong> closes Guided Setup, "
                "shows the estimated checkpoint size and build time, and asks for "
                "confirmation before processing.</p>"
                '<p class="setup-copy">You can also do this later from '
                "<strong>RWKV → Manage Checkpoint → Initialize Checkpoint</strong>. "
                "If a prior state needs replacement, use <strong>Rebuild Checkpoint</strong>.</p>"
            )
            title = "Build the RWKV state?"
        else:
            session.step = "initial-complete-disabled"
            body = (
                '<div class="setup-callout success"><strong>Your setup choices are saved for this profile.</strong></div>'
                '<p class="setup-copy">RWKV Immediate and RWKV Forgetting Curve are '
                "both off, so there is no state to build. Run Guided Setup again from "
                "RWKV Settings whenever you want to enable them.</p>"
            )
            title = "Setup complete"

        buttons = (
            self._buttons(
                ("Do It Later", "initial-done", "secondary"),
                ("Build State Now", "initial-build", "primary"),
            )
            if not restart_required and features_enabled
            else self._buttons(("Close Setup", "initial-done", "primary"))
        )
        self._show("Setup complete", title, body, buttons)

    def _render_exit_review(self) -> None:
        session = self._require_session()
        summary = summarize_setup_config(
            session.entry_config,
            session.working_config,
            restart_context=self.dialog._restart_requirement_context(),
        )
        if not summary.changes:
            self._discard_and_exit()
            return
        if session.initial_launch:
            introduction = (
                '<p class="setup-copy">You can save the choices made so far, discard '
                "every Guided Setup change, or return to the wizard. Closing either way "
                "records that setup was shown, so it will not open automatically again "
                "for this profile.</p>"
            )
            keep_label = "Save Changes and Exit"
        else:
            introduction = (
                '<p class="setup-copy">You can copy the choices made so far to the main '
                "Settings page, discard every Guided Setup change, or return to the wizard. "
                "Settings are saved when you later choose <strong>Apply</strong> or "
                "<strong>OK</strong>.</p>"
            )
            keep_label = "Keep Changes and Exit"
        body = (
            introduction
            + self._generation_retention_notice()
            + self._change_list(summary.changes)
            + self._summary_notices(
                summary,
                checkpoint_exists=self.dialog._checkpoint_exists(),
            )
            + SetupContent.faq_link()
        )
        self._show(
            "Exit setup",
            "Keep your current setup changes?",
            body,
            self._buttons(
                ("Abandon All Setup Changes", "exit-discard", "danger"),
                ("Continue Setup", "exit-resume", "secondary"),
                (keep_label, "exit-keep", "primary"),
            ),
            show_close_button=False,
        )

    def _keep_and_exit(self) -> None:
        session = self._require_session()
        if session.initial_launch:
            self.dialog._accept_setup_config(session.working_config, render=False)
            if not self.dialog.apply():
                return
            if not self.dialog._record_initial_setup_seen():
                return
            self._finish_initial_window(build_state=False)
            return
        self.dialog._accept_setup_config(session.working_config)
        self._close()

    def _discard_and_exit(self) -> None:
        session = self._require_session()
        if session.initial_launch:
            if not self.dialog._record_initial_setup_seen():
                return
            self._finish_initial_window(build_state=False)
            return
        self._close()

    def _resume_from_exit(self) -> None:
        session = self._require_session()
        if session.return_step is None:
            self._render_current_step()
            return
        session.step = session.return_step or "immediate"
        session.return_step = None
        self._render_current_step()

    def _close(self) -> None:
        self._eval("window.rwkvSetupClose && window.rwkvSetupClose();")
        self.session = None
        self._exit_after_cancel = False
        self.dialog._set_setup_active(False)

    def _finish_initial_window(self, *, build_state: bool) -> None:
        session = self._require_session()
        if not session.initial_launch:
            self._close()
            return
        self._close()
        self.dialog._finish_initial_setup_window(build_state=build_state)

    # ------------------------------------------------------------------
    # Background lifecycle

    def _start_action(
        self,
        action_name: str,
        *,
        title: str,
        stages: list[ProgressStage],
        on_success,
    ) -> None:
        if self.running:
            return
        session = self._require_session()
        session.step = action_name
        self._action_name = action_name
        self._action_generation += 1
        generation = self._action_generation

        def apply_progress(current: int, total: int, label: str, eta: float | None):
            if (
                self._shutting_down
                or generation != self._action_generation
                or self._reporter is None
                or self._reporter.cancelled
            ):
                return
            self._eval_progress(current, total, label, eta)

        callback = CoalescedProgressCallback(
            apply_progress,
            schedule=lambda apply: self._mw.taskman.run_on_main(apply),
        )
        self._progress_callback = callback
        reporter = TimedProgressReporter(callback)
        self._reporter = reporter
        self._render_progress(title)

        def success(result) -> None:
            if not self._finish_action(generation):
                return
            if self._exit_after_cancel:
                self._exit_after_cancel = False
                self.request_exit()
                return
            try:
                on_success(result)
            except Exception as exc:
                self._render_interrupted(
                    action_name,
                    str(exc) or exc.__class__.__name__,
                )

        def failure(exc: Exception) -> None:
            if not self._finish_action(generation):
                return
            if self._exit_after_cancel:
                self._exit_after_cancel = False
                self.request_exit()
                return
            no_processable_reviews = isinstance(exc, NoProcessableReviewsError)
            if no_processable_reviews:
                session.speed_tests_unavailable_reason = _NO_PROCESSABLE_SPEED_TESTS_REASON
            self._render_interrupted(
                action_name,
                str(exc) or exc.__class__.__name__,
                retryable=not no_processable_reviews,
            )

        def cancelled() -> None:
            if not self._finish_action(generation):
                return
            if self._exit_after_cancel:
                self._exit_after_cancel = False
                self.request_exit()
                return
            self._render_interrupted(action_name, "The test was cancelled.")

        run_background_stages(
            stages=stages,
            reporter=reporter,
            on_success=success,
            on_failure=failure,
            on_cancel=cancelled,
        )

    def _finish_action(self, generation: int) -> bool:
        if generation != self._action_generation or self._reporter is None:
            return False
        if self._progress_callback is not None:
            self._progress_callback.close()
            self._progress_callback = None
        self._reporter = None
        self._action_name = None
        return not self._shutting_down and self.session is not None

    def _render_progress(self, title: str) -> None:
        body = SetupContent(({"kind": "progress"},)) + (
            '<p class="setup-copy">Cancellation is checked between processing chunks and '
            "short speed-test runs. Reading Anki's exported history may need to finish "
            "its current operation before cancellation completes.</p>"
        )
        self._show(
            "Working",
            title,
            body,
            self._buttons(("Cancel", "cancel-run", "danger")),
            busy=True,
        )

    def _eval_progress(
        self,
        current: int,
        total: int,
        label: str,
        eta: float | None,
    ) -> None:
        payload = {
            "current": max(0, int(current)),
            "total": max(0, int(total)),
            "label": str(label or "Working…"),
            "eta": format_eta(eta),
        }
        self._eval(
            "window.rwkvSetupProgress && window.rwkvSetupProgress("
            + self._script_json(payload)
            + ");"
        )

    def _render_interrupted(
        self,
        action_name: str,
        message: str,
        *,
        retryable: bool = True,
    ) -> None:
        session = self._require_session()
        session.step = f"interrupted:{action_name}"
        session.interruption_message = str(message)
        session.interruption_retryable = bool(retryable)
        storage_comparison = action_name == "storage-test"
        guidance = (
            '<p class="setup-copy">You can rerun this comparison or keep the current '
            "storage precision and continue. No partial result or setting change "
            "has been applied.</p>"
            if storage_comparison else
            '<p class="setup-copy">You can rerun this step, or use the recommended '
            "defaults for it and continue. No partial measurement has been applied.</p>"
            if retryable
            else '<p class="setup-copy">Use the recommended defaults to continue, or '
            "exit setup. No partial measurement has been applied.</p>"
        )
        body = f'<div class="setup-callout warning">{html.escape(message)}</div>' + guidance
        buttons = [("Exit Setup", "exit", "secondary")]
        if retryable:
            buttons.append(("Run Again", "retry", "secondary"))
        buttons.append((
            "Keep Current Storage and Continue" if storage_comparison else "Use Defaults and Continue",
            "skip-current", "primary",
        ))
        self._show(
            "Test interrupted",
            "Rerun or keep current storage" if storage_comparison else
            "Rerun or continue with defaults" if retryable else "Continue with defaults",
            body,
            self._buttons(*buttons),
        )

    def _retry_current_action(self) -> None:
        session = self._require_session()
        action = session.step.removeprefix("interrupted:")
        {
            "performance": lambda: self._run_performance(include_predictions=True),
            "process-performance": lambda: self._run_performance(include_predictions=False),
            "curve-test": self._run_curve_test,
            "model-test": self._run_model_test,
            "generation-test": self._run_generation_test,
            "deleted-test": self._run_deleted_test,
            "matrix-test": self._run_matrix_test,
            "storage-test": self._run_storage_test,
        }.get(action, self._show_summary)()

    def _skip_current_action(self) -> None:
        session = self._require_session()
        action = session.step.removeprefix("interrupted:")
        {
            "performance": self._skip_performance,
            "process-performance": self._skip_process_performance,
            "curve-test": self._skip_curve_test,
            "model-test": self._skip_model_test,
            "generation-test": self._skip_generation_test,
            "deleted-test": self._skip_deleted_test,
            "matrix-test": self._skip_matrix_test,
            "storage-test": self._show_summary,
        }.get(action, self._show_summary)()

    # ------------------------------------------------------------------
    # Rendering helpers

    def _render_current_step(self) -> None:
        session = self._require_session()
        step = session.step
        if step == "welcome":
            self._show_initial_welcome()
        elif step == "immediate":
            self._show_immediate_question()
        elif step in {"performance", "performance-result"}:
            if step == "performance-result" and session.process_result is not None:
                self._performance_succeeded(
                    _PerformanceResult(
                        session.process_result,
                        session.prediction_result,
                        session.refresh_result,
                        available_review_count=(
                            session.selected_history_review_count or 0
                        ),
                    ),
                    include_predictions=True,
                )
            else:
                self._show_performance_intro(include_predictions=True)
        elif step == "curves":
            self._show_curve_question()
        elif step in {"process-performance", "process-result"}:
            if step == "process-result" and session.process_result is not None:
                self._performance_succeeded(
                    _PerformanceResult(
                        session.process_result,
                        None,
                        None,
                        available_review_count=(
                            session.selected_history_review_count or 0
                        ),
                    ),
                    include_predictions=False,
                )
            else:
                self._show_performance_intro(include_predictions=False)
        elif step in {"curve-test", "curve-result"}:
            if step == "curve-result" and session.curve_result is not None:
                self._curve_test_succeeded(session.curve_result)
            else:
                self._show_curve_test_intro()
        elif step == "optimization":
            if session.optimization_counts is not None:
                self._show_optimization_choices(session.optimization_counts)
            else:
                self._prepare_optimization_estimate()
        elif step in {"model-test", "model-result"}:
            if step == "model-result" and session.model_result is not None:
                self._model_test_succeeded(session.model_result)
            else:
                self._show_model_test_intro()
        elif step in {"generation-test", "generation-result"}:
            if step == "generation-result" and session.generation_result is not None:
                self._generation_test_succeeded(session.generation_result)
            else:
                self._show_generation_test_intro()
        elif step in {"deleted-test", "deleted-result"}:
            if step == "deleted-result" and session.deleted_result is not None:
                self._deleted_test_succeeded(session.deleted_result)
            else:
                self._show_deleted_test_intro()
        elif step in {"matrix-test", "matrix-result"}:
            if step == "matrix-result" and session.matrix_result is not None:
                self._matrix_test_succeeded(session.matrix_result)
            else:
                self._show_matrix_test_intro()
        elif step in {"storage-test", "storage-result"}:
            if step == "storage-result" and session.storage_result is not None:
                self._storage_test_succeeded(session.storage_result)
            else:
                self._show_storage_test_intro()
        elif step == "summary":
            self._show_summary()
        elif step == "neither":
            self._show_neither_selected()
        elif step == "exit":
            self._render_exit_review()
        elif step.startswith("interrupted:"):
            self._render_interrupted(
                step.removeprefix("interrupted:"),
                session.interruption_message or "The test was interrupted.",
                retryable=session.interruption_retryable,
            )
        else:
            self._show_immediate_question()

    def _show(
        self,
        step: str,
        title: str,
        body: SetupContent | str,
        footer: list[dict[str, Any]] | None = None,
        *,
        busy: bool = False,
        show_close_button: bool = True,
    ) -> None:
        footer = list(footer or ())
        if not busy and self._back_is_available():
            footer = self._buttons(("Back", "back", "quiet")) + footer
        payload = {
            "step": str(step),
            "title": str(title),
            "content": SetupContent.coerce(body).payload(),
            "actions": footer,
            "busy": bool(busy),
            "showCloseButton": bool(show_close_button and not busy),
        }
        self._eval(
            "window.rwkvSetupRender && window.rwkvSetupRender(" + self._script_json(payload) + ");"
        )

    def _render_performance_result(
        self,
        result: _PerformanceResult,
        *,
        include_predictions: bool,
    ) -> SetupContent:
        glossary = GlossaryRenderer("setup-performance-result")
        process_rows = list(
            self._result_row(
                f"{self._mode_label(item.mode)} state building",
                "Failed" if not item.succeeded else self._format_duration(item.average_seconds),
                item.error
                or (
                    f"{item.items_per_second * 60:,.0f} reviews/minute"
                    if item.items_per_second is not None
                    else ""
                ),
                selected=item.mode == result.process.selected_mode,
            )
            for item in result.process.measurements
        )
        selected_process_mode = glossary.render(self._mode_label(result.process.selected_mode))
        sample_context = [
            f"{glossary.render('State Building')} used <strong>{result.process.review_count:,} reviews</strong>."
        ]
        if include_predictions and result.prediction is not None:
            sample_context.append(
                "Prediction Mode used "
                f"<strong>{result.prediction.card_count:,} reviewed cards</strong>."
            )
        if include_predictions and result.refresh_search is not None:
            probed_counts = sorted(
                {int(measurement.card_count) for measurement in result.refresh_search.measurements}
            )
            if len(probed_counts) == 1:
                sample_context.append(
                    f"Between-review tuning tested <strong>{probed_counts[0]:,} cards</strong>."
                )
            elif probed_counts:
                sample_context.append(
                    "Between-review tuning tried "
                    f"<strong>{len(probed_counts)} card counts</strong> from "
                    f"<strong>{probed_counts[0]:,}</strong> to "
                    f"<strong>{probed_counts[-1]:,} cards</strong>."
                )
        sections = [
            '<div class="setup-callout"><strong>Test size:</strong> '
            + " ".join(sample_context)
            + "</div>",
            f'<div class="setup-callout success">Selected <strong>{selected_process_mode}</strong> for {glossary.render("State Building")}.</div>',
            SetupContent.results(process_rows),
        ]
        if include_predictions and result.prediction is not None:
            prediction_rows = list(
                self._result_row(
                    f"{self._mode_label(item.mode)} Live Session cycle",
                    "Failed" if not item.succeeded else self._format_duration(item.average_seconds),
                    item.error
                    or (
                        f"{item.items_per_second:,.0f} cards/second"
                        if item.items_per_second is not None
                        else ""
                    ),
                    selected=item.mode == result.prediction.selected_mode,
                )
                for item in result.prediction.measurements
            )
            sections.extend(
                (
                    f'<div class="setup-callout success">Selected <strong>{glossary.render(self._mode_label(result.prediction.selected_mode))}</strong> for Live Session predictions.</div>',
                    SetupContent.results(prediction_rows),
                )
            )
        if include_predictions and result.refresh_search is not None:
            selected = result.refresh_search.measurement(result.refresh_search.selected_card_count)
            sections.append(
                '<div class="setup-callout"><strong>'
                f"{result.refresh_search.selected_card_count:,} Cards Checked Between Reviews</strong> "
                f"was closest to the 100 ms target ({self._format_duration(selected.duration_seconds)} measured). "
                "At 60 Hz, 100 ms is about six frames; delays below this are usually subtle."
                "</div>"
            )
        elif include_predictions:
            sections.append(
                '<div class="setup-callout warning">No reviewed cards were available for '
                "prediction tuning, so the recommended default prediction settings remain in use.</div>"
            )
        return SetupContent.join(sections)

    def _render_inline_error(
        self,
        message: str,
        *,
        retry_action: str | None = None,
    ) -> None:
        if retry_action:
            self._require_session().step = f"interrupted:{retry_action}"
        self._show(
            "Setup unavailable",
            "RWKV is currently busy",
            f'<div class="setup-callout warning">{html.escape(message)}</div>',
            self._buttons(("Exit Setup", "exit", "secondary"), ("Try Again", "retry", "primary")),
        )

    def _buttons(self, *buttons: tuple[str, str, str]) -> list[dict[str, Any]]:
        speed_tests_unavailable_reason = (
            self.session.speed_tests_unavailable_reason if self.session else None
        )
        normalized_buttons = [
            (
                label,
                event,
                "secondary"
                if speed_tests_unavailable_reason and event in _SETUP_SPEED_TEST_EVENTS
                else kind,
                (speed_tests_unavailable_reason if event in _SETUP_SPEED_TEST_EVENTS else None),
            )
            for label, event, kind in buttons
        ]
        primary_indices = [
            index
            for index, (_label, _event, kind, _disabled_reason) in enumerate(normalized_buttons)
            if kind == "primary"
        ]
        if len(primary_indices) > 1:
            raise ValueError("Setup Wizard footers may only have one primary action")
        if primary_indices and primary_indices[0] != len(normalized_buttons) - 1:
            raise ValueError("The Setup Wizard primary action must be the rightmost footer button")
        return [
            {
                "label": label,
                "event": event,
                "variant": {
                    "primary": "primary", "danger": "destructive", "quiet": "quiet",
                }.get(kind, "secondary"),
                "initialFocus": kind == "primary" and disabled_reason is None,
                "disabledReason": disabled_reason,
                "back": event == "back",
            }
            for label, event, kind, disabled_reason in normalized_buttons
        ]

    @staticmethod
    def _choice_grid(
        choices: Sequence[
            tuple[str, str, str] | tuple[str, str, str, str | None]
        ],
        *,
        initial_focus_event: str | None = None,
    ) -> SetupContent:
        return SetupContent(({
            "kind": "choices",
            "choices": [
                {
                    "title": choice[0], "description": choice[1], "event": choice[2],
                    "disabledReason": choice[3] if len(choice) == 4 else None,
                    "initialFocus": choice[2] == initial_focus_event
                    and (len(choice) < 4 or choice[3] is None),
                }
                for choice in choices
            ],
        },))

    @staticmethod
    def _result_row(
        label: str,
        value: str,
        detail: str = "",
        *,
        selected: bool = False,
    ) -> dict[str, Any]:
        return {
            "label": label, "value": value, "detail": detail, "selected": bool(selected),
        }

    @staticmethod
    def _change_list(changes) -> SetupContent | str:
        if not changes:
            return '<div class="setup-callout">No settings differ from when setup started.</div>'
        glossary = GlossaryRenderer("setup-change-list")
        return SetupContent(({
            "kind": "changes",
            "items": [glossary.render(change.description) for change in changes],
        },))

    @staticmethod
    def _summary_notices(summary, *, checkpoint_exists: bool) -> str:
        glossary = GlossaryRenderer("setup-summary-notices")
        restart = (
            '<div class="setup-callout warning"><strong>Restart Anki after applying:</strong><ul class="setup-change-list">'
            + "".join(f"<li>{html.escape(label)}</li>" for label in summary.restart_required_labels)
            + "</ul></div>"
            if summary.restart_required_labels
            else '<div class="setup-callout success">No Anki restart is required by these changes.</div>'
        )
        rebuild = (
            f'<div class="setup-callout warning"><strong>{glossary.render("Check checkpoint compatibility after applying:")}</strong><p>Each generation reuses its own saved checkpoint when the model, history policy and required caches match. Otherwise, initialize or rebuild from Manage Checkpoint.</p><ul class="setup-change-list">'
            + "".join(
                f"<li>{glossary.render(reason.explanation)}</li>"
                for reason in summary.checkpoint_rebuild_reasons
            )
            + "</ul></div>"
            if checkpoint_exists and summary.checkpoint_rebuild_reasons
            else ""
        )
        return restart + rebuild

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None or not math.isfinite(float(seconds)):
            return "Unavailable"
        value = max(0.0, float(seconds))
        if value < 1.0:
            return f"{value * 1000:.1f} ms"
        if value < 60.0:
            return f"{value:.2f} s"
        minutes, remaining = divmod(round(value), 60)
        if minutes < 60:
            return f"{minutes}m {remaining}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes}m"

    @staticmethod
    def _metric_pair(metrics: MetricResult) -> str:
        if metrics.error or metrics.log_loss is None or metrics.rmse_bins is None:
            return metrics.error or "Unavailable"
        return (
            f"LogLoss {metrics.log_loss:.{METRIC_DISPLAY_DECIMAL_PLACES}f} · "
            f"RMSE(bins) {metrics.rmse_bins:.{METRIC_DISPLAY_DECIMAL_PLACES}f}"
        )

    @staticmethod
    def _metric_selection_reason(reason: str) -> str:
        return {
            "log-loss": "It had the lowest LogLoss.",
            "rmse-bins": (
                "LogLoss was tied at four decimal places, so the lower "
                "RMSE(bins) decided the selection."
            ),
            "checkpoint-size": (
                "LogLoss and RMSE(bins) tied at four decimal places, so the "
                "smaller checkpoint decided the selection."
            ),
            "default-tie": ("Both metrics tied at four decimal places, so Setup kept the default."),
            "stable-tie": (
                "The leading choices tied on both metrics at four decimal places; "
                "Setup selected the first available one."
            ),
        }.get(reason, "Setup selected the best available result.")

    @staticmethod
    def _metric_change_summary(
        selected: MetricResult,
        alternative: MetricResult,
    ) -> str:
        return "; ".join(
            (
                SetupWizardController._metric_change_phrase(
                    "LogLoss",
                    alternative.log_loss,
                    selected.log_loss,
                ),
                SetupWizardController._metric_change_phrase(
                    "RMSE(bins)",
                    alternative.rmse_bins,
                    selected.rmse_bins,
                ),
            )
        )

    @staticmethod
    def _metric_change_phrase(
        label: str,
        baseline_value: float | None,
        selected_value: float | None,
    ) -> str:
        if baseline_value is None or selected_value is None:
            return f"{label} comparison was unavailable"
        baseline = float(baseline_value)
        selected = float(selected_value)
        if metric_values_tie_at_display_precision(baseline, selected):
            return f"{label} tied at four decimal places"
        change = lower_is_better_improvement_percent(baseline, selected)
        if change is None:
            return f"{label} comparison was unavailable"
        direction = "improved" if change > 0 else "worsened"
        return f"{label} {direction} by {abs(change):.2f}%"

    @staticmethod
    def _mode_label(mode: str) -> str:
        return prediction_mode_label(mode)

    @staticmethod
    def _format_storage(value: int | None) -> str:
        return "Size unavailable" if value is None else format_storage_bytes(value)

    @staticmethod
    def _checkpoint_size_comparison(
        without_deleted: int | None,
        with_deleted: int | None,
    ) -> str:
        if without_deleted is None or with_deleted is None:
            return "RWKV-SRS could not report both expected checkpoint sizes."
        difference = int(with_deleted) - int(without_deleted)
        percent = difference / int(without_deleted) * 100.0 if int(without_deleted) else 0.0
        return (
            f"Expected checkpoint without deleted history: {format_storage_bytes(without_deleted)}. "
            f"With deleted history: {format_storage_bytes(with_deleted)} "
            f"({format_storage_bytes(abs(difference))} and {abs(percent):.1f}% "
            f"{'larger' if difference >= 0 else 'smaller'})."
        )

    @staticmethod
    def _script_json(value: object) -> str:
        return (
            json.dumps(value, ensure_ascii=False)
            .replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )

    def _eval(self, script: str) -> None:
        if self._shutting_down or self.dialog._cleaned_up:
            return
        try:
            self.dialog.web.eval(script)
        except RuntimeError:
            return

    # ------------------------------------------------------------------
    # Small state helpers

    def _require_session(self) -> _WizardSession:
        if self.session is None:
            raise RuntimeError("The RWKV Setup Wizard is not open.")
        return self.session

    def _selected_process_mode(self) -> str:
        return str(
            self._require_session().working_config.get(
                PROCESS_MANY_MODE_CONFIG_KEY,
                PROCESS_MANY_FAST_MODE,
            )
        )

    def _selected_process_reviews_per_minute(self) -> float | None:
        session = self._require_session()
        result = session.process_result
        selected_mode = self._selected_process_mode()
        if result is not None:
            try:
                measurement = result.measurement(selected_mode)
            except KeyError:
                pass
            else:
                rate = measurement.items_per_second
                if rate is not None and math.isfinite(rate) and rate > 0:
                    return rate * 60.0

        # A curve-only setup without processing-GPU support deliberately skips
        # the meaningless hardware-choice screen. Its curve-cost test is still
        # a measured CPU Fast state build, so use that rate for the optional
        # accuracy-test estimate instead of claiming no estimate is available.
        curve_result = session.curve_result
        if curve_result is None or selected_mode != str(curve_result.mode):
            return None
        try:
            curve_rate = float(curve_result.measurement(True).reviews_per_minute)
        except (KeyError, TypeError, ValueError):
            return None
        return curve_rate if math.isfinite(curve_rate) and curve_rate > 0 else None

    def _manager_and_store(self):
        from ..runtime import manager_for_mw, store_for_mw

        return manager_for_mw(self._mw), store_for_mw(self._mw)

    def _input_context_for_review_data(self, review_data) -> RuntimeInputContext | None:
        generation = self._require_session().working_config.get(MODEL_GENERATION_CONFIG_KEY)
        return input_context_for_generation(review_data, generation)

    def _history_generation_kwargs(self) -> dict[str, str]:
        generation = configured_model_generation(self._require_session().working_config)
        return (
            {"model_generation": history_generation_for_model_generation(generation)}
            if model_generation_uses_exact_timestamps(generation)
            else {}
        )

    def _collect_v2o_comparison_data(self, col, store, *, include_deleted_reviews: bool):
        """v2o history loaded under one history policy.

        v3o reads the same history (v3o goal D21).
        """
        if not any(
            model_generation_uses_raw_collection(g) for g in self.generation_model_ids
        ):
            return None
        return load_review_data_from_collection(
            col, store, exclude_deleted_card_revlogs=not include_deleted_reviews,
            model_generation="v2o",
        )

    def _rwkv_busy(self) -> bool:
        manager, _store = self._manager_and_store()
        return bool(
            getattr(manager, "runtime_scope_active", False)
            or getattr(manager, "runtime_loaded", False)
            or getattr(manager, "save_in_progress", False)
        )


__all__ = ["SetupWizardController"]
