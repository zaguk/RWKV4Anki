from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

V1_MODEL_GENERATION = "v1"
V2O_MODEL_GENERATION = "v2o"
V5O_MODEL_GENERATION = "v5o"
# Fallback for unknown, retired or legacy values: it stays v1 so a stale value can
# never silently select a model whose state the profile does not have.
DEFAULT_MODEL_GENERATION = V1_MODEL_GENERATION
# Fresh installations start on v2o (user decision D2 of the v2o goal). Existing
# configurations keep their saved generation; see addon_config.
FRESH_INSTALL_MODEL_GENERATION = V2O_MODEL_GENERATION
# Display order: v1, v2o, v5o.
MODEL_GENERATIONS = (V1_MODEL_GENERATION, V2O_MODEL_GENERATION, V5O_MODEL_GENERATION)


@dataclass(frozen=True)
class ModelGenerationCapabilities:
    """What a generation supports; branch on these, never on generation names.

    ``exact_timestamps``: integer-millisecond query/answer/Live clocks with a
    durable rollover phase. ``raw_collection``: RWKV-SRS derives every input from
    raw revlog rows plus an incrementally updated card/deck catalog (v2o).
    ``retained_catalog``: an immutable retained catalog whose changes require an
    atomic full reconstruction (v5o). ``deprecated``: the generation still works
    and will be removed in a future release. Every place that offers it as a
    choice says so, and Guided Setup offers it only to someone already using it.
    """

    label: str
    storage_subdirectory: str
    curves: bool = False
    deleted_card_history: bool = True
    exact_timestamps: bool = False
    raw_collection: bool = False
    retained_catalog: bool = False
    behavior_lab: bool = False
    review_tail_context: bool = False
    filtered_review_normalization: bool = True
    deprecated: bool = False


# One compatibility policy for settings and cross-generation evaluation. Native
# row formats remain generation-specific even when the evaluation settings match.
MODEL_GENERATION_CAPABILITIES = {
    V1_MODEL_GENERATION: ModelGenerationCapabilities(
        "v1",
        "v1",
        curves=True,
        behavior_lab=True,
        review_tail_context=True,
    ),
    V2O_MODEL_GENERATION: ModelGenerationCapabilities(
        "v2o",
        "v2o",
        exact_timestamps=True,
        raw_collection=True,
        filtered_review_normalization=False,
    ),
    V5O_MODEL_GENERATION: ModelGenerationCapabilities(
        "v5o",
        "v5",
        exact_timestamps=True,
        retained_catalog=True,
        deprecated=True,
    ),
}


def model_generation_capabilities(value: Any) -> ModelGenerationCapabilities:
    return MODEL_GENERATION_CAPABILITIES[normalize_model_generation(value)]


def model_generation_evaluation_incompatibility(
    value: str,
    *,
    prediction_mode: str,
    include_deleted_reviews: bool,
) -> str | None:
    """Explain why a generation cannot use the active training/evaluation policy."""
    if value not in MODEL_GENERATIONS:
        return "Unsupported RWKV generation."
    capabilities = model_generation_capabilities(value)
    if prediction_mode not in {"per_review", "predict_ahead"}:
        return "Unsupported RWKV evaluation mode."
    if prediction_mode == "predict_ahead" and not capabilities.curves:
        return f"{capabilities.label} does not support Curve evaluation."
    if include_deleted_reviews and not capabilities.deleted_card_history:
        return f"{capabilities.label} cannot include deleted-card history."
    return None


def compatible_evaluation_generations(
    active_generation: str,
    *,
    prediction_mode: str,
    include_deleted_reviews: bool,
) -> tuple[str, ...]:
    settings = dict(
        prediction_mode=prediction_mode,
        include_deleted_reviews=include_deleted_reviews,
    )
    if model_generation_evaluation_incompatibility(active_generation, **settings):
        return ()
    return tuple(
        generation
        for generation in MODEL_GENERATIONS
        if generation != active_generation
        and model_generation_evaluation_incompatibility(generation, **settings) is None
    )


def normalize_model_generation(value: Any) -> str:
    """Return the canonical internal RWKV model generation.

    ``v2`` and ``v5`` are accepted as hand-edited-config aliases; persisted
    configuration uses RWKV-SRS's public ``v2o``/``v5o`` names. Unknown values
    retain the safe, release-compatible v1 default. A stored configuration of the
    retired, unrelated earlier v2o is recognized by its model ID in addon_config.
    """

    normalized = str(value or "").strip().casefold()
    if normalized in {"v5", V5O_MODEL_GENERATION}:
        return V5O_MODEL_GENERATION
    if normalized in {"v2", V2O_MODEL_GENERATION}:
        return V2O_MODEL_GENERATION
    return V1_MODEL_GENERATION


def model_generation_uses_v5o(value: Any) -> bool:
    return normalize_model_generation(value) == V5O_MODEL_GENERATION


def model_generation_uses_v2o(value: Any) -> bool:
    return normalize_model_generation(value) == V2O_MODEL_GENERATION


def model_generation_uses_exact_timestamps(value: Any) -> bool:
    return model_generation_capabilities(value).exact_timestamps


def model_generation_uses_raw_collection(value: Any) -> bool:
    return model_generation_capabilities(value).raw_collection


def model_generation_uses_retained_catalog(value: Any) -> bool:
    return model_generation_capabilities(value).retained_catalog


def model_generation_supports_curves(value: Any) -> bool:
    return model_generation_capabilities(value).curves


def model_generation_supports_behavior_lab(value: Any) -> bool:
    return model_generation_capabilities(value).behavior_lab


def model_generation_supports_review_tail_context(value: Any) -> bool:
    return model_generation_capabilities(value).review_tail_context


def model_generation_supports_filtered_review_normalization(value: Any) -> bool:
    return model_generation_capabilities(value).filtered_review_normalization


def model_generation_label(value: Any) -> str:
    return model_generation_capabilities(value).label


def model_generation_is_deprecated(value: Any) -> bool:
    return model_generation_capabilities(value).deprecated


def generations_offered_for_comparison(
    generations: Iterable[Any], *, in_use: Iterable[Any]
) -> tuple[str, ...]:
    """The generations a comparison or Guided Setup offers, in the given order.

    A deprecated generation is among them only when it is one of ``in_use``:
    the generation someone already uses or has selected. Comparisons present a
    winner, so otherwise they would point other people at it.
    """

    used = {normalize_model_generation(value) for value in in_use}
    return tuple(
        generation
        for generation in generations
        if not model_generation_is_deprecated(generation)
        or normalize_model_generation(generation) in used
    )


def model_generation_choice_label(value: Any) -> str:
    """The label wherever a generation is offered as a choice or a candidate.

    Messages about a generation keep ``model_generation_label``.
    """

    capabilities = model_generation_capabilities(value)
    return f"{capabilities.label} (deprecated)" if capabilities.deprecated else capabilities.label


def model_generation_deprecation_notice(value: Any, *, in_settings: bool = False) -> str | None:
    """What someone using a deprecated generation needs to know; None for the others.

    The replacement named is the generation fresh installations start on.
    ``in_settings`` is the note under the RWKV Generation setting itself, which
    need not say where that setting is.
    """

    capabilities = model_generation_capabilities(value)
    if not capabilities.deprecated:
        return None
    replacement = model_generation_label(FRESH_INSTALL_MODEL_GENERATION)
    where = "here" if in_settings else "under RWKV > Settings > Advanced > RWKV Generation"
    return (
        f"RWKV {capabilities.label} is deprecated and will be removed in a future release. "
        f"It keeps working until then. To switch, choose {replacement} {where}. "
        f"{replacement} uses its own checkpoint, which has to be built once from your "
        "review history."
    )


__all__ = [
    "DEFAULT_MODEL_GENERATION",
    "FRESH_INSTALL_MODEL_GENERATION",
    "MODEL_GENERATIONS",
    "MODEL_GENERATION_CAPABILITIES",
    "ModelGenerationCapabilities",
    "V1_MODEL_GENERATION",
    "V2O_MODEL_GENERATION",
    "V5O_MODEL_GENERATION",
    "generations_offered_for_comparison",
    "model_generation_label",
    "model_generation_capabilities",
    "model_generation_choice_label",
    "model_generation_deprecation_notice",
    "model_generation_is_deprecated",
    "model_generation_evaluation_incompatibility",
    "compatible_evaluation_generations",
    "model_generation_supports_behavior_lab",
    "model_generation_supports_curves",
    "model_generation_supports_filtered_review_normalization",
    "model_generation_supports_review_tail_context",
    "model_generation_uses_exact_timestamps",
    "model_generation_uses_raw_collection",
    "model_generation_uses_retained_catalog",
    "model_generation_uses_v2o",
    "model_generation_uses_v5o",
    "normalize_model_generation",
]
