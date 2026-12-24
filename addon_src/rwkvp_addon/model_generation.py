from __future__ import annotations

from dataclasses import dataclass
from typing import Any

V1_MODEL_GENERATION = "v1"
V2O_MODEL_GENERATION = "v2o"
V3O_MODEL_GENERATION = "v3o"
# Fallback for unknown, retired or legacy values: it stays v1 so a stale value can
# never silently select a model whose state the profile does not have. A removed
# generation is the exception: see REMOVED_MODEL_GENERATIONS.
DEFAULT_MODEL_GENERATION = V1_MODEL_GENERATION
# Fresh installations start on v3o (user decision D31 of the v3o goal; v2o until
# then). Existing installations keep the generation they were using; see
# addon_config. config.json names the same generation and its default model; a
# test keeps the two in step.
FRESH_INSTALL_MODEL_GENERATION = V3O_MODEL_GENERATION
# Display order: v1, v2o, v3o.
MODEL_GENERATIONS = (
    V1_MODEL_GENERATION,
    V2O_MODEL_GENERATION,
    V3O_MODEL_GENERATION,
)
# Generations the add-on no longer has, by every name a saved setting may give
# them, with the folder their checkpoints used. A saved setting naming one selects
# FRESH_INSTALL_MODEL_GENERATION, so that one constant decides where their users
# go (user decision, 2026-12-10, when v5o was removed). Their state is never read;
# generation_removal deletes it.
V5O_REMOVED_MODEL_GENERATION = "v5o"
REMOVED_MODEL_GENERATIONS = {
    "v5o": V5O_REMOVED_MODEL_GENERATION,
    "v5": V5O_REMOVED_MODEL_GENERATION,
}
REMOVED_MODEL_GENERATION_STORAGE_SUBDIRECTORIES = {V5O_REMOVED_MODEL_GENERATION: "v5"}


@dataclass(frozen=True)
class ModelGenerationCapabilities:
    """What a generation supports; branch on these, never on generation names.

    ``exact_timestamps``: integer-millisecond query/answer/Live clocks with a
    durable rollover phase. ``raw_collection``: RWKV-SRS derives every input from
    raw revlog rows plus an incrementally updated card/deck catalog (v2o and
    v3o, which share one path in the add-on: v3o goal D6; what differs between
    them is in ``raw_collection.RAW_COLLECTION_MODELS``).
    """

    label: str
    storage_subdirectory: str
    curves: bool = False
    deleted_card_history: bool = True
    exact_timestamps: bool = False
    raw_collection: bool = False
    behavior_lab: bool = False
    review_tail_context: bool = False
    filtered_review_normalization: bool = True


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
    # v2o's inputs and capabilities plus a stream of creation blocks, which
    # RWKV-SRS derives from the cards table itself (v3o goal D9, D11).
    V3O_MODEL_GENERATION: ModelGenerationCapabilities(
        "v3o",
        "v3o",
        exact_timestamps=True,
        raw_collection=True,
        filtered_review_normalization=False,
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


def removed_model_generation(value: Any) -> str | None:
    """The removed generation a saved value names (``"v5o"`` for v5o or v5), else None."""

    return REMOVED_MODEL_GENERATIONS.get(str(value or "").strip().casefold())


def normalize_model_generation(value: Any) -> str:
    """Return the canonical internal RWKV model generation.

    ``v2`` and ``v3`` are accepted as hand-edited-config aliases; persisted
    configuration uses RWKV-SRS's public ``v2o``/``v3o`` names. A removed
    generation selects the one fresh installations start on. Unknown values
    retain the safe, release-compatible v1 default. A stored configuration of the
    retired, unrelated earlier v2o is recognized by its model ID in addon_config.
    """

    normalized = str(value or "").strip().casefold()
    if normalized in {"v2", V2O_MODEL_GENERATION}:
        return V2O_MODEL_GENERATION
    if normalized in {"v3", V3O_MODEL_GENERATION}:
        return V3O_MODEL_GENERATION
    if removed_model_generation(normalized) is not None:
        return FRESH_INSTALL_MODEL_GENERATION
    return V1_MODEL_GENERATION


def model_generation_uses_v2o(value: Any) -> bool:
    """v2o alone, never v3o: for rules that are about v2o's own history.

    Code that means "RWKV-SRS derives the inputs from the raw collection" asks
    ``model_generation_uses_raw_collection`` (v3o goal D6).
    """

    return normalize_model_generation(value) == V2O_MODEL_GENERATION


def model_generation_uses_v3o(value: Any) -> bool:
    return normalize_model_generation(value) == V3O_MODEL_GENERATION


def model_generation_uses_exact_timestamps(value: Any) -> bool:
    return model_generation_capabilities(value).exact_timestamps


def model_generation_uses_raw_collection(value: Any) -> bool:
    return model_generation_capabilities(value).raw_collection


def history_generation_for_model_generation(value: Any) -> str:
    """The review-history format a generation reads (``ReviewData.history_generation``).

    v3o reads v2o's rows, so both load v2o's format (v3o goal D21); v1 reads
    its own.
    """

    generation = normalize_model_generation(value)
    return V2O_MODEL_GENERATION if model_generation_uses_raw_collection(generation) else generation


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


__all__ = [
    "DEFAULT_MODEL_GENERATION",
    "FRESH_INSTALL_MODEL_GENERATION",
    "MODEL_GENERATIONS",
    "MODEL_GENERATION_CAPABILITIES",
    "ModelGenerationCapabilities",
    "REMOVED_MODEL_GENERATIONS",
    "REMOVED_MODEL_GENERATION_STORAGE_SUBDIRECTORIES",
    "V1_MODEL_GENERATION",
    "V2O_MODEL_GENERATION",
    "V3O_MODEL_GENERATION",
    "V5O_REMOVED_MODEL_GENERATION",
    "history_generation_for_model_generation",
    "model_generation_label",
    "model_generation_capabilities",
    "model_generation_evaluation_incompatibility",
    "compatible_evaluation_generations",
    "model_generation_supports_behavior_lab",
    "model_generation_supports_curves",
    "model_generation_supports_filtered_review_normalization",
    "model_generation_supports_review_tail_context",
    "model_generation_uses_exact_timestamps",
    "model_generation_uses_raw_collection",
    "model_generation_uses_v2o",
    "model_generation_uses_v3o",
    "normalize_model_generation",
    "removed_model_generation",
]
