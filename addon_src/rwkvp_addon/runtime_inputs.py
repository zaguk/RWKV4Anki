"""Generation-aware timestamp context without importing the native runtime."""

from .model_generation import V2O_MODEL_GENERATION, V5O_MODEL_GENERATION, normalize_model_generation
from .review_rows import ReviewData
from .v2o_inputs import V2oInputContext
from .v5o_review_rows import V5oInputContext

RuntimeInputContext = V5oInputContext | V2oInputContext


def input_context_for_generation(
    review_data: ReviewData,
    generation: object,
    *,
    rollover_phase_ms: int | None = None,
) -> RuntimeInputContext | None:
    """The generation's own native input context; v1 needs none.

    ``rollover_phase_ms`` is v2o's frozen durable phase (D9). It is ignored for
    v5o, whose phase the manager substitutes from its own manifest binding.
    """

    selected = normalize_model_generation(generation)
    if selected == V5O_MODEL_GENERATION:
        return V5oInputContext.from_review_data(review_data)
    if selected == V2O_MODEL_GENERATION:
        return V2oInputContext.from_review_data(
            review_data, rollover_phase_ms=rollover_phase_ms,
        )
    return None
