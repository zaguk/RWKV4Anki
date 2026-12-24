"""Generation-aware timestamp context without importing the native runtime."""

from .model_generation import model_generation_uses_raw_collection, normalize_model_generation
from .review_rows import ReviewData
from .v2o_inputs import V2oInputContext

RuntimeInputContext = V2oInputContext


def input_context_for_generation(
    review_data: ReviewData,
    generation: object,
    *,
    rollover_phase_ms: int | None = None,
) -> RuntimeInputContext | None:
    """The generation's own native input context; v1 needs none.

    ``rollover_phase_ms`` is v2o's frozen durable phase (D9), and v3o's, which
    reads the same inputs (v3o goal D6).
    """

    selected = normalize_model_generation(generation)
    if model_generation_uses_raw_collection(selected):
        return V2oInputContext.from_review_data(
            review_data, rollover_phase_ms=rollover_phase_ms,
        )
    return None
