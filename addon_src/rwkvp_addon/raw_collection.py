"""The generations whose inputs RWKV-SRS derives from the raw collection.

v2o and v3o take the same raw revlog rows, card/deck catalog and frozen
day-rollover phase, and the add-on runs both on one path: the v2o modules
(``v2o_inputs``, ``v2o_history``, ``v2o_runtime``) keep their names for it
(v3o goal D6, D19). What differs between the two is in this table; code that
needs one of these values looks it up here rather than branching on a name.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .checkpoint_storage import RustCheckpointIdentityCounts
from .constants import V2O_MODEL_ID, V2O_MODEL_SHA256, V3O_MODEL_ID, V3O_MODEL_SHA256
from .model_generation import (
    MODEL_GENERATIONS,
    V2O_MODEL_GENERATION,
    V3O_MODEL_GENERATION,
    model_generation_uses_raw_collection,
    normalize_model_generation,
)

# The raw-collection input schema RWKV-SRS names for both models.
RAW_COLLECTION_INPUT_SCHEMA = "v2_xabdfhijklmn_card_summaries_166_v1"


@dataclass(frozen=True)
class RawCollectionModel:
    """One raw-collection generation's identity.

    ``model_version`` is RWKV-SRS's ``runtime.model_version``. ``model_sha256``
    pins every weight set the add-on offers for the generation, by model ID
    (the file's stem). ``required_native_api`` is the oldest RWKV-SRS native
    API that serves the generation. ``block_memory_bytes`` is what one creation
    block adds to an FP32 checkpoint (v3o's sixth state stream; 0 for v2o). Before
    a build nothing can count the blocks, so the size shown and the free-disk check
    expect ``expected_blocks_per_card`` per reviewed card (v3o goal D32, D33).
    ``machine_gpu_probe`` says whether RWKV-SRS's machine-level
    ``gpu_available(operation)`` checks everything the model's GPU kernels need;
    where it does not, GPU availability is asked of a runtime of the model (v3o
    goal D12).
    """

    generation: str
    model_version: str
    default_model_id: str
    model_sha256: Mapping[str, str]
    required_native_api: int
    block_memory_bytes: int = 0
    expected_blocks_per_card: float = 0.0
    machine_gpu_probe: bool = True
    input_schema: str = RAW_COLLECTION_INPUT_SCHEMA

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(self.model_sha256)

    def expected_block_bytes(
        self, counts: RustCheckpointIdentityCounts, state_precision: str
    ) -> int:
        """What the block memories will probably add to a checkpoint (v3o goal D32).

        RWKV-SRS counts the blocks of a built state, so before the first build it
        has none to count.
        """

        blocks = math.ceil(max(0, int(counts.card_count)) * self.expected_blocks_per_card)
        return blocks * self.block_memory_bytes // (2 if state_precision == "fp16" else 1)

    def model_identity(self, model_id: str) -> dict[str, Any]:
        """The manifest's binding of one weight set (v2o goal D5, v3o goal D8)."""

        return {
            "model_version": self.model_version,
            "model_id": str(model_id),
            "artifact_sha256": self.model_sha256.get(str(model_id)),
            "input_schema": self.input_schema,
        }


RAW_COLLECTION_MODELS: Mapping[str, RawCollectionModel] = {
    V2O_MODEL_GENERATION: RawCollectionModel(
        generation=V2O_MODEL_GENERATION,
        model_version="v2o",
        default_model_id=V2O_MODEL_ID,
        model_sha256=V2O_MODEL_SHA256,
        required_native_api=81,
    ),
    V3O_MODEL_GENERATION: RawCollectionModel(
        generation=V3O_MODEL_GENERATION,
        model_version="v3o",
        default_model_id=V3O_MODEL_ID,
        model_sha256=V3O_MODEL_SHA256,
        # API 83 is the first that runs v3o's current model: an API 82 build
        # would load these weights and compute the replaced model's memory
        # update on them (RWKV-SRS D37; v3o goal D28).
        required_native_api=83,
        # A block memory is the size of a note memory, 34,816 bytes in FP32
        # (the v3o goal's §3). Measured on the pin: 33,850 to 33,900 bytes per
        # block in an FP32 checkpoint, half in FP16.
        block_memory_bytes=34_816,
        # The 15 users of the model's reference bundle have 0.05 to 0.25 blocks with
        # memory per reviewed card, 0.144 in the median (D32). Not a rule: RWKV-SRS
        # makes the blocks (D9), and this only sizes the estimate people are shown.
        expected_blocks_per_card=0.15,
        # v3o's prediction kernel needs an eleventh storage buffer, which only
        # a v3o runtime's own gpu_available() checks (Stage 0, P4).
        machine_gpu_probe=False,
    ),
}
RAW_COLLECTION_MODEL_VERSIONS = frozenset(
    model.model_version for model in RAW_COLLECTION_MODELS.values()
)


def raw_collection_model(generation: object) -> RawCollectionModel:
    """The table entry of a raw-collection generation; ValueError for any other."""

    if not model_generation_uses_raw_collection(generation):
        raise ValueError(f"{generation!r} is not a raw-collection RWKV generation.")
    return RAW_COLLECTION_MODELS[normalize_model_generation(generation)]


def raw_collection_model_for_version(model_version: object) -> RawCollectionModel | None:
    """The entry whose RWKV-SRS ``model_version`` this is, or None."""

    for model in RAW_COLLECTION_MODELS.values():
        if model.model_version == model_version:
            return model
    return None


def is_raw_collection_model_version(model_version: object) -> bool:
    return model_version in RAW_COLLECTION_MODEL_VERSIONS


GPU_OPERATIONS = ("predict", "process")


def gpu_availability_by_generation(
    *,
    predict: bool,
    process: bool,
    runtime_probe: Callable[[str, str], bool],
) -> dict[str, tuple[bool, bool]]:
    """Each generation's GPU availability as (predict, process) (v3o goal D12).

    ``predict`` and ``process`` are RWKV-SRS's machine-level answers. They
    serve every generation whose kernels need nothing more of an adapter. A
    raw-collection model that needs more is asked through ``runtime_probe``
    (generation, operation), and only for an operation the machine itself
    can run on the GPU.
    """

    machine = {"predict": bool(predict), "process": bool(process)}
    result: dict[str, tuple[bool, bool]] = {}
    for generation in MODEL_GENERATIONS:
        model = RAW_COLLECTION_MODELS.get(generation)
        if model is None or model.machine_gpu_probe:
            result[generation] = (machine["predict"], machine["process"])
            continue
        predict_ok, process_ok = (
            machine[operation] and bool(runtime_probe(generation, operation))
            for operation in GPU_OPERATIONS
        )
        result[generation] = (predict_ok, process_ok)
    return result


__all__ = [
    "GPU_OPERATIONS",
    "RAW_COLLECTION_INPUT_SCHEMA",
    "RAW_COLLECTION_MODELS",
    "RAW_COLLECTION_MODEL_VERSIONS",
    "RawCollectionModel",
    "gpu_availability_by_generation",
    "is_raw_collection_model_version",
    "raw_collection_model",
    "raw_collection_model_for_version",
]
