from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .raw_collection import is_raw_collection_model_version
from .review_schema import HISTORY_FINGERPRINT_FIELDS

RUST_CHECKPOINT_MAGIC = b"RWKVPCPUBINCHK1"
CURRENT_RUST_CHECKPOINT_STORAGE_VERSION = 2
RECOGNIZED_RUST_CHECKPOINT_STORAGE_VERSIONS = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
# Containers holding FP16 card/note tensors: v1 (5), v2o (8), v3o (10, whose
# block memories are rounded too) and RWKV-SRS's v5o (6), which the add-on no
# longer reads. v3o's FP32 container is 9.
FP16_RUST_CHECKPOINT_STORAGE_VERSIONS = frozenset({5, 6, 8, 10})
HISTORY_FINGERPRINT_VERSION = 1
HISTORY_FINGERPRINT_ALGORITHM = "sha256-chain"
HISTORY_FINGERPRINT_CANONICALIZATION = "rwkv-p-review-v1"
# v2o's fingerprint (version 2, RWKV-SRS 0.1.2) holds two SHA-256 chains: one over
# the raw revlog rows the state processed and one over the note, deck and preset
# each of those reviews was processed under. RWKV-SRS computes both natively, so
# the add-on has no chain of its own for v2o: its history checks always go
# through RWKV-SRS, with the collection's cards and decks. Version 1, written by
# development builds before 0.1.2, covered the rows only; RWKV-SRS refuses it.
V2O_HISTORY_FINGERPRINT_VERSION = 2
def _native_check_only(model_version: str) -> str:
    """v2o's and v3o's histories are compared by RWKV-SRS alone (v3o goal D10)."""

    return (
        f"A {model_version} review history is compared by RWKV-SRS, which also compares "
        "the collection's cards and decks; the add-on has no check of its own for it."
    )
INITIAL_HISTORY_DIGEST = "0" * 64


_HISTORY_INTEGER_FIELDS = frozenset(
    {
        "review_id",
        "card_id",
        "note_id",
        "deck_id",
        "preset_id",
        "rating",
        "state",
    }
)
_HISTORY_FLOAT_FIELDS = frozenset(
    {
        "day_offset",
        "elapsed_days",
        "elapsed_seconds",
        "duration",
    }
)


class CheckpointMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class RustCheckpointMetadata:
    storage_version: int
    values: dict[str, Any]

    @property
    def state_precision(self) -> str:
        return "fp16" if self.storage_version in FP16_RUST_CHECKPOINT_STORAGE_VERSIONS else "fp32"

    @property
    def model_identity(self) -> Mapping[str, Any]:
        identity = self.values.get("model_identity")
        return identity if isinstance(identity, Mapping) else {}

    @property
    def processed_review_count(self) -> int:
        return int(self.values.get("processed_review_count", 0))

    @property
    def last_review_id(self) -> int | None:
        value = self.values.get("last_review_id")
        return None if value is None else int(value)

    @property
    def history_fingerprint(self) -> Mapping[str, Any] | None:
        value = self.values.get("history_fingerprint")
        return value if isinstance(value, Mapping) else None

    @property
    def model_version(self) -> str:
        identity = self.values.get("model_identity")
        if not isinstance(identity, Mapping):
            return "v1"
        value = identity.get("model_version", "v1")
        return str(value)


def read_rust_checkpoint_metadata(path: str | Path) -> RustCheckpointMetadata:
    checkpoint_path = Path(path)
    try:
        with checkpoint_path.open("rb") as handle:
            magic = handle.read(len(RUST_CHECKPOINT_MAGIC))
            if magic != RUST_CHECKPOINT_MAGIC:
                raise CheckpointMetadataError("Unsupported Rust checkpoint magic.")
            version_bytes = handle.read(4)
            if len(version_bytes) != 4:
                raise CheckpointMetadataError("Rust checkpoint version is truncated.")
            storage_version = int.from_bytes(version_bytes, "little")
            if storage_version not in RECOGNIZED_RUST_CHECKPOINT_STORAGE_VERSIONS:
                raise CheckpointMetadataError(
                    f"Unsupported Rust checkpoint storage version {storage_version}."
                )
            metadata_length_bytes = handle.read(8)
            if len(metadata_length_bytes) != 8:
                raise CheckpointMetadataError("Rust checkpoint metadata length is truncated.")
            metadata_length = int.from_bytes(metadata_length_bytes, "little")
            metadata_bytes = handle.read(metadata_length)
            if len(metadata_bytes) != metadata_length:
                raise CheckpointMetadataError("Rust checkpoint metadata is truncated.")
    except OSError as exc:
        raise CheckpointMetadataError(f"Could not read Rust checkpoint metadata: {exc}") from exc

    try:
        values = json.loads(metadata_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointMetadataError("Rust checkpoint metadata is not valid JSON.") from exc
    if not isinstance(values, dict):
        raise CheckpointMetadataError("Rust checkpoint metadata must be an object.")
    if values.get("format") not in {None, "rwkv-p-rust-checkpoint-v1"}:
        raise CheckpointMetadataError(
            f"Unexpected Rust checkpoint format: {values.get('format')!r}."
        )
    expected_storage_format = f"rwkv-p-rust-checkpoint-bin-v{storage_version}"
    if values.get("storage_format") != expected_storage_format:
        raise CheckpointMetadataError(
            f"Unexpected Rust checkpoint storage format: {values.get('storage_format')!r}."
        )
    expected_precision = (
        "fp16" if storage_version in FP16_RUST_CHECKPOINT_STORAGE_VERSIONS else "fp32"
    )
    if values.get("state_precision", "fp32") != expected_precision:
        raise CheckpointMetadataError("Checkpoint precision differs from its binary container.")
    return RustCheckpointMetadata(storage_version=storage_version, values=values)


def v2o_checkpoint_predates_catalog_fingerprint(metadata: RustCheckpointMetadata) -> bool:
    """Whether a v2o checkpoint was written before RWKV-SRS 0.1.2.

    Such a file records nothing about the notes, decks and presets its reviews
    were processed under. RWKV-SRS refuses to check or load it and asks for a
    rebuild. No released add-on wrote one; development bundles did.
    """

    if metadata.model_version != "v2o":
        return False
    fingerprint = metadata.history_fingerprint
    return fingerprint is None or fingerprint.get("version") != V2O_HISTORY_FINGERPRINT_VERSION


def checkpoint_history_is_consistent(
    metadata: RustCheckpointMetadata,
    rows: Iterable[Mapping[str, Any]],
) -> bool:
    expected = metadata.history_fingerprint
    if expected is None:
        raise CheckpointMetadataError(
            "The checkpoint does not contain a review-history fingerprint."
        )
    model_version = metadata.model_version
    if is_raw_collection_model_version(model_version):
        raise CheckpointMetadataError(_native_check_only(model_version))
    _validate_history_fingerprint(expected, model_version=model_version)
    actual = history_fingerprint(
        rows,
        limit=int(expected["processed_review_count"]),
        model_version=model_version,
    )
    return all(
        actual[key] == expected.get(key)
        for key in ("digest", "processed_review_count", "last_review_id")
    )


def history_fingerprint(
    rows: Iterable[Mapping[str, Any]],
    *,
    limit: int,
    model_version: str = "v1",
) -> dict[str, Any]:
    version, canonicalization, fields, _integers, _floats = _history_schema(model_version)
    digest = INITIAL_HISTORY_DIGEST
    count = 0
    last_review_id: int | None = None
    for row in rows:
        if count >= int(limit):
            break
        digest = _chain_digest(digest, row, model_version=model_version)
        count += 1
        last_review_id = _canonical_int(row["review_id"], "review_id")
    return {
        "version": version,
        "algorithm": HISTORY_FINGERPRINT_ALGORITHM,
        "canonicalization": canonicalization,
        "fields": list(fields),
        "last_review_id": last_review_id,
        "processed_review_count": count,
        "digest": digest,
    }


def _validate_history_fingerprint(
    value: Mapping[str, Any],
    *,
    model_version: str = "v1",
) -> None:
    version, canonicalization, fields, _integers, _floats = _history_schema(model_version)
    expected = {
        "version": version,
        "algorithm": HISTORY_FINGERPRINT_ALGORITHM,
        "canonicalization": canonicalization,
        "fields": list(fields),
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise CheckpointMetadataError(
                f"Unsupported history fingerprint {key}: "
                f"expected {expected_value!r}, got {value.get(key)!r}."
            )
    try:
        processed_count = int(value["processed_review_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointMetadataError(
            "History fingerprint has an invalid processed-review count."
        ) from exc
    if processed_count < 0:
        raise CheckpointMetadataError(
            "History fingerprint processed-review count must not be negative."
        )
    digest = value.get("digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise CheckpointMetadataError("History fingerprint digest is invalid.")
    try:
        bytes.fromhex(digest)
    except ValueError as exc:
        raise CheckpointMetadataError("History fingerprint digest is invalid.") from exc


def _chain_digest(
    previous_digest: str,
    row: Mapping[str, Any],
    *,
    model_version: str = "v1",
) -> str:
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(previous_digest))
    digest.update(_canonical_review_bytes(row, model_version=model_version))
    return digest.hexdigest()


def _canonical_review_bytes(
    row: Mapping[str, Any],
    *,
    model_version: str = "v1",
) -> bytes:
    _version, _canonicalization, fields, integers, floats = _history_schema(model_version)
    missing = [field for field in fields if field not in row]
    if missing:
        raise CheckpointMetadataError(
            f"Review row is missing fingerprint fields: {', '.join(missing)}."
        )
    record = {
        field: _canonical_review_value(
            field,
            row[field],
            integer_fields=integers,
            float_fields=floats,
        )
        for field in fields
    }
    return json.dumps(
        record,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("ascii")


def _canonical_review_value(
    field: str,
    value: Any,
    *,
    integer_fields: frozenset[str] = _HISTORY_INTEGER_FIELDS,
    float_fields: frozenset[str] = _HISTORY_FLOAT_FIELDS,
) -> Any:
    value = value.item() if hasattr(value, "item") else value
    if _is_missing(value):
        return None
    if field in integer_fields:
        return _canonical_int(value, field)
    if field in float_fields:
        return _canonical_float(value, field)
    return value


def _history_schema(
    model_version: str,
) -> tuple[int, str, tuple[str, ...], frozenset[str], frozenset[str]]:
    if is_raw_collection_model_version(model_version):
        raise CheckpointMetadataError(_native_check_only(model_version))
    if model_version == "v1":
        return (
            HISTORY_FINGERPRINT_VERSION,
            HISTORY_FINGERPRINT_CANONICALIZATION,
            HISTORY_FINGERPRINT_FIELDS,
            _HISTORY_INTEGER_FIELDS,
            _HISTORY_FLOAT_FIELDS,
        )
    raise CheckpointMetadataError(f"Unsupported RWKV model version: {model_version!r}.")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if type(value).__name__ in {"NAType", "NaTType"}:
        return True
    return isinstance(value, numbers.Real) and math.isnan(float(value))


def _canonical_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        parsed = float(value)
        if math.isfinite(parsed) and parsed.is_integer():
            return int(parsed)
    raise CheckpointMetadataError(
        f"Review fingerprint field {field!r} must be an integer or missing."
    )


def _canonical_float(value: Any, field: str) -> float:
    if isinstance(value, numbers.Real):
        parsed = float(value)
        if math.isfinite(parsed):
            return parsed
    raise CheckpointMetadataError(
        f"Review fingerprint field {field!r} must be a finite number or missing."
    )
