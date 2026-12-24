"""v2o raw-collection inputs: revlog rows, the card/deck catalog and availability.

v2o (RWKV-SRS ``model_version == "v2o"``) derives every model input natively from
raw Anki revlog rows, the current card/deck catalog and a day-rollover phase. The
add-on therefore passes raw integers only: never v1 elapsed fields, learning-trim
results or filtered-review normalization (v2o goal D6, D11).

``ReviewData.rows`` for v2o holds every revlog row with ease 1-4 in id order, cram
rows included, so it stays one-to-one with the rows RWKV-SRS processes. Cram rows
(filtered type 3 with factor 0) are never model rows: their predictions are always
``None`` and they do not advance the per-card review metadata used by metrics.

v3o (RWKV-SRS ``model_version == "v3o"``) reads exactly these inputs; RWKV-SRS
derives its creation blocks from the cards table itself. The module keeps its v2o
names for the path both share (v3o goal D6, D9, D19).
"""

from __future__ import annotations

import hashlib
import struct
import sys
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .review_rows import CardInfo, DeckInfo, LastReviewInfo, ReviewData
from .timestamp_context import MILLISECONDS_PER_DAY, rollover_phase_ms_from_next_day_at

V2O_REVLOG_FIELDS = ("id", "cid", "ease", "time", "type", "factor")
V2O_QUERY_FIELDS = ("card_id", "target_timestamp_ms")
ANKI_REVLOG_KIND_LEARNING = 0
ANKI_REVLOG_KIND_FILTERED = 3
_RAW_RECORD = struct.Struct("<6q")
_CATALOG_HEADER = struct.Struct("<8sQQQ")
_CATALOG_CARD = struct.Struct("<qqq")
_CATALOG_DECK = struct.Struct("<qqq?")
_CATALOG_DELETED = struct.Struct("<q")
_CATALOG_MAGIC = b"RWKV2OC1"
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_V2O_EASE_ERROR = "v2o receives only revlog rows with ease 1-4 (v2o goal D6)"
# RWKV-SRS adds 10 ms to an answer time before taking its logarithm.
_MAX_ANSWER_TIME_MS = _I64_MAX - 10


def exact_i64(value: Any, name: str) -> int:
    if type(value) is bool or not isinstance(value, int):
        if hasattr(value, "__index__") and not isinstance(value, bool | float):
            value = int(value.__index__())
        else:
            raise TypeError(f"{name} must be an exact integer, not {type(value).__name__}")
    if not _I64_MIN <= value <= _I64_MAX:
        raise OverflowError(f"{name} must fit a signed 64-bit integer")
    return int(value)


def _phase(value: Any) -> int:
    result = exact_i64(value, "rollover_phase_ms")
    if not 0 <= result < MILLISECONDS_PER_DAY:
        raise ValueError("rollover_phase_ms must be in [0, 86400000)")
    return result


def is_v2o_input_revlog(ease: int) -> bool:
    """Rows passed to v2o: every rated button 1-4, cram included (D6)."""

    return 1 <= int(ease) <= 4


def is_v2o_counted_revlog(review_id: int, card_id: int, ease: int) -> bool:
    """Rows RWKV-SRS takes as reviews: rated, with a positive revlog ID and card ID.

    Both IDs are creation times in milliseconds, so Anki cannot have written a
    rated row with one at or below zero. RWKV-SRS ignores such a row exactly as
    it ignores an ease-0 row (its D40, since 0.1.2): the row is passed and
    counted in the history, yields no prediction and changes no state. Every
    mirror of RWKV-SRS's row rules here applies the same test.
    """

    return 1 <= ease <= 4 and review_id > 0 and card_id > 0


def is_v2o_cram(ease: int, review_kind: int, ease_factor: int) -> bool:
    """Anki's cramming entry: a filtered-deck review without rescheduling."""

    return (
        is_v2o_input_revlog(ease)
        and int(review_kind) == ANKI_REVLOG_KIND_FILTERED
        and int(ease_factor) == 0
    )


def is_v2o_model_row(row: Mapping[str, Any]) -> bool:
    """A rated row that may receive a prediction; cram rows never do."""

    ease = int(row.get("button_chosen", row.get("rating", 0)))
    return is_v2o_counted_revlog(
        int(row["review_id"]), int(row["card_id"]), ease
    ) and not is_v2o_cram(
        ease, int(row["review_kind"]), int(row["ease_factor"])
    )


def v2o_revlog_row(row: Mapping[str, Any]) -> dict[str, int]:
    """One raw revlog row from an add-on row (or an already raw mapping)."""

    if "cid" in row and "ease" in row:
        values = {field: exact_i64(row[field], field) for field in V2O_REVLOG_FIELDS}
    else:
        values = {
            "id": exact_i64(row["review_id"], "review_id"),
            "cid": exact_i64(row["card_id"], "card_id"),
            "ease": exact_i64(row.get("button_chosen", row.get("rating")), "ease"),
            "time": exact_i64(row["taken_millis"], "taken_millis"),
            "type": exact_i64(row["review_kind"], "review_kind"),
            "factor": exact_i64(row["ease_factor"], "ease_factor"),
        }
    if not is_v2o_input_revlog(values["ease"]):
        raise ValueError(_V2O_EASE_ERROR)
    return values


def iter_v2o_raw_values(rows: Sequence[Mapping[str, Any]]) -> Iterator[tuple[int, ...]]:
    """Yield ``(id, cid, ease, time, type, factor)`` for each row, in order."""

    fast = getattr(rows, "iter_v2o_raw_values", None)
    if callable(fast):
        yield from fast()
        return
    for row in rows:
        raw = v2o_revlog_row(row)
        yield tuple(raw[field] for field in V2O_REVLOG_FIELDS)


class V2oRevlogRowError(ValueError):
    """A review-log row v2o cannot take; the message tells the user what to do."""


def _answer_time_error(review_id: int, time: int) -> V2oRevlogRowError | None:
    """RWKV-SRS refuses a negative or unrepresentable answer time (its R6).

    v2o takes the review log as it is (no clamp, v2o goal D6), so one such row
    would fail every build with a native error. Anki's Check Database clamps
    answer times to 0..2,147,483,647 ms, which is what the message asks for.
    """

    if 0 <= time <= _MAX_ANSWER_TIME_MS:
        return None
    return V2oRevlogRowError(
        f"Review {review_id} in Anki's review log has an answer time that RWKV v2o "
        f"cannot use ({time} ms). Run Tools > Check Database in Anki, which repairs "
        "such entries, and then rebuild the RWKV checkpoint."
    )


def v2o_day_boundary_regroups_reviews(
    rows: Sequence[Mapping[str, Any]],
    *,
    saved_phase_ms: int,
    current_phase_ms: int,
) -> bool:
    """Whether a moved start of day puts some answers on another day than the rest.

    This is v1's rule for the same event. v1's day numbers come from Anki's
    current cutoff and are part of its history fingerprint, so its checkpoint
    counts as inconsistent exactly when some processed review changes its day
    relative to the others. v2o's days come from the phase saved in the
    checkpoint, and only a rebuild adopts another one.

    With ``day(t) = (t - phase) // day``, moving the phase forward by ``gap``
    lowers the day of every review whose time since the saved boundary is
    below ``gap`` and of no other. The grouping of reviews into days changes
    when the answers are not all on one side.
    """

    saved = int(saved_phase_ms)
    gap = (int(current_phase_ms) - saved) % MILLISECONDS_PER_DAY
    if gap == 0:
        return False
    columns = getattr(rows, "v2o_raw_columns", None)
    if callable(columns):
        ids, cards, eases, *_rest = columns()
        answers: Iterator[tuple[int, int, int]] = zip(ids, cards, eases, strict=True)
    else:
        answers = (values[:3] for values in iter_v2o_raw_values(rows))
    first_side: bool | None = None
    for review_id, card_id, ease in answers:
        if not (1 <= ease <= 4 and review_id > 0 and card_id > 0):
            continue  # only an answer has a day in the model's history (is_v2o_counted_revlog)
        side = (review_id - saved) % MILLISECONDS_PER_DAY < gap
        if first_side is None:
            first_side = side
        elif side != first_side:
            return True
    return False


def pack_v2o_revlog_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Little-endian int64 rows for ``V2oReviewBatch.from_buffer(kind="revlog")``."""

    columns = getattr(rows, "v2o_raw_columns", None)
    if callable(columns):
        return _pack_v2o_revlog_columns(columns())
    buffer = bytearray()
    for values in iter_v2o_raw_values(rows):
        if not is_v2o_input_revlog(values[2]):
            raise ValueError(_V2O_EASE_ERROR)
        error = _answer_time_error(values[0], values[3])
        if error is not None:
            raise error
        buffer += _RAW_RECORD.pack(*values)
    return bytes(buffer)


def _pack_v2o_revlog_columns(columns: Sequence[array]) -> bytes:
    """Interleave six int64 columns into the same little-endian records."""

    eases = columns[2]
    if len(eases) and (min(eases) < 1 or max(eases) > 4):
        raise ValueError(_V2O_EASE_ERROR)
    times = columns[3]
    if len(times) and (min(times) < 0 or max(times) > _MAX_ANSWER_TIME_MS):
        raise next(
            error for error in map(_answer_time_error, columns[0], times) if error is not None
        )
    packed = array("q", bytes(_RAW_RECORD.size * len(eases)))
    for index, column in enumerate(columns):
        packed[index::len(columns)] = column
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def v2o_query_row(card_id: Any, target_timestamp_ms: Any) -> dict[str, int]:
    return {
        "card_id": exact_i64(card_id, "card_id"),
        "target_timestamp_ms": exact_i64(target_timestamp_ms, "target_timestamp_ms"),
    }


def pack_v2o_query_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Little-endian int64 ``(card_id, target_timestamp_ms)`` pairs for a query batch.

    A row's target is ``target_timestamp_ms`` when present, else ``review_id``.
    Plain ``int`` values take one typed-array pass; anything else (bool, NumPy
    scalars, floats) goes through ``exact_i64`` for the same errors as one row.
    """

    values: list[Any] = [0] * (2 * len(rows))
    values[0::2] = [row["card_id"] for row in rows]
    values[1::2] = [
        row["target_timestamp_ms"] if "target_timestamp_ms" in row else row["review_id"]
        for row in rows
    ]
    if values and set(map(type, values)) != {int}:
        names = ("card_id", "target_timestamp_ms")
        values = [exact_i64(value, names[index % 2]) for index, value in enumerate(values)]
    try:
        packed = array("q", values)
    except OverflowError:
        raise OverflowError("v2o query values must fit a signed 64-bit integer") from None
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def v2o_live_seed_row(row: Mapping[str, Any]) -> dict[str, int]:
    return {"card_id": exact_i64(row["card_id"], "card_id")}


@dataclass(frozen=True)
class V2oCatalogDelta:
    """Catalog changes to apply with ``update_catalog`` (v2o goal D8)."""

    cards: tuple[dict[str, int], ...] = ()
    decks: tuple[dict[str, int], ...] = ()
    deleted_card_ids: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.cards or self.decks or self.deleted_card_ids)

    @property
    def upserts(self) -> V2oCatalogDelta:
        return V2oCatalogDelta(self.cards, self.decks, ())

    @property
    def deletions(self) -> V2oCatalogDelta:
        return V2oCatalogDelta((), (), self.deleted_card_ids)


@dataclass(frozen=True)
class V2oCatalog:
    """The card/deck catalog RWKV-SRS v2o was last given.

    ``cards`` maps card ID to (note ID, home deck ID); ``decks`` maps deck ID to
    (preset ID, parent deck ID or ``None``). The durable checkpoint snapshot keeps
    this catalog so the next lease can diff it against the current collection.
    ``deleted_card_ids`` records cards that left the catalog after RWKV-SRS knew
    them: their rows stay part of v2o's history (D7).
    """

    cards: Mapping[int, tuple[int, int]]
    decks: Mapping[int, tuple[int, int | None]]
    deleted_card_ids: frozenset[int] = frozenset()

    @classmethod
    def from_tables(
        cls,
        cards: Mapping[int, CardInfo],
        decks: Mapping[int, DeckInfo],
    ) -> V2oCatalog:
        card_rows: dict[int, tuple[int, int]] = {}
        for card_id, card in cards.items():
            if card.note_id is None or card.deck_id is None:
                raise ValueError(f"v2o catalog card {card_id} lacks its note or home deck")
            card_rows[exact_i64(card_id, "card_id")] = (
                exact_i64(card.note_id, "note_id"),
                exact_i64(card.deck_id, "deck_id"),
            )
        deck_rows: dict[int, tuple[int, int | None]] = {}
        for deck_id, deck in decks.items():
            if deck.preset_id is None:
                # A deck without an options group has no decks row for v2o; its
                # cards take RWKV-SRS's shared missing-preset route.
                continue
            parent = None if not deck.parent_id else exact_i64(deck.parent_id, "parent_id")
            deck_rows[exact_i64(deck_id, "deck_id")] = (
                exact_i64(deck.preset_id, "preset_id"),
                parent,
            )
        return cls(card_rows, deck_rows)

    @classmethod
    def from_review_data(cls, review_data: ReviewData) -> V2oCatalog:
        return cls.from_tables(review_data.cards, review_data.decks)

    def with_deleted_card_ids(self, card_ids: Iterable[int]) -> V2oCatalog:
        deleted = (self.deleted_card_ids | {int(card_id) for card_id in card_ids}) - set(
            self.cards
        )
        return V2oCatalog(self.cards, self.decks, frozenset(deleted))

    def card_rows(self, card_ids: Iterable[int] | None = None) -> list[dict[str, int]]:
        selected = sorted(self.cards) if card_ids is None else sorted(set(card_ids))
        return [
            {"card_id": card_id, "note_id": self.cards[card_id][0],
             "deck_id": self.cards[card_id][1]}
            for card_id in selected
        ]

    def deck_rows(self, deck_ids: Iterable[int] | None = None) -> list[dict[str, int]]:
        selected = sorted(self.decks) if deck_ids is None else sorted(set(deck_ids))
        rows = []
        for deck_id in selected:
            preset, parent = self.decks[deck_id]
            row = {"deck_id": deck_id, "preset_id": preset}
            if parent is not None:
                row["parent_id"] = parent
            rows.append(row)
        return rows

    def diff_to(self, current: V2oCatalog) -> V2oCatalogDelta:
        """Changes that turn this (applied) catalog into ``current``."""

        cards = [
            card_id for card_id, value in current.cards.items()
            if self.cards.get(card_id) != value
        ]
        decks = [
            deck_id for deck_id, value in current.decks.items()
            if self.decks.get(deck_id) != value
        ]
        deleted = sorted(self.cards.keys() - current.cards.keys())
        return V2oCatalogDelta(
            tuple(current.card_rows(cards)),
            tuple(current.deck_rows(decks)),
            tuple(deleted),
        )

    def applying(self, delta: V2oCatalogDelta) -> V2oCatalog:
        cards = dict(self.cards)
        decks = dict(self.decks)
        for row in delta.decks:
            decks[int(row["deck_id"])] = (int(row["preset_id"]), row.get("parent_id"))
        for row in delta.cards:
            cards[int(row["card_id"])] = (int(row["note_id"]), int(row["deck_id"]))
        deleted = set(self.deleted_card_ids)
        for card_id in delta.deleted_card_ids:
            cards.pop(int(card_id), None)
            deleted.add(int(card_id))
        # A card that returns (Anki undoing its deletion) is current again.
        deleted.difference_update(cards)
        return V2oCatalog(cards, decks, frozenset(deleted))

    def to_bytes(self) -> bytes:
        payload = bytearray(_CATALOG_HEADER.pack(
            _CATALOG_MAGIC, len(self.cards), len(self.decks), len(self.deleted_card_ids),
        ))
        for card_id in sorted(self.cards):
            payload += _CATALOG_CARD.pack(card_id, *self.cards[card_id])
        for deck_id in sorted(self.decks):
            preset, parent = self.decks[deck_id]
            payload += _CATALOG_DECK.pack(deck_id, preset, parent or 0, parent is not None)
        for card_id in sorted(self.deleted_card_ids):
            payload += _CATALOG_DELETED.pack(card_id)
        return bytes(payload)

    @classmethod
    def from_bytes(cls, payload: bytes) -> V2oCatalog:
        view = memoryview(payload)
        if len(view) < _CATALOG_HEADER.size:
            raise ValueError("v2o catalog snapshot is truncated")
        magic, card_count, deck_count, deleted_count = _CATALOG_HEADER.unpack_from(view, 0)
        if magic != _CATALOG_MAGIC:
            raise ValueError("v2o catalog snapshot has an unknown format")
        expected = (
            _CATALOG_HEADER.size + card_count * _CATALOG_CARD.size
            + deck_count * _CATALOG_DECK.size + deleted_count * _CATALOG_DELETED.size
        )
        if len(view) != expected:
            raise ValueError("v2o catalog snapshot size does not match its header")
        offset = _CATALOG_HEADER.size
        cards: dict[int, tuple[int, int]] = {}
        for _ in range(card_count):
            card_id, note_id, deck_id = _CATALOG_CARD.unpack_from(view, offset)
            cards[card_id] = (note_id, deck_id)
            offset += _CATALOG_CARD.size
        decks: dict[int, tuple[int, int | None]] = {}
        for _ in range(deck_count):
            deck_id, preset, parent, has_parent = _CATALOG_DECK.unpack_from(view, offset)
            decks[deck_id] = (preset, parent if has_parent else None)
            offset += _CATALOG_DECK.size
        deleted = []
        for _ in range(deleted_count):
            (card_id,) = _CATALOG_DELETED.unpack_from(view, offset)
            deleted.append(card_id)
            offset += _CATALOG_DELETED.size
        return cls(cards, decks, frozenset(deleted))

    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()


class V2oCatalogDeltaCache:
    """Comparisons of catalogs that have not changed since they were compared.

    Catalogs are immutable, and the same objects are met again while nothing
    changes: the checkpoint's until a save, the collection's until its history
    is reloaded. A lease compares them twice (upserts before its tail, deletions
    after it), and every lease on an unchanged collection compares them again.
    Each comparison walks every card, about 25 ms at 125,000 cards, so the
    result is kept by the identity of both catalogs (v2o goal D32).
    """

    _LIMIT = 4

    def __init__(self) -> None:
        self._entries: list[tuple[V2oCatalog, V2oCatalog, V2oCatalogDelta]] = []

    def delta(self, applied: V2oCatalog, current: V2oCatalog) -> V2oCatalogDelta:
        """``applied.diff_to(current)``, computed once per pair of catalogs."""

        # A comparison with another collection catalog cannot be asked for again.
        self._entries = [entry for entry in self._entries if entry[1] is current]
        for known_applied, _current, delta in self._entries:
            if known_applied is applied:
                return delta
        delta = applied.diff_to(current)
        self.remember(applied, current, delta)
        return delta

    def remember(
        self, applied: V2oCatalog, current: V2oCatalog, delta: V2oCatalogDelta
    ) -> None:
        """Record a comparison whose result is known without walking the catalogs.

        After one part of a delta is applied, the other part is all that is
        left between the updated catalog and ``current``.
        """

        self._entries = [
            (applied, current, delta),
            *(entry for entry in self._entries if entry[0] is not applied),
        ][: self._LIMIT]

    def clear(self) -> None:
        self._entries = []


@dataclass
class V2oAvailability:
    """Exact mirror of RWKV-SRS v2o's "has a retained answer" rule (D10).

    A rated (``is_v2o_counted_revlog``, not cram) row of type 0 is a learn start when it is
    the card's first rated row or follows a rated row of another type. RWKV-SRS
    retains a card's rows from its last learn start, so a card can be predicted
    once it has had any learn start. Cards without one (for example cards imported
    with scheduling) are never predicted (bundle decision 6).
    """

    available: set[int] = field(default_factory=set)
    last_rated_kind: dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping[str, Any]]) -> V2oAvailability:
        mirror = cls()
        for values in iter_v2o_raw_values(rows):
            mirror.observe_values(values)
        return mirror

    def copy(self) -> V2oAvailability:
        return V2oAvailability(set(self.available), dict(self.last_rated_kind))

    def observe_values(self, values: tuple[int, ...]) -> tuple[int, bool, int | None] | None:
        """Advance past one raw row; returns an undo token or ``None`` if unchanged."""

        review_id, card_id, ease, _time, kind, factor = values
        if not is_v2o_counted_revlog(review_id, card_id, ease) or is_v2o_cram(
            ease, kind, factor
        ):
            return None
        previous = self.last_rated_kind.get(card_id)
        token = (card_id, card_id in self.available, previous)
        if kind == ANKI_REVLOG_KIND_LEARNING and previous != ANKI_REVLOG_KIND_LEARNING:
            self.available.add(card_id)
        self.last_rated_kind[card_id] = kind
        return token

    def observe(self, row: Mapping[str, Any]) -> tuple[int, bool, int | None] | None:
        raw = v2o_revlog_row(row)
        return self.observe_values(tuple(raw[name] for name in V2O_REVLOG_FIELDS))

    def undo(self, token: tuple[int, bool, int | None] | None) -> None:
        if token is None:
            return
        card_id, was_available, previous = token
        if was_available:
            self.available.add(card_id)
        else:
            self.available.discard(card_id)
        if previous is None:
            self.last_rated_kind.pop(card_id, None)
        else:
            self.last_rated_kind[card_id] = previous

    def is_available(self, card_id: Any) -> bool:
        return int(card_id) in self.available


@dataclass(frozen=True)
class V2oInputContext:
    """The phase, catalog and availability one v2o runtime is fed with.

    ``rollover_phase_ms`` is the frozen phase of the durable state (D9): it is
    supplied to ``rebuild_collection`` and checked against the runtime for Live.
    ``deleted_card_ids`` holds historical-only cards whose rows are part of the
    replay (deleted-card history enabled, or processed before their deletion; D7).
    """

    rollover_phase_ms: int
    catalog: V2oCatalog
    availability: V2oAvailability
    deleted_card_ids: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rollover_phase_ms", _phase(self.rollover_phase_ms))

    @classmethod
    def from_review_data(
        cls,
        review_data: ReviewData,
        *,
        rollover_phase_ms: int | None = None,
    ) -> V2oInputContext:
        phase = (
            rollover_phase_ms_from_next_day_at(review_data.next_day_at)
            if rollover_phase_ms is None
            else rollover_phase_ms
        )
        catalog = V2oCatalog.from_review_data(review_data)
        history_ids = (
            review_data.row_build_context.previous_by_card
            if review_data.row_build_context is not None
            else {int(row["card_id"]) for row in review_data.rows}
        )
        deleted = frozenset(int(card_id) for card_id in history_ids) - catalog.cards.keys()
        return cls(phase, catalog, V2oAvailability.from_rows(review_data.rows), deleted)

    def prediction_available(self, card_id: Any) -> bool:
        return self.availability.is_available(card_id)

    def prediction_row(self, row: Mapping[str, Any]) -> dict[str, int]:
        target = row["target_timestamp_ms"] if "target_timestamp_ms" in row else row["review_id"]
        return v2o_query_row(row["card_id"], target)

    def prediction_row_for_card(
        self,
        card: CardInfo,
        last_review: LastReviewInfo | None,
        *,
        target_timestamp_ms: int,
        next_day_at: int,
        day_offset_origin: int = 0,
    ) -> dict[str, int]:
        if not self.prediction_available(card.card_id):
            raise ValueError("v2o cannot query a card without a retained answer")
        return v2o_query_row(card.card_id, target_timestamp_ms)

    def process_row(self, row: Mapping[str, Any]) -> dict[str, int]:
        return v2o_revlog_row(row)

    def live_candidate_row(self, row: Mapping[str, Any]) -> dict[str, int]:
        return v2o_live_seed_row(row)


__all__ = [
    "V2O_QUERY_FIELDS",
    "pack_v2o_query_rows",
    "V2O_REVLOG_FIELDS",
    "V2oAvailability",
    "V2oCatalog",
    "V2oCatalogDelta",
    "V2oCatalogDeltaCache",
    "V2oInputContext",
    "V2oRevlogRowError",
    "exact_i64",
    "is_v2o_counted_revlog",
    "is_v2o_cram",
    "is_v2o_input_revlog",
    "is_v2o_model_row",
    "iter_v2o_raw_values",
    "pack_v2o_revlog_rows",
    "v2o_day_boundary_regroups_reviews",
    "v2o_live_seed_row",
    "v2o_query_row",
    "v2o_revlog_row",
]
