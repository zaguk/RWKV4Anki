"""Each deck's saved Same-day DR (the owner's decision, 2026-12-11).

Anki has no same-day desired retention, so the DR table of the Live Session and
Generate Filtered Deck windows keeps one for each deck in the profile's
settings. It belongs to the deck: every start deck and both windows show the
same value, and the Average Retrievability windows use it for cards reviewed on
the day of the prediction. A value equal to the deck's DR in Anki is not
stored, so a deck whose Same-day DR nobody set follows its DR. DR itself is
never saved: the windows read it from Anki each time they open. Override Same
Day DR is not saved either: a start with it changes no deck's value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import replace
from typing import Any

from .anki_api import DeckRetention

SAME_DAY_RETENTION_SETTINGS_KEY = "same_day_desired_retention_by_deck"
# A DR in Anki is a 32-bit float and the windows show percentages, so values
# this close are the same value.
_SAME_VALUE_TOLERANCE = 1e-6


def saved_same_day_retentions(settings: Mapping[str, Any] | object) -> dict[int, float]:
    """Each deck's saved Same-day DR, by deck id. Malformed entries are ignored."""

    if not isinstance(settings, Mapping):
        return {}
    group = settings.get(SAME_DAY_RETENTION_SETTINGS_KEY)
    if not isinstance(group, Mapping):
        return {}
    saved: dict[int, float] = {}
    for key, value in group.items():
        if isinstance(value, bool):
            continue
        try:
            deck_id = int(key)
            fraction = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fraction) and 0.0 < fraction < 1.0:
            saved[deck_id] = fraction
    return saved


def with_saved_same_day_retentions(
    retentions: Iterable[DeckRetention],
    settings: Mapping[str, Any] | object,
) -> tuple[DeckRetention, ...]:
    """The DR table's rows with each deck's saved Same-day DR.

    A deck without one keeps ``same_day_desired_retention`` at None, which
    follows its DR.
    """

    saved = saved_same_day_retentions(settings)
    return tuple(
        replace(retention, same_day_desired_retention=saved[int(retention.deck_id)])
        if int(retention.deck_id) in saved
        else retention
        for retention in retentions
    )


def save_same_day_retentions(
    settings: MutableMapping[str, Any],
    session_retentions: Iterable[DeckRetention],
    anki_retentions: Iterable[DeckRetention],
) -> None:
    """Save the Same-day DR of each deck a window showed, when it starts.

    ``session_retentions`` are the request's ``remembered_retentions`` (none
    under Override Same Day DR, which then changes nothing here) and
    ``anki_retentions`` the rows as the window read them, whose DR is Anki's. A
    Same-day DR equal to the deck's DR in Anki is not stored, and one stored
    before is forgotten, so the deck follows its DR again. Decks the window did
    not show keep their saved values.
    """

    anki_desired = {
        int(retention.deck_id): float(retention.desired_retention)
        for retention in anki_retentions
    }
    group = settings.get(SAME_DAY_RETENTION_SETTINGS_KEY)
    if not isinstance(group, dict):
        group = {}
    for retention in session_retentions:
        deck_id = int(retention.deck_id)
        if deck_id not in anki_desired:
            continue
        same_day = retention.same_day_desired_retention
        follows_desired = (
            same_day is None
            or not math.isfinite(float(same_day))
            or math.isclose(
                float(same_day),
                anki_desired[deck_id],
                rel_tol=0.0,
                abs_tol=_SAME_VALUE_TOLERANCE,
            )
        )
        if follows_desired:
            group.pop(str(deck_id), None)
        else:
            group[str(deck_id)] = float(same_day)
    _store_group(settings, group)


def forget_same_day_retentions(
    settings: MutableMapping[str, Any],
    deck_ids: Iterable[int],
) -> None:
    """Forget the saved Same-day DR of these decks (Restore Defaults)."""

    group = settings.get(SAME_DAY_RETENTION_SETTINGS_KEY)
    if not isinstance(group, dict):
        return
    for deck_id in deck_ids:
        group.pop(str(int(deck_id)), None)
    _store_group(settings, group)


def _store_group(settings: MutableMapping[str, Any], group: dict[str, Any]) -> None:
    if group:
        settings[SAME_DAY_RETENTION_SETTINGS_KEY] = group
    else:
        settings.pop(SAME_DAY_RETENTION_SETTINGS_KEY, None)
