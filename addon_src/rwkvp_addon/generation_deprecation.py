"""Tell someone using a deprecated generation about it once per profile.

The notice is shown at profile open (see gui/menu.py). Each profile remembers
which generations it has been told about, so deprecating another generation
later is announced again, and nothing here changes the selected generation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .addon_config import addon_config_for_mw, configured_model_generation
from .anki_api import profile_name
from .model_generation import model_generation_deprecation_notice
from .profile_store import ProfileStore

DEPRECATION_NOTICE_SETTINGS_KEY = "generation_deprecation_notice"
DEPRECATION_NOTICE_RECORD_VERSION = 1


def _generations_told(store: ProfileStore) -> list[str]:
    record = store.settings().get(DEPRECATION_NOTICE_SETTINGS_KEY)
    told = record.get("generations") if isinstance(record, Mapping) else None
    return [str(value) for value in told] if isinstance(told, list) else []


def pending_deprecation_notice(
    store: ProfileStore, config: Mapping[str, Any] | None
) -> tuple[str, str] | None:
    """The (generation, message) this profile still has to be told, or None."""

    generation = configured_model_generation(config)
    message = model_generation_deprecation_notice(generation)
    if message is None or generation in _generations_told(store):
        return None
    return generation, message


def mark_deprecation_notice_seen(store: ProfileStore, generation: str) -> None:
    """Durably record the notice without disturbing other profile data."""

    settings: dict[str, Any] = store.settings()
    settings[DEPRECATION_NOTICE_SETTINGS_KEY] = {
        "generations": sorted({*_generations_told(store), str(generation)}),
        "record_version": DEPRECATION_NOTICE_RECORD_VERSION,
    }
    store.write_settings(settings)


def pending_deprecation_notice_for_mw(mw) -> tuple[str, str] | None:
    config = addon_config_for_mw(mw)
    if model_generation_deprecation_notice(configured_model_generation(config)) is None:
        # The usual case, decided without opening the profile's data folder.
        return None
    return pending_deprecation_notice(ProfileStore.for_profile(profile_name(mw)), config)


def mark_deprecation_notice_seen_for_profile(name: str, generation: str) -> None:
    mark_deprecation_notice_seen(ProfileStore.for_profile(name), generation)
