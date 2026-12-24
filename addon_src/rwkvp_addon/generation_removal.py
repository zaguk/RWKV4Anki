"""Move users of a removed generation on, tell them once and delete its checkpoints.

v5o was removed on 2026-12-10. The user's decisions for that removal:

- A saved setting that names a removed generation selects the generation new
  installations start on, ``FRESH_INSTALL_MODEL_GENERATION``, so that one
  constant decides where its users go. ``normalize_model_generation`` applies
  this wherever settings are read.
- Only an installation whose stored setting named a removed generation is told,
  once. The notice is shown at profile open (gui/menu.py). Closing it stores
  the generation and model now in use, which also ends the notice.
- Each profile's checkpoint folder of a removed generation is deleted when the
  profile opens, whatever generation is selected. This cannot be undone.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .addon_config import (
    MODEL_CONFIG_KEY,
    MODEL_GENERATION_CONFIG_KEY,
    addon_config_for_mw,
)
from .model_generation import (
    REMOVED_MODEL_GENERATION_STORAGE_SUBDIRECTORIES,
    model_generation_label,
    normalize_model_generation,
    removed_model_generation,
)
from .model_storage import legacy_model_generation
from .profile_store import ProfileStore, _is_linked_path, profile_root

# The per-profile record of the deprecation notice v5o had before its removal.
RETIRED_DEPRECATION_NOTICE_SETTINGS_KEY = "generation_deprecation_notice"


def stored_removed_generation(stored_config: Any) -> str | None:
    """The removed generation a stored add-on setting selects, else None.

    ``stored_config`` is what Anki stored for the add-on, before config.json's
    defaults are merged in: only a value the user's installation saved counts.
    """

    if not isinstance(stored_config, Mapping) or not stored_config:
        return None
    if MODEL_GENERATION_CONFIG_KEY in stored_config:
        return removed_model_generation(stored_config.get(MODEL_GENERATION_CONFIG_KEY))
    # Settings saved before generations could be chosen name only the model.
    return removed_model_generation(legacy_model_generation(stored_config.get(MODEL_CONFIG_KEY)))


def removal_notice(generation: str) -> str:
    """What someone whose setting named the removed ``generation`` is told."""

    # The generation it now selects: the fresh-install one.
    replacement = model_generation_label(normalize_model_generation(generation))
    return (
        f"RWKV {generation} has been removed. RWKV now uses {replacement}, the generation "
        "new installations start on. You can choose another under RWKV → Settings → "
        f"Advanced → RWKV Generation. Each generation has its own checkpoint: if this "
        f"profile has no {replacement} checkpoint yet, build one from RWKV → Manage "
        f"Checkpoint. {generation} checkpoints are deleted to free disk space."
    )


def _stored_addon_config(mw) -> tuple[Any, str, dict[str, Any]] | None:
    """(add-on manager, add-on, stored config), or None when Anki offers no access."""

    addon_manager = getattr(mw, "addonManager", None)
    addon_meta = getattr(addon_manager, "addonMeta", None)
    if not callable(addon_meta):
        return None
    addon = addon_manager.addonFromModule(__name__)
    try:
        stored = addon_meta(addon).get("config", {})
    except (AttributeError, TypeError):
        return None
    return addon_manager, addon, dict(stored) if isinstance(stored, Mapping) else {}


def pending_removal_notice_for_mw(mw) -> tuple[str, str] | None:
    """The (removed generation, message) this installation still has to be told."""

    stored = _stored_addon_config(mw)
    generation = None if stored is None else stored_removed_generation(stored[2])
    return None if generation is None else (generation, removal_notice(generation))


def store_replacement_generation_for_mw(mw) -> bool:
    """Store the generation and model in use if the stored setting still names a removed one.

    Only those two values change; every other stored setting is kept as it is.
    Returns whether something was stored.
    """

    stored = _stored_addon_config(mw)
    if stored is None:
        return False
    addon_manager, addon, stored_config = stored
    write_config = getattr(addon_manager, "writeConfig", None)
    if not callable(write_config) or stored_removed_generation(stored_config) is None:
        return False
    config = addon_config_for_mw(mw)
    stored_config[MODEL_GENERATION_CONFIG_KEY] = config[MODEL_GENERATION_CONFIG_KEY]
    stored_config[MODEL_CONFIG_KEY] = config[MODEL_CONFIG_KEY]
    write_config(addon, stored_config)
    return True


def delete_removed_generation_state(profile_root: Path) -> tuple[Path, ...]:
    """Delete a profile's checkpoint folders of removed generations; return the deleted.

    That is each removed generation's folder under ``checkpoints/`` and the
    previous folder an interrupted publication may have left beside it. A
    link is neither followed nor removed. A folder that cannot be deleted now
    is left for the next profile open, and nothing here raises ``OSError``.
    The profile's record of the old deprecation notice is dropped as well.
    """

    deleted: list[Path] = []
    checkpoints = profile_root / "checkpoints"
    for folder in REMOVED_MODEL_GENERATION_STORAGE_SUBDIRECTORIES.values():
        for path in (checkpoints / folder, checkpoints / f".{folder}.previous"):
            try:
                if _is_linked_path(path) or not path.is_dir():
                    continue
                shutil.rmtree(path)
            except OSError:
                continue
            deleted.append(path)
    _drop_retired_deprecation_record(profile_root)
    return tuple(deleted)


def _drop_retired_deprecation_record(profile_root: Path) -> None:
    store = ProfileStore(root=profile_root, profile_name="")
    try:
        if not store.settings_path.is_file():
            return
        settings = store.settings()
        if isinstance(settings, dict) and RETIRED_DEPRECATION_NOTICE_SETTINGS_KEY in settings:
            del settings[RETIRED_DEPRECATION_NOTICE_SETTINGS_KEY]
            store.write_settings(settings)
    except (OSError, ValueError):
        # A record nothing reads any more; the next profile open tries again.
        return


def delete_removed_generation_state_for_profile(name: str) -> tuple[Path, ...]:
    """The profile's removed-generation checkpoints, deleted without creating any folder."""

    root = profile_root(name)
    if not root.is_dir():
        return ()
    return delete_removed_generation_state(root)


__all__ = [
    "RETIRED_DEPRECATION_NOTICE_SETTINGS_KEY",
    "delete_removed_generation_state",
    "delete_removed_generation_state_for_profile",
    "pending_removal_notice_for_mw",
    "removal_notice",
    "store_replacement_generation_for_mw",
    "stored_removed_generation",
]
