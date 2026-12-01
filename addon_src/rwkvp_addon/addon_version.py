"""The installed add-on's version, for display.

``scripts/package_addon.py`` stamps the requested version into the add-on's
``manifest.json`` as ``human_version``: the GitHub release tag (for example
``v0.1.2``) for a published release, ``dev`` for main-branch and local builds.
Anki keeps ``manifest.json`` in the installed add-on folder.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .constants import ADDON_ROOT

ADDON_DISPLAY_NAME = "RWKV4Anki"
_MAX_VERSION_LENGTH = 64


def addon_human_version(root: Path = ADDON_ROOT) -> str | None:
    """Return the manifest's ``human_version``, or None when it is unusable."""

    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    version = manifest.get("human_version") if isinstance(manifest, dict) else None
    if not isinstance(version, str):
        return None
    version = " ".join(version.split())
    if not version or len(version) > _MAX_VERSION_LENGTH:
        return None
    return version


def addon_version_label(version: str | None) -> str | None:
    """Return the display text, e.g. ``RWKV4Anki v0.1.2``."""

    return f"{ADDON_DISPLAY_NAME} {version}" if version else None


@lru_cache(maxsize=1)
def installed_addon_version_label() -> str | None:
    # The installed files cannot change until Anki restarts, so read them once.
    return addon_version_label(addon_human_version())
