from __future__ import annotations

# Anki adds these terms whenever it gathers cards into a filtered deck, so a
# card that is buried or already in another filtered deck can never be moved
# into a new one. Searches that pick cards for a filtered deck exclude them too.
ANKI_FILTERED_DECK_GATHER_EXCLUSIONS = "-is:buried -deck:filtered"


def required_search_with_filter(base_search: str, extra_search: str | None = None) -> str:
    """Return a search that requires both the base query and the user filter.

    The extra search is grouped so a user-provided OR clause cannot escape the
    source deck / active-card constraints.
    """
    base = str(base_search or "").strip()
    extra = str(extra_search or "").strip()
    if not extra:
        return base
    if not base:
        return extra
    return f"{base} ({extra})"


def filter_or_reviewed_today(extra_search: str | None) -> str:
    """Return a user filter that also lets in every card reviewed today.

    The result is one filter for ``required_search_with_filter``, whose brackets
    keep the OR inside the source deck / active-card constraints. Without a
    filter nothing is left out, so there is nothing to add.
    """
    extra = str(extra_search or "").strip()
    return f"({extra}) OR rated:1" if extra else ""


def candidate_filter_count_label(count: int) -> str:
    suffix = "card" if int(count) == 1 else "cards"
    return f"{int(count)} {suffix}"
