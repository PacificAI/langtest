from __future__ import annotations

from typing import Any, Callable


def item_tag(known: frozenset[str]) -> Callable[[Any], str]:
    """Build a discriminator that routes unrecognized item types to ``"unknown"``."""

    def _tag(value: Any) -> str:
        if isinstance(value, dict):
            kind = value.get("type", "message" if "role" in value else None)
        else:
            kind = getattr(value, "type", None)
        return kind if isinstance(kind, str) and kind in known else "unknown"

    return _tag
