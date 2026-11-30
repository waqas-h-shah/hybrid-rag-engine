"""Metadata filters shared by the in-memory store and the Qdrant adapter.

Semantics:

* A scalar expected value must equal the stored value.
* A list expected value means the stored list must contain every item (AND).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def metadata_matches(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False
            if any(item not in actual for item in expected):
                return False
            continue
        if actual != expected:
            return False
    return True
