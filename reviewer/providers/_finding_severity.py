"""Keep approval decisions independent of provider severity normalization."""

from contextvars import ContextVar
from typing import Any

# Only set during an approval-eligible provider call. Concurrent consensus
# tasks inherit this review's set; unrelated reviews don't share it.
approval_severities: ContextVar[set[str] | None] = ContextVar(
    "approval_severities", default=None
)


def collect_raw_findings(payload: dict[str, Any]) -> list[Any]:
    raw = payload.get("findings")
    severities = approval_severities.get()
    if isinstance(raw, list):
        if severities is not None:
            for item in raw:
                value = item.get("severity") if isinstance(item, dict) else None
                severities.add(value if isinstance(value, str) else "")
        return raw
    if severities is not None:
        # Missing or malformed findings can't establish a complete review.
        severities.add("")
    return []
