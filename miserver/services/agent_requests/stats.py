"""What agents asked for since miServer started (057 FR-057.12, FR-057.29, FR-057.30).

In memory only. It holds names, keywords and numbers, never text from a prompt or an answer.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Optional

#: Tools counted by name (PD-057-3). A client chooses the names, so the rest are counted together.
MAX_TOOLS = 200
OTHER = "other"


class AgentStats:
    """Counters. Safe to use from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self._since = datetime.now(timezone.utc)
            self._requests: dict[str, int] = {}
            self._errors: dict[str, dict[str, int]] = {}
            self._mismatches: dict[str, dict[str, int]] = {}
            self._prompt = 0
            self._read: Optional[int] = None
            self._reused: Optional[int] = None

    def request(self, endpoint: str) -> None:
        with self._lock:
            self._requests[endpoint] = self._requests.get(endpoint, 0) + 1

    def error(self, endpoint: str, code: str) -> None:
        with self._lock:
            codes = self._errors.setdefault(endpoint, {})
            codes[code] = codes.get(code, 0) + 1

    def mismatch(self, tool: str, keyword: str) -> None:
        with self._lock:
            if tool not in self._mismatches and len(self._mismatches) >= MAX_TOOLS:
                tool = OTHER
            keywords = self._mismatches.setdefault(tool, {})
            keywords[keyword] = keywords.get(keyword, 0) + 1

    def prompt(self, tokens: int, read: Optional[int]) -> None:
        """One answered request: its prompt, and how much of it the engine read. None: not measured."""
        with self._lock:
            self._prompt += tokens
            if read is not None:
                self._read = (self._read or 0) + read
                # An answer in phases may read its prompt more than once, and has then reused nothing.
                self._reused = (self._reused or 0) + max(0, tokens - read)

    def snapshot(self) -> dict[str, Any]:
        """Everything counted, as copies. `read` and `reused` are None when nothing was measured."""
        with self._lock:
            return {
                "since": self._since,
                "endpoints": [
                    {"endpoint": e, "requests": self._requests.get(e, 0), "errors": dict(self._errors.get(e, {}))}
                    for e in sorted(self._requests.keys() | self._errors.keys())],
                "mismatches": [{"tool": tool, "keyword": keyword, "count": count}
                               for tool, keywords in self._mismatches.items() for keyword, count in keywords.items()],
                "prompt_tokens": {"total": self._prompt, "read": self._read, "reused": self._reused},
            }


STATS = AgentStats()
