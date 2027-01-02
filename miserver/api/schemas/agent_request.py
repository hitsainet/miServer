"""What the coding-agent requests have in common (Features 058 and 059)."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

_HALF = re.compile("[\ud800-\udfff]")


def whole_characters(value: Any) -> Any:
    """`value` with each half of a character replaced, in its keys too."""
    if isinstance(value, str):
        return _HALF.sub("\ufffd", value)
    if isinstance(value, list):
        return [whole_characters(v) for v in value]
    if isinstance(value, dict):
        return {whole_characters(k): whole_characters(v) for k, v in value.items()}
    return value


class AgentRequestBody(BaseModel):
    """A body that keeps the fields it does not declare: `miserver/api/request_policy.py` refuses or reports them by
    name."""

    model_config = ConfigDict(extra="allow")
    model: str

    @model_validator(mode="before")
    @classmethod
    def _half_characters(cls, data: Any) -> Any:
        """Half of an emoji, which output cut at a byte limit leaves behind, can be neither counted nor sent on. It
        stays in the client's history, so a refusal would end the session: it is replaced, as decoders do."""
        try:
            return whole_characters(data)
        except RecursionError:
            raise ValueError("the request is nested too deeply") from None
