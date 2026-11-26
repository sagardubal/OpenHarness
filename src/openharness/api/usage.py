"""Usage tracking models."""

from __future__ import annotations

from pydantic import BaseModel


class UsageSnapshot(BaseModel):
    """Token usage returned by the model provider.

    ``input_tokens`` is the *uncached* prompt (what was actually processed fresh). Cached prompt
    tokens are reported separately, and are the same for every provider: ``cache_read_input_tokens``
    were served from a prompt cache, ``cache_creation_input_tokens`` were written to one. A
    provider that reports its total prompt including the cached part (OpenAI) is normalised to
    this shape by its client, so a consumer can always compute the whole prompt as the sum of
    the three.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Return the total number of accounted tokens."""
        return self.input_tokens + self.output_tokens
