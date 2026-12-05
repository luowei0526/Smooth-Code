import json
import logging
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenEstimate:
    tokens: int
    method: str


@dataclass(frozen=True)
class RequestMeasure:
    body: bytes
    estimate: TokenEstimate
    input_budget: int | None = None

    @property
    def fits(self) -> bool:
        return self.input_budget is None or self.estimate.tokens <= self.input_budget


def encode_payload(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


class TokenCounter:
    def __init__(self, tokenizer_path: Path | None = None) -> None:
        self._tokenizer = None
        self._last: tuple[bytes, TokenEstimate] | None = None
        if tokenizer_path is not None:
            try:
                self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception:
                logger.debug("Local tokenizer unavailable. Using UTF-8 byte estimation.")

    def count(self, body: bytes) -> TokenEstimate:
        if self._last is not None and self._last[0] == body:
            return self._last[1]
        # Count tool schemas and framing too. Provider-side formatting is not fully visible.
        estimate = TokenEstimate(len(body) + 32, "utf8_bytes")
        if self._tokenizer is not None:
            try:
                count = len(self._tokenizer.encode(body.decode("utf-8"), add_special_tokens=False).ids)
                estimate = TokenEstimate(count + 32, "local_tokenizer")
            except Exception:
                logger.debug("Local tokenizer could not encode request. Using UTF-8 byte estimation.")
        self._last = body, estimate
        return estimate
