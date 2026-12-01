"""Frozen STEP04 model for isolated, equal-length bursts (milliseconds)."""

from dataclasses import dataclass
from math import isfinite

ALPHA = 0.0998899368393022
GAMMA = {1: 18.71322924878857, 2: 19.40387620230504}


@dataclass(frozen=True)
class Prediction:
    rank: int
    prefill_ms: float
    weak_ms: float
    strong_ms: float

    @property
    def ttft_ms(self) -> float:
        return self.prefill_ms + self.weak_ms + self.strong_ms


def predict_burst(
    *, pp: int, batch_tokens: int, kv_tokens: int,
    input_tokens: int, output_tokens: int, concurrency: int,
    alpha: float = ALPHA, gamma: float | None = None, block_size: int = 16,
) -> list[Prediction]:
    """Predict nominal ranks without using realized scheduling or timing data.

    Override coefficients only with independent calibration. Restrict v1
    to its validated structural assumptions; PP>2 is not supported.
    """
    values = (pp, batch_tokens, kv_tokens, input_tokens,
              output_tokens, concurrency, block_size)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("All counts must be positive integers")
    if pp not in GAMMA:
        raise ValueError("v1 supports PP=1 or PP=2 only")
    if batch_tokens % input_tokens:
        raise ValueError("Input length must divide the batch budget")
    if (input_tokens + output_tokens) % block_size or kv_tokens % block_size:
        raise ValueError("Sequence length and KV capacity must be block-aligned")
    if gamma is None:
        gamma = GAMMA[pp]
    if not all(isfinite(x) and x > 0 for x in (alpha, gamma)):
        raise ValueError("Calibration coefficients must be finite and positive")

    slots = kv_tokens // (input_tokens + output_tokens)
    if slots == 0:
        raise ValueError("No complete nominal KV sequence fits")

    predictions = []
    for rank in range(1, concurrency + 1):
        batch = (rank * input_tokens + batch_tokens - 1) // batch_tokens
        tokens = min(batch_tokens, concurrency * input_tokens - (batch - 1) * batch_tokens)
        predictions.append(Prediction(
            rank=rank,
            prefill_ms=alpha * tokens,
            weak_ms=alpha * batch_tokens / pp * (batch - 1),
            strong_ms=gamma * (output_tokens - 1) * ((rank - 1) // slots),
        ))
    return predictions
