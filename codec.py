"""Model-agnostic arithmetic coder (integer version with renormalisation).

Each step: ask the predictor for P(next token | tokens so far), turn those
probabilities into integer slices of [0, TOTAL), and narrow [low, high] to the
slice of the actual token. Whenever low and high agree on their leading bit,
that bit is final: emit it and zoom in (shift left), so 32 bits of state never
run out of precision. The decoder runs the same predictor on the same tokens,
so it rebuilds the same slices and reads off which one the bitstream falls in.

Compressed format: 4-byte big-endian token count, then the packed bits.
"""
import struct

import numpy as np

from predictor import Predictor

PRECISION = 32
FULL = 1 << PRECISION
HALF = FULL >> 1
QUARTER = FULL >> 2
TOTAL = 1 << 24  # resolution of the probability slices; must stay <= QUARTER


def cumulative_freqs(probs: np.ndarray) -> np.ndarray:
    """Quantise probabilities to integer counts summing to TOTAL, every token >= 1.

    Returns cum with cum[s]..cum[s+1] being token s's slice. Encoder and decoder
    call this on identical probs, so they get identical slices.
    """
    usable = TOTAL - probs.size
    freqs = np.floor(probs / probs.sum() * usable).astype(np.int64) + 1  # sum <= TOTAL
    freqs[np.argmax(freqs)] += TOTAL - freqs.sum()  # hand the rounding remainder to the likeliest token
    return np.concatenate(([0], np.cumsum(freqs)))


def compress(text: str, predictor: Predictor) -> bytes:
    tokens = predictor.encode_text(text)
    if predictor.decode_tokens(tokens) != text:
        raise ValueError("this tokenizer does not round-trip the text exactly, so compression would be lossy")

    low, high, pending = 0, FULL - 1, 0
    bits: list[int] = []

    def emit(bit: int) -> None:
        nonlocal pending
        bits.append(bit)
        bits.extend([1 - bit] * pending)  # resolve straddles deferred by the middle-half case
        pending = 0

    for i, tok in enumerate(tokens):
        cum = cumulative_freqs(predictor.next_token_probs(tokens[:i]))
        rng = high - low + 1
        high = low + rng * int(cum[tok + 1]) // TOTAL - 1
        low = low + rng * int(cum[tok]) // TOTAL

        while True:
            if high < HALF:  # both in lower half: next bit is 0
                emit(0)
            elif low >= HALF:  # both in upper half: next bit is 1
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < 3 * QUARTER:  # straddling the middle: defer the bit
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low = low << 1
            high = (high << 1) | 1

    # Two more bits pin down a number inside the final interval.
    pending += 1
    emit(0 if low < QUARTER else 1)

    return struct.pack(">I", len(tokens)) + np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


def decompress(data: bytes, predictor: Predictor) -> str:
    (n_tokens,) = struct.unpack(">I", data[:4])
    bits = np.unpackbits(np.frombuffer(data[4:], dtype=np.uint8)).tolist()
    bits += [0] * PRECISION  # reading past the end yields zeros
    pos = PRECISION
    value = int("".join(map(str, bits[:PRECISION])), 2)

    low, high = 0, FULL - 1
    tokens: list[int] = []
    for _ in range(n_tokens):
        cum = cumulative_freqs(predictor.next_token_probs(tokens))
        rng = high - low + 1
        target = ((value - low + 1) * TOTAL - 1) // rng  # where the bitstream sits, in slice units
        tok = int(np.searchsorted(cum, target, side="right")) - 1
        tokens.append(tok)

        high = low + rng * int(cum[tok + 1]) // TOTAL - 1
        low = low + rng * int(cum[tok]) // TOTAL

        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                value -= HALF
            elif low >= QUARTER and high < 3 * QUARTER:
                low -= QUARTER
                high -= QUARTER
                value -= QUARTER
            else:
                break
            low = low << 1
            high = (high << 1) | 1
            value = (value << 1) | (bits[pos] if pos < len(bits) else 0)
            pos += 1

    return predictor.decode_tokens(tokens)
