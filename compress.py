"""Compress / decompress a UTF-8 text file with a language model + arithmetic coding.

    python compress.py compress   input.txt  out.bin  --model gpt2
    python compress.py decompress out.bin    back.txt --model gpt2

Both directions must use the same --model and --device: the decoder only works
if it reproduces the encoder's probabilities exactly.
"""
import argparse
import time
from pathlib import Path

import codec
from predictor import Predictor


def main(config) -> None:
    predictor = Predictor(config.model, config.device)
    start = time.perf_counter()

    if config.mode == "compress":
        raw = config.input.read_bytes()
        data = codec.compress(raw.decode("utf-8"), predictor)
        config.output.write_bytes(data)
        n_tokens = int.from_bytes(data[:4], "big")
        bits = 8 * (len(data) - 4)
        print(f"{len(raw)} bytes -> {len(data)} bytes ({n_tokens} tokens, "
              f"{bits / max(len(raw), 1):.3f} bits/byte, ratio {len(raw) / len(data):.2f}x) "
              f"in {time.perf_counter() - start:.1f}s")
    else:
        text = codec.decompress(config.input.read_bytes(), predictor)
        config.output.write_bytes(text.encode("utf-8"))
        print(f"wrote {config.output} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["compress", "decompress"])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="gpt2", help="any Hugging Face causal LM, e.g. gpt2 or Qwen/Qwen2.5-0.5B")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    main(args)