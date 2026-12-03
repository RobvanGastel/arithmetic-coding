"""Next-token predictor wrapping any Hugging Face causal LM, e.g. "gpt2" or "Qwen/Qwen2.5-0.5B"."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Predictor:
    def __init__(self, model_id: str, device: str = "cpu", max_context: int = 1024):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # float32 on purpose: encoder and decoder must compute bit-identical probabilities.
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device).eval()
        self.device = device
        self.max_context = max_context
        # Prepended to every context, so the very first token also gets a prediction.
        bos = self.tokenizer.bos_token_id  # Qwen has none, so fall back to end-of-text
        self.start_id = bos if bos is not None else self.tokenizer.eos_token_id

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_tokens(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    @torch.inference_mode()
    def next_token_probs(self, context: list[int]) -> np.ndarray:
        """P(next token | context) as a float64 array over the whole vocabulary."""
        seq = ([self.start_id] + context)[-self.max_context:]
        logits = self.model(torch.tensor([seq], device=self.device)).logits[0, -1]
        return torch.softmax(logits.double(), dim=-1).cpu().numpy()
