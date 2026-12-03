# Compression with Language Models and Arithmetic Coding
A small reproduction of the examples in 3Blue1Brown's [This algorithm changed how I think about compression](https://www.youtube.com/watch?v=qbsb9DpdZ6s) (Compression & Intelligence, part 3). Arithmetic coding (Witten et al., 1987) turns any next-token predictor into a lossless compressor: start with the interval [0, 1), split it into slices proportional to the model's predicted probabilities, zoom into the slice of the actual next token, and repeat. The final interval has width equal to the product of the token probabilities, so writing down a number inside it takes roughly −log₂ p bits. A better predictor gives a smaller file, which is why minimizing cross-entropy during pretraining is the same as learning to compress (Delétang et al., 2024). The decoder runs the same model on the tokens decoded so far, rebuilds the same slices, and reads off which slice the number falls in.

Any Hugging Face causal LM can be plugged in, such as GPT-2 (Radford et al., 2019) or Qwen2.5-0.5B (Qwen Team, 2024), the model used in the video. The code is three short files: `predictor.py` wraps the model, `codec.py` is the arithmetic coder, and `compress.py` is the command line.

## Setup
Install the packages using the `requirements.txt` file.

```bash
# using conda
conda create --name arith python=3.12
conda activate arith
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# Run the round-trip tests
pytest -q
```

## Usage
Compress and decompress a text file. Both directions must use the same `--model`, because the decoder only works if it reproduces the encoder's probabilities exactly.

```bash
python compress.py compress   examples/euclid.txt euclid.bin --model Qwen/Qwen2.5-0.5B
python compress.py decompress euclid.bin          euclid.txt --model Qwen/Qwen2.5-0.5B
```

`--model` takes any Hugging Face model id (default `gpt2`).

## Results
The two example texts from the video and a random string are in `examples/`. Numbers are bits per character of the compressed payload (excluding the 4-byte token count header, including up to 7 bits of byte padding); every file decompresses back exactly.

| Text | Characters | GPT-2 (124M) | Qwen2.5-0.5B |
|---|---:|---:|---:|
| Euclid (`examples/euclid.txt`) | 127 | 1.01 | 0.76 (video: ≈ 0.75) |
| US Constitution (`examples/constitution.txt`) | 327 | 0.32 | 0.15 |
| Random a-z (`examples/random.txt`) | 300 | 5.23 | 4.96 |

 The preamble of the US Constitution compresses so well because both models have seen it many times during training. 

The random string is the opposite case: 300 letters drawn uniformly from a-z, so nothing is predictable and no compressor can get below log₂ 26 ≈ 4.70 bits per character. Both models stay above that limit, and Qwen gets within 0.26 bits by noticing from the context that every letter is equally likely. On the same string zlib -9 gets 5.39 and xz -9 gets 7.47 bits per character.

### References
Delétang, G., Ruoss, A., Duquenne, P.-A., Catt, E., Genewein, T., Mattern, C., Grau-Moya, J., Wenliang, L. K., Aitchison, M., Orseau, L., Hutter, M., & Veness, J. (2024). Language Modeling Is Compression. ICLR.

Qwen Team. (2024). Qwen2.5 Technical Report. arXiv:2412.15115.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.

Sanderson, G. (2026). This algorithm changed how I think about compression. 3Blue1Brown. https://www.youtube.com/watch?v=qbsb9DpdZ6s

Witten, I. H., Neal, R. M., & Cleary, J. G. (1987). Arithmetic coding for data compression. Communications of the ACM, 30(6), 520–540.
