# Byte-Level Discrete Diffusion (SEDD) — 350M

Sample from a **355M parameter discrete diffusion transformer** trained on raw UTF-8 bytes from PG-19 (Project Gutenberg books) using Score Entropy Discrete Diffusion (SEDD).

Weights: [justkitting/gpt-diffusion-nanogptsettings](https://huggingface.co/justkitting/gpt-diffusion-nanogptsettings)

## Quickstart

```bash
pip install torch huggingface_hub
python sample.py
```

The checkpoint (~4GB) downloads automatically from HuggingFace on first run.

## Options

```bash
python sample.py --length 1024 --steps 256    # longer sequence, more steps
python sample.py --device cpu                  # run on CPU (slow)
python sample.py --checkpoint path/to/local.pth  # use a local checkpoint
```

## Model

| | |
|---|---|
| Parameters | ~355M |
| Architecture | DDiT (nanoGPT + adaptive LayerNorm) |
| Layers / Heads / Dim | 25 / 16 / 1024 |
| Context | 8192 bytes |
| Vocab | 256 (raw bytes) |
| Activation | SwiGLU |
| Position | RoPE |
| Norm | RMSNorm |
| Training | 50k steps on PG-19, geometric noise schedule |

## How it works

The model learns to denoise corrupted byte sequences. At inference time, it starts from random bytes and iteratively denoises them into coherent text using the reverse diffusion process with the Euler-Maruyama sampler.

## License

MIT
