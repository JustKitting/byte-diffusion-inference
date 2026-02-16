"""
Sample from a byte-level discrete diffusion (SEDD) model.

Downloads the checkpoint from HuggingFace automatically on first run.

Usage:
    python sample.py                          # defaults: 256 tokens, 128 steps
    python sample.py --length 1024 --steps 256
    python sample.py --checkpoint path/to/local.pth
"""

import argparse
import textwrap

import torch

from model import GPT, GPTConfig
from noise import GeometricNoise

REPO_ID = "justkitting/gpt-diffusion-nanogptsettings"
CHECKPOINT_NAME = "pg19_step_50000_final.pth"


def download_checkpoint(cache_dir=None):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=REPO_ID, filename=CHECKPOINT_NAME, cache_dir=cache_dir)


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_args = ckpt["config"]
    state_dict = ckpt.get("ema_model", ckpt["model"])
    config = GPTConfig(**model_args)
    model = GPT(config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config


def transition(x_t, delta_sigma, vocab_size):
    base_prob = (1 - torch.exp(-delta_sigma[..., None])) / vocab_size
    trans = torch.ones(*x_t.shape, vocab_size, device=x_t.device) * base_prob
    trans = trans.scatter(-1, x_t[..., None], torch.zeros_like(trans))
    diag_fill = 1 - trans.sum(dim=-1, keepdim=True)
    trans = trans.scatter(-1, x_t[..., None], diag_fill)
    return trans


def staggered_score(score, delta_sigma):
    vocab_size = score.shape[-1]
    exp_factor = torch.exp(-delta_sigma)[..., None]
    correction = ((exp_factor - 1) / (vocab_size * exp_factor)) * score.sum(dim=-1, keepdim=True)
    return correction + score / exp_factor


def sample_categorical(probs):
    eps = 1e-10
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(probs) + eps) + eps)
    return torch.argmax(torch.log(probs + eps) + gumbel_noise, dim=-1)


def decode_bytes(indices):
    return bytes(int(i) for i in indices.cpu().numpy()).decode("utf-8", errors="replace")


@torch.no_grad()
def sample(model, config, steps=128, length=256, device="cuda", verbose=True):
    sigma_min, sigma_max = 1e-4, 25
    noise = GeometricNoise(sigma_min=sigma_min, sigma_max=sigma_max)

    eps = 1e-5
    timesteps = torch.linspace(1, eps, steps + 1, device=device)
    step_size = (1 - eps) / steps

    vocab_size = config.vocab_size
    x = torch.randint(0, vocab_size, (1, length), device=device)

    for i in range(steps + 1):
        t = timesteps[i] * torch.ones(x.shape[0], 1, device=device)
        curr_sigma_bar = noise(t)[0]

        if i < steps:
            next_sigma_bar = noise(t - step_size)[0]
            delta_sigma = curr_sigma_bar - next_sigma_bar
        else:
            delta_sigma = curr_sigma_bar

        log_score = model(x, curr_sigma_bar)
        score = torch.exp(log_score)

        stag_score = staggered_score(score, delta_sigma)
        probs = stag_score * transition(x, delta_sigma, vocab_size)
        x = sample_categorical(probs)

        if verbose and (i % 32 == 0 or i == steps):
            print(f"  step {i}/{steps}")

    return decode_bytes(x[0])


def print_wrapped(text, width=80):
    for p in text.splitlines():
        print(textwrap.fill(p, width=width) if p else "")


def main():
    parser = argparse.ArgumentParser(description="Sample from byte-level SEDD")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to local checkpoint (downloads from HF if not set)")
    parser.add_argument("--steps", type=int, default=128,
                        help="Number of denoising steps")
    parser.add_argument("--length", type=int, default=256,
                        help="Sequence length in bytes")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (default: cuda if available)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        print(f"Downloading checkpoint from {REPO_ID}...")
        ckpt_path = download_checkpoint()

    print(f"Loading model from {ckpt_path}...")
    model, config = load_model(ckpt_path, device)

    print(f"Sampling {args.length} bytes with {args.steps} denoising steps...\n")
    text = sample(model, config, steps=args.steps, length=args.length, device=device)

    print("\n" + "=" * 60)
    print_wrapped(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
