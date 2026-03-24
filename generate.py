"""
Text generation script for Mini-GPT.

Loads a trained model checkpoint and generates text from a given prompt.

Usage:
    python generate.py                              # Default prompt
    python generate.py --prompt "hi"                 # Custom prompt
    python generate.py --max_tokens 100              # Generate more tokens
    python generate.py --checkpoint path/to/model.pth
"""

import argparse

import torch

from model import MiniGPT
from tokenizer import CharTokenizer


def get_device() -> torch.device:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint_path: str, device: torch.device) -> tuple[MiniGPT, CharTokenizer]:
    """
    Load a trained model and tokenizer from a checkpoint.

    Args:
        checkpoint_path: Path to the saved .pth file.
        device: Device to load the model onto.

    Returns:
        model: Loaded MiniGPT model in eval mode.
        tokenizer: Reconstructed CharTokenizer.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_cfg = checkpoint["model_config"]
    model = MiniGPT(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        num_heads=model_cfg.num_heads,
        d_ff=model_cfg.d_ff,
        num_layers=model_cfg.num_layers,
        max_len=model_cfg.max_len,
        dropout=model_cfg.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Reconstruct tokenizer
    idx_to_char = checkpoint["tokenizer_chars"]
    text = "".join(idx_to_char[i] for i in range(len(idx_to_char)))
    tokenizer = CharTokenizer(text)

    return model, tokenizer


def generate(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    device: torch.device = torch.device("cpu"),
) -> str:
    """
    Generate text from a prompt.

    Args:
        model: Trained MiniGPT model.
        tokenizer: CharTokenizer instance.
        prompt: Starting text for generation.
        max_new_tokens: Number of new tokens to generate.
        device: Device to run inference on.

    Returns:
        Generated text string (including the prompt).
    """
    tokens = torch.tensor([tokenizer.encode(prompt)]).to(device)
    generated = model.generate(tokens, max_new_tokens=max_new_tokens)
    return tokenizer.decode([t.item() for t in generated[0]])


def main():
    parser = argparse.ArgumentParser(description="Generate text with Mini-GPT")
    parser.add_argument("--prompt", type=str, default="hello", help="Starting text")
    parser.add_argument("--max_tokens", type=int, default=50, help="Tokens to generate")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/mini_gpt.pth",
        help="Path to model checkpoint",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    print(f"Loading model from {args.checkpoint}...")
    model, tokenizer = load_model(args.checkpoint, device)
    print(f"Model loaded. Parameters: {model.count_parameters():,}")

    print(f"\nPrompt:    '{args.prompt}'")
    result = generate(model, tokenizer, args.prompt, args.max_tokens, device)
    print(f"Generated: '{result}'")


if __name__ == "__main__":
    main()
