"""
Training script for Mini-GPT.

Usage:
    python train.py                          # Train with default settings
    python train.py --num_steps 1000         # Train for 1000 steps
    python train.py --d_model 128 --num_layers 4  # Larger model
"""

import argparse
import os

import torch

from config import ModelConfig, TrainConfig
from dataset import TextDataset
from model import MiniGPT
from tokenizer import CharTokenizer

# Sample training text (repeat to create a small corpus)
TRAINING_TEXT = "hello world, this is a mini gpt model. " * 50


def get_device() -> torch.device:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(model_cfg: ModelConfig, train_cfg: TrainConfig):
    """
    Run the training loop.

    Args:
        model_cfg: Model architecture configuration.
        train_cfg: Training hyperparameters.
    """
    device = get_device()
    print(f"Using device: {device}")

    # Prepare data
    tokenizer = CharTokenizer(TRAINING_TEXT)
    model_cfg.vocab_size = tokenizer.vocab_size
    print(f"Tokenizer: {tokenizer}")

    dataset = TextDataset(TRAINING_TEXT, tokenizer, seq_len=train_cfg.seq_len)

    # Create model
    model = MiniGPT(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        num_heads=model_cfg.num_heads,
        d_ff=model_cfg.d_ff,
        num_layers=model_cfg.num_layers,
        max_len=model_cfg.max_len,
        dropout=model_cfg.dropout,
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)

    # Training loop
    print(f"\nTraining for {train_cfg.num_steps} steps...")
    print("-" * 40)

    for step in range(train_cfg.num_steps):
        x, y = dataset.get_batch(train_cfg.batch_size)
        x, y = x.to(device), y.to(device)

        logits, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        if step % train_cfg.log_interval == 0:
            print(f"Step {step:4d} | Loss = {loss.item():.4f}")

    print("-" * 40)
    print(f"Final loss: {loss.item():.4f}")

    # Save model
    os.makedirs(os.path.dirname(train_cfg.save_path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "tokenizer_chars": {v: k for k, v in tokenizer.char_to_idx.items()},
        },
        train_cfg.save_path,
    )
    print(f"Model saved to {train_cfg.save_path}")

    # Quick generation demo
    print("\n--- Generation Demo ---")
    prompt = "hello"
    tokens = torch.tensor([tokenizer.encode(prompt)]).to(device)
    generated = model.generate(tokens, max_new_tokens=50)
    result = tokenizer.decode([t.item() for t in generated[0]])
    print(f"Prompt:    '{prompt}'")
    print(f"Generated: '{result}'")

    return model, tokenizer


def parse_args():
    """Parse command-line arguments to override default config."""
    parser = argparse.ArgumentParser(description="Train Mini-GPT")

    # Model args
    parser.add_argument("--d_model", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--d_ff", type=int, default=256, help="FFN hidden dimension")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of Transformer blocks")

    # Training args
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    model_cfg = ModelConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_steps=args.num_steps,
        learning_rate=args.lr,
    )

    train(model_cfg, train_cfg)
