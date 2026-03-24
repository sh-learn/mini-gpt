"""
Hyperparameter configuration for Mini-GPT.
All model and training settings are centralized here for easy experimentation.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""

    vocab_size: int = 0        # Set dynamically based on training text
    d_model: int = 64          # Embedding dimension
    num_heads: int = 4         # Number of attention heads
    d_ff: int = 256            # Feed-forward hidden dimension
    num_layers: int = 3        # Number of Transformer blocks
    max_len: int = 512         # Maximum sequence length
    dropout: float = 0.1       # Dropout rate


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 16       # Batch size
    seq_len: int = 32          # Training sequence length
    num_steps: int = 500       # Number of training steps
    learning_rate: float = 3e-4  # Learning rate
    grad_clip: float = 1.0     # Gradient clipping max norm
    log_interval: int = 100    # Print loss every N steps
    save_path: str = "checkpoints/mini_gpt.pth"  # Model save path
