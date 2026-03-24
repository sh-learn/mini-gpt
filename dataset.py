"""
Dataset module for preparing training data.
Converts tokenized text into input-target pairs for next-token prediction.
"""

import torch

from tokenizer import CharTokenizer


class TextDataset:
    """
    Prepares character-level text data for language model training.

    Tokenizes the full text and provides random batch sampling
    for next-token prediction training.

    Args:
        text: Raw training text.
        tokenizer: CharTokenizer instance.
        seq_len: Length of each training sequence.
    """

    def __init__(self, text: str, tokenizer: CharTokenizer, seq_len: int = 32):
        self.seq_len = seq_len
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        print(f"Dataset: {len(self.data)} tokens, seq_len={seq_len}")

    def get_batch(self, batch_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a random batch of input-target pairs.

        For each sample, input is data[i : i+seq_len] and
        target is data[i+1 : i+seq_len+1] (shifted by one position).

        Args:
            batch_size: Number of samples per batch.

        Returns:
            x: Input tensor of shape (batch_size, seq_len).
            y: Target tensor of shape (batch_size, seq_len).
        """
        max_start = len(self.data) - self.seq_len - 1
        indices = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([self.data[i : i + self.seq_len] for i in indices])
        y = torch.stack([self.data[i + 1 : i + self.seq_len + 1] for i in indices])
        return x, y
