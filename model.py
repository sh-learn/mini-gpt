"""
Mini-GPT Model — A minimal GPT implementation from scratch.

This module implements a decoder-only Transformer (GPT-style) with:
- Multi-Head Self-Attention with causal masking
- Pre-LayerNorm Transformer blocks
- Sinusoidal positional encoding
- Autoregressive text generation

Architecture:
    Input Tokens → Token Embedding → Positional Encoding
    → N × TransformerBlock(LayerNorm → Attention → LayerNorm → FFN)
    → Final LayerNorm → Linear Head → Logits
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention with causal (autoregressive) masking.

    Splits the input into multiple heads, computes scaled dot-product attention
    independently for each head, then concatenates and projects the results.

    Args:
        d_model: Model embedding dimension.
        num_heads: Number of attention heads.
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Projection matrices for Q, K, V and output
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        B, T, D = x.shape

        # Project and reshape to (batch, num_heads, seq_len, d_head)
        Q = self.W_Q(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        K = self.W_K(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        V = self.W_V(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_head)

        # Causal mask: prevent attending to future tokens
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = weights @ V

        # Concatenate heads and project
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_O(out)


class TransformerBlock(nn.Module):
    """
    Pre-LayerNorm Transformer block.

    Structure: x → LayerNorm → Attention → Residual
               → LayerNorm → FFN → Residual

    Args:
        d_model: Model embedding dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward network hidden dimension.
        dropout: Dropout rate.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding (from "Attention Is All You Need").

    Adds position information to token embeddings using sine and cosine
    functions of different frequencies.

    Args:
        d_model: Model embedding dimension.
        max_len: Maximum sequence length supported.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class MiniGPT(nn.Module):
    """
    Minimal GPT (Generative Pre-trained Transformer) model.

    A decoder-only Transformer that predicts the next token autoregressively.

    Args:
        vocab_size: Size of the vocabulary.
        d_model: Embedding dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward hidden dimension.
        num_layers: Number of Transformer blocks.
        max_len: Maximum sequence length.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 3,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding + positional encoding
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

        # Final layer norm and output projection
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass.

        Args:
            tokens: Input token IDs, shape (batch, seq_len).
            targets: Target token IDs for loss computation, shape (batch, seq_len).

        Returns:
            logits: Predicted logits, shape (batch, seq_len, vocab_size).
            loss: Cross-entropy loss if targets are provided, else None.
        """
        x = self.token_emb(tokens) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new_tokens: int = 50) -> torch.Tensor:
        """
        Autoregressive text generation.

        Takes an initial sequence and generates new tokens one at a time,
        each time using the last position's prediction to sample the next token.

        Args:
            tokens: Initial token IDs, shape (1, initial_len).
            max_new_tokens: Number of new tokens to generate.

        Returns:
            Extended token sequence, shape (1, initial_len + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            logits, _ = self(tokens)
            # Take the prediction at the last position
            next_logits = logits[:, -1, :]
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters())
