"""
Character-level tokenizer.
Builds a vocabulary from text and provides encode/decode methods.
"""


class CharTokenizer:
    """
    Character-level tokenizer that maps each unique character to an integer.

    Example:
        >>> tokenizer = CharTokenizer("hello world")
        >>> tokenizer.encode("hello")
        [1, 2, 3, 3, 4]
        >>> tokenizer.decode([1, 2, 3, 3, 4])
        'hello'
    """

    def __init__(self, text: str):
        """
        Build vocabulary from the given text.

        Args:
            text: Training text to build the character vocabulary from.
        """
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.char_to_idx = {c: i for i, c in enumerate(chars)}
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}

    def encode(self, text: str) -> list[int]:
        """Convert a string to a list of token indices."""
        return [self.char_to_idx[c] for c in text]

    def decode(self, indices: list[int]) -> str:
        """Convert a list of token indices back to a string."""
        return "".join(self.idx_to_char[i] for i in indices)

    def __repr__(self) -> str:
        chars = "".join(self.idx_to_char[i] for i in range(self.vocab_size))
        return f"CharTokenizer(vocab_size={self.vocab_size}, chars='{chars}')"
