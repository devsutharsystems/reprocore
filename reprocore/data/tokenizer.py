"""A local UTF-8 byte tokenizer for debugging the training pipeline."""

from collections.abc import Iterable
from typing import ClassVar


class ByteTokenizer:
    """Map UTF-8 bytes to IDs 0–255 and reserve ID 256 for end of document."""

    eod_token_id: ClassVar[int] = 256
    vocab_size: ClassVar[int] = 257

    def encode(self, text: str, *, add_eod: bool = False) -> list[int]:
        """Encode literal text as UTF-8 and optionally append an EOD token."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = list(text.encode("utf-8"))
        if add_eod:
            ids.append(self.eod_token_id)
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        """Decode UTF-8 strictly, optionally omitting EOD IDs before decoding.

        EOD IDs raise ValueError by default. Invalid UTF-8 raises
        UnicodeDecodeError, including when a window cuts through a character.
        """
        data = bytearray()
        for position, token_id in enumerate(ids):
            if type(token_id) is not int:
                raise TypeError(f"token ID at position {position} must be an integer")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(
                    f"token ID {token_id} at position {position} is invalid"
                )
            if token_id == self.eod_token_id:
                if not skip_special_tokens:
                    raise ValueError("EOD token requires skip_special_tokens=True")
                continue
            data.append(token_id)
        return data.decode("utf-8")
