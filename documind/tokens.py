import os
from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    # lazy: the encoding file is downloaded on first use, not on import
    return tiktoken.get_encoding(os.getenv("TOKENIZER_ENCODING", "cl100k_base"))


def encode(text: str) -> list[int]:
    # disallowed_special=(): a document containing "<|endoftext|>" is just text, not an error
    return _encoding().encode(text, disallowed_special=())


def decode_bytes(tokens: list[int]) -> bytes:
    return _encoding().decode_bytes(tokens)


def count_tokens(text: str) -> int:
    return len(encode(text))
