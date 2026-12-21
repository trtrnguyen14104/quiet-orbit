"""OpenAI managed chunking and local estimates over the final Markdown."""

from functools import cache

import tiktoken

SIZE = 800
OVERLAP = 100
ENCODING = "cl100k_base"


def remote_strategy() -> dict:
    return {"type": "static", "static": {
        "max_chunk_size_tokens": SIZE, "chunk_overlap_tokens": OVERLAP,
    }}


def chunking_strategy() -> dict[str, str | int]:
    strategy = remote_strategy()
    return {"type": strategy["type"], **strategy["static"],
            "estimation_method": "sliding_window", "estimation_encoding": ENCODING}


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def token_count(text: str) -> int:
    return len(_encoding().encode_ordinary(text))


def chunks_for_tokens(count: int) -> int:
    if count <= SIZE:
        return int(count > 0)
    stride = SIZE - OVERLAP
    return 1 + (count - SIZE + stride - 1) // stride


def estimate_chunks(text: str) -> int:
    return chunks_for_tokens(token_count(text))
