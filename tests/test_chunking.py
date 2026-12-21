import pytest
import tiktoken

from src.indexing.chunking import chunks_for_tokens, estimate_chunks, token_count


@pytest.mark.parametrize("tokens,chunks", [
    (0, 0), (1, 1), (799, 1), (800, 1), (801, 2), (1499, 2), (1500, 2),
    (1501, 3), (2200, 3), (2201, 4), (2318, 4),
])
def test_boundaries(tokens, chunks):
    assert token_count(" abc" * tokens) == tokens
    assert chunks_for_tokens(tokens) == estimate_chunks(" abc" * tokens) == chunks


def test_ordinary_markdown():
    text = "# Hà Nội 中文 🎵\nhttps://example.com/?a=9&b=22\n```\n<|endoftext|>\n```\n" * 100
    count = len(tiktoken.get_encoding("cl100k_base").encode(text, disallowed_special=()))
    assert token_count(text) == count
    assert estimate_chunks(text) == chunks_for_tokens(count)
