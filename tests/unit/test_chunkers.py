import hashlib
from itertools import pairwise

import pytest

from documind.ingestion.chunkers import FixedChunker, StructureChunker, get_chunker
from documind.ingestion.types import Block
from documind.tokens import count_tokens


def words(n: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


# ---- fixed


def test_fixed_no_chunk_exceeds_the_limit_and_covers_all_text():
    text = words(2000)

    chunks = FixedChunker(100, 20).chunk([Block(text=text)])

    assert len(chunks) > 1
    assert all(c.token_count <= 100 for c in chunks)
    assert chunks[0].content.startswith("word0 ")
    assert chunks[-1].content.endswith("word1999")


def test_fixed_consecutive_chunks_overlap():
    chunks = FixedChunker(100, 20).chunk([Block(text=words(2000))])

    for a, b in pairwise(chunks):
        assert " ".join(a.content.split()[-3:]) in b.content


def test_fixed_zero_overlap_loses_nothing():
    text = words(1000)

    chunks = FixedChunker(50, 0).chunk([Block(text=text)])

    assert "".join(c.content for c in chunks).replace(" ", "") == text.replace(" ", "")


def test_fixed_keeps_multibyte_characters_intact():
    text = "🦙🧠 ñandú 日本語のテキスト " * 200

    chunks = FixedChunker(17, 0).chunk([Block(text=text)])

    joined = "".join(c.content for c in chunks)
    assert "�" not in joined
    assert joined.replace(" ", "") == text.replace(" ", "")


def test_fixed_cites_the_page_holding_most_of_the_chunk():
    blocks = [Block(text=words(300, "a"), page=1), Block(text=words(300, "b"), page=2)]

    chunks = FixedChunker(200, 50).chunk(blocks)

    for c in chunks:
        b = len([w for w in c.content.split() if w.startswith("b")])
        a = len([w for w in c.content.split() if w.startswith("a")])
        assert c.page == (1 if a >= b else 2)
    assert {c.page for c in chunks} == {1, 2}


def test_fixed_keeps_heading_path():
    chunks = FixedChunker(50, 0).chunk([Block(text=words(10), heading_path=["A", "B"])])

    assert chunks[0].heading_path == ["A", "B"]


# ---- structure


def test_structure_packs_paragraphs_up_to_the_limit():
    paragraphs = [words(20, f"p{i}x") for i in range(10)]

    chunks = StructureChunker(200, 20).chunk([Block(text="\n\n".join(paragraphs))])

    assert len(chunks) > 1
    assert all(c.token_count <= 200 for c in chunks)
    # no paragraph is cut in half
    assert "\n\n".join(c.content for c in chunks) == "\n\n".join(paragraphs)


def test_structure_never_crosses_a_heading_or_page():
    blocks = [
        Block(text="alpha", heading_path=["A"]),
        Block(text="beta", heading_path=["B"]),
        Block(text="gamma", page=1),
        Block(text="delta", page=2),
    ]

    chunks = StructureChunker(200, 0).chunk(blocks)

    assert [(c.content, c.heading_path, c.page) for c in chunks] == [
        ("alpha", ["A"], None),
        ("beta", ["B"], None),
        ("gamma", [], 1),
        ("delta", [], 2),
    ]


def test_structure_merges_blocks_of_the_same_section():
    blocks = [Block(text="one"), Block(text="two")]   # text files give one block per paragraph

    assert [c.content for c in StructureChunker(200, 0).chunk(blocks)] == ["one\n\ntwo"]


def test_structure_long_paragraph_falls_back_to_overlapping_windows():
    long = words(1000)
    blocks = [Block(text=f"short intro\n\n{long}\n\nshort outro", heading_path=["S"])]

    chunks = StructureChunker(100, 20).chunk(blocks)

    assert chunks[0].content == "short intro"
    assert chunks[-1].content == "short outro"
    middle = chunks[1:-1]
    assert len(middle) > 1
    assert all(c.token_count <= 100 and c.heading_path == ["S"] for c in middle)
    assert " ".join(middle[0].content.split()[-3:]) in middle[1].content


def test_chunk_is_stable_under_an_edit_elsewhere():
    paragraphs = [words(20, f"p{i}x") for i in range(8)]
    before = StructureChunker(100, 0).chunk([Block(text=t, heading_path=[str(i)]) for i, t in enumerate(paragraphs)])

    paragraphs[0] = "edited " + paragraphs[0]
    after = StructureChunker(100, 0).chunk([Block(text=t, heading_path=[str(i)]) for i, t in enumerate(paragraphs)])

    unchanged = {c.content_hash for c in before} & {c.content_hash for c in after}
    assert len(unchanged) == len(before) - 1


# ---- shared


@pytest.mark.parametrize("chunker", [FixedChunker(100, 10), StructureChunker(100, 10)])
def test_chunk_fields(chunker):
    chunks = chunker.chunk([Block(text=words(500))])

    assert [c.index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.token_count == count_tokens(c.content)
        assert c.content_hash == hashlib.sha256(c.content.encode()).hexdigest()


@pytest.mark.parametrize("chunker", [FixedChunker(100, 10), StructureChunker(100, 10)])
def test_special_token_text_is_treated_as_text(chunker):
    assert "<|endoftext|>" in chunker.chunk([Block(text="before <|endoftext|> after")])[0].content


@pytest.mark.parametrize(
    ("strategy", "size", "overlap"),
    [("fixed", 0, 0), ("fixed", 100, 100), ("fixed", 100, -1), ("semantic", 100, 10)],
)
def test_get_chunker_rejects_bad_settings(strategy, size, overlap):
    with pytest.raises(ValueError):
        get_chunker(strategy, size, overlap)
