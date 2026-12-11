from documind.ingestion.cleaner import clean
from documind.ingestion.types import Block


def pages(*texts: str) -> list[Block]:
    return [Block(text=t, page=i) for i, t in enumerate(texts, start=1)]


def test_removes_repeated_footer_with_changing_page_number():
    bodies = ["Alpha text.", "Beta text.", "Gamma text.", "Delta text.", "Omega text."]
    blocks = pages(*[f"{body}\n\nACME Manual     Page {i}" for i, body in enumerate(bodies, start=1)])

    assert [b.text for b in clean(blocks)] == bodies


def test_keeps_page_numbers_on_blocks():
    assert [b.page for b in clean(pages("One", "Two"))] == [1, 2]


def test_repeated_line_in_the_middle_of_a_page_is_kept():
    middle = "first\nsecond\nthird\nREPEATED\nfourth\nfifth\nsixth"
    edge = "REPEATED\nsecond\nthird\nfourth\nfifth\nsixth"

    cleaned = clean(pages(edge, edge, edge, middle))

    assert "REPEATED" not in cleaned[0].text
    assert "REPEATED" in cleaned[3].text.split("\n")


def test_short_documents_keep_their_lines():
    assert clean(pages("Same line", "Same line"))[0].text == "Same line"


def test_fixes_hyphenated_line_break_and_collapses_spaces():
    assert clean(pages("an exam-\nple   with\t gaps\n\n\n\nnext"))[0].text == "an example with gaps\n\nnext"


def test_capitalized_word_after_hyphen_is_left_alone():
    assert "Docker-\nCompose" in clean(pages("Docker-\nCompose"))[0].text


def test_markdown_spacing_is_not_rewritten():
    block = Block(text="```\n    indented   code\n```", heading_path=["Usage"])

    assert clean([block])[0].text == block.text


def test_page_with_only_a_footer_is_dropped():
    blocks = pages("Real text.\nFooter 1", "More text.\nFooter 2", "Footer 3", "End.\nFooter 4")

    assert [b.page for b in clean(blocks)] == [1, 2, 4]


def test_table_of_contents_dot_leaders_are_removed():
    from documind.ingestion.cleaner import clean
    from documind.ingestion.types import Block

    [block] = clean([Block(text="Introduction . . . . . . . . 4\nSee e.g. this...", page=1)])
    assert block.text == "Introduction 4\nSee e.g. this..."
