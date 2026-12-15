import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"
CORPUS_DIR = DATASET_DIR / "corpus"
GOLDEN_PATH = DATASET_DIR / "golden.jsonl"


@dataclass
class GoldenItem:
    """One question with its expected answer.

    `evidence` holds short spans copied from the source document. A chunk counts as
    relevant when it contains one of them, so the dataset survives re-chunking: chunk
    IDs change every time chunk size changes, the text does not. The matching chunk IDs
    (the spec's expected_chunk_ids) are worked out at run time and stored with each result.
    """

    id: str
    question: str
    expected_answer: str
    document: str | None  # file name in the corpus; None for questions about nothing
    evidence: list[str] = field(default_factory=list)
    answerable: bool = True
    source: str = "hand"  # "hand" or "generated" (LLM-written, then reviewed)


def load_dataset(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    items = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(GoldenItem(**json.loads(line)))
        except (TypeError, json.JSONDecodeError) as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate item ids")
    for item in items:
        if item.answerable and not item.evidence:
            raise ValueError(f"{path}: item {item.id} is answerable but has no evidence")
    return items


def write_dataset(items: list[GoldenItem], path: Path) -> None:
    path.write_text("".join(json.dumps(asdict(i), ensure_ascii=False) + "\n" for i in items))
