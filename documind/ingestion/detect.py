import codecs
from pathlib import Path
from typing import Literal

from documind.ingestion.errors import UnsupportedFileType

FileKind = Literal["pdf", "markdown", "html", "text"]

ALLOWED_EXTENSIONS: dict[str, FileKind] = {
    ".pdf": "pdf",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
}
SNIFF_BYTES = 4096


def detect_file_type(filename: str | None, head: bytes) -> FileKind:
    ext = Path(filename or "").suffix.lower()
    kind = ALLOWED_EXTENSIONS.get(ext)
    if kind is None:
        raise UnsupportedFileType(ext or "no extension")

    if kind == "pdf":
        if not head.startswith(b"%PDF-"):
            raise UnsupportedFileType("file is not a valid PDF")
        return kind

    # Text formats: must decode as UTF-8 and contain no null bytes
    if b"\x00" in head:
        raise UnsupportedFileType(f"{ext} file contains binary data")
    try:
        # incremental decoder: a multibyte character cut off at the end of `head` isn't an error
        codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        raise UnsupportedFileType(f"{ext} file is not valid UTF-8 text")

    return kind
