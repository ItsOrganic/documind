# Milestone 2: Upload, extract and chunk

From the spec (`project1_rag_python.pdf`, page 7):

- **Build:** upload endpoint that stores the file locally (or MinIO), extractors for PDF/Markdown/HTML/TXT, both chunking strategies, and a debug CLI that prints chunks with token counts, page and heading path.
- **Learn:** why chunk size matters, overlap, token vs character limits, keeping metadata for citations.
- **Done when:** a 30-page PDF becomes about 60 to 120 sensible chunks and you can explain each setting.

## Status: complete

| Check | Result |
|---|---|
| Upload stores the file | Yes, `POST /collections/{id}/documents` saves to `storage/uploads/` |
| Extractors for all 4 types | Yes |
| Both chunking strategies | Yes, `fixed` and `structure`, chosen with `CHUNK_STRATEGY` |
| Debug CLI | Yes, `python -m documind.ingestion.debug` |
| 30-page PDF gives 60-120 chunks | Yes: **81** chunks (kpathsea manual) and **63** chunks (dvipdfmx manual) with `structure`, 300/50 |
| Tests | 54 pass, covering extractors, cleaner, chunkers and upload |

**Chunks aren't stored yet.** The upload runs the whole pipeline and returns `chunk_count`, then throws the chunks away. There's no database until M3.

## How it fits together

```
POST /collections/{id}/documents         documents.py: I/O only
   detect type -> save file + SHA-256
   await run_in_threadpool(ingest, path, kind)
        |
ingest(path, kind)                       pipeline.py: no FastAPI, the M9 worker reuses it
   get_extractor(kind).extract(path)  -> list[Block]   text + page / heading_path
   clean(blocks)                      -> list[Block]   footers, hyphens, whitespace
   chunker.chunk(blocks)              -> list[Chunk]   text + metadata + token count + hash
```

| File | Job |
|---|---|
| `documind/tokens.py` | tiktoken wrapper; ingestion now, LLM budgeting in M4 |
| `ingestion/detect.py` | file type check (moved out of the router, because the CLI needs it too) |
| `ingestion/cleaner.py` | removes repeated headers/footers, fixes hyphenated line breaks, collapses whitespace |
| `ingestion/chunkers/` | `fixed.py`, `structure.py`, shared helpers in `build.py`, registry in `__init__.py` |
| `ingestion/pipeline.py` | `ingest()` |
| `ingestion/debug.py` | the debug CLI |

Try it:

```bash
uv run python -m documind.ingestion.debug some.pdf --strategy structure --size 300 --overlap 50
uv run python -m documind.ingestion.debug some.pdf --strategy fixed --size 800 --overlap 100 --summary
```

## Explaining each setting

| Setting | Default | What it does | Too low | Too high |
|---|---|---|---|---|
| `CHUNK_STRATEGY` | `structure` | How text is split | n/a | n/a |
| `CHUNK_SIZE` | `300` | Maximum tokens per chunk | Chunks lack context; "it" no longer has a referent | Several topics blur into one vector; prompts get long |
| `CHUNK_OVERLAP` | `50` | Tokens repeated between neighbouring windows. Fixed: every window. Structure: only when a paragraph is split | Facts on a boundary get cut in half | Duplicate text, more embedding cost, repeated results |
| `TOKENIZER_ENCODING` | `cl100k_base` | How tokens are counted | n/a | n/a |
| `MAX_UPLOAD_MB` | `50` | Upload limit (413 above it) | Rejects real documents | One upload can fill the disk |

The size and overlap defaults are **starting values, not proven best values**. Nothing has measured retrieval quality yet. M6 does that.

## The Learn items

### Why chunk size matters

Each chunk becomes **one embedding vector**, and one vector can only represent roughly one idea.

- **Too large:** a chunk about installation, licensing and troubleshooting gets a vector that's an average of all three, so it's a weak match for each. It also sends mostly irrelevant text to the LLM, which is what "noisy retrieval" means.
- **Too small:** the chunk matches sharply, but the answer may need the sentence next to it. The LLM gets "Set it to 5" with no idea what "it" is.

### Overlap

Without overlap, a fact on a window boundary is cut in half, and neither half matches well. Overlap repeats the end of one window at the start of the next, so anything shorter than the overlap appears whole in at least one chunk.

It has a cost. At 300/50 on the kpathsea PDF, fixed chunking stored 21,694 tokens for an 18,093-token document, **20% extra** to embed and store. Structure chunking stored 18,183.

### Tokens vs characters

LLMs and embedding models have limits in tokens, and billing is in tokens. Characters are a poor stand-in: tokens per character varies a lot across prose, code, URLs and non-English text, so a character limit can't guarantee you stay under a token limit.

`cl100k_base` is OpenAI's tokenizer, and `nomic-embed-text` and `llama3.2` use their own. So **our counts are close estimates for those models**, which is why you should leave a margin under a hard model limit. Don't try to fill the limit exactly.

### Keeping metadata for citations

M5 has to cite "page 12" or "Setup > Docker". That information only exists at extraction time. If the extractor returned one big string, it would be gone for good. So metadata travels with the text at every stage: `Block` carries it into the chunker and `Chunk` carries it to the database. This is the most important design decision in M2.

## Why this and not that

### Extraction

| Chose | Over | Why |
|---|---|---|
| `Block` list with metadata | Plain string | Page and heading information must survive to reach citations |
| `Protocol` | Abstract base class | Works like a Go interface: match the method and you satisfy it, with no inheritance |
| Registry dict | `if/elif` on file type | A new file type is one class plus one line; the caller never changes |
| PyMuPDF | pypdf | Faster and better reading order. **Trade-off:** AGPL license, fine for a portfolio project but it matters if you sell closed-source software |
| Markdown parser | Regex for `^#` | A regex treats `# comment` in a code block as a heading and misses underlined headings |
| Raw Markdown between headings | Text rendered from tokens | Simpler, and it keeps tables, lists and code intact |
| `html.parser` | `lxml` | No compiled dependency. `lxml` is faster, which doesn't matter at this file size |
| BeautifulSoup and skip rules | `trafilatura`-style article extraction | Predictable and easy to explain. A dedicated library would handle messy web pages better. Reconsider if you ingest scraped pages |
| Fail on no text | Index 0 chunks | A scanned PDF that "succeeds" with nothing is worse than a clear error |

OCR is left out: the spec doesn't ask for it, and it's a big dependency.

### Cleaning

| Chose | Over | Why |
|---|---|---|
| Separate `cleaner.py` | Cleaning in each extractor | Finding a repeated footer means comparing pages; extractors only see one thing at a time |
| Replace digits with `#`, then compare | Exact match | "Page 3" and "Page 4" have to count as the same line |
| Repeat threshold of 50% of pages | Higher, like 90% | Books alternate headers on odd and even pages, so each appears on about half |
| Only check the top and bottom 2 lines | Remove anywhere | A repeated line in the middle of a page is probably content |
| Rewrite spacing only in PDFs | Everywhere | In Markdown and HTML, spacing can carry meaning, like code indentation |

### Chunking

| Chose | Over | Why |
|---|---|---|
| Writing the chunkers ourselves | LangChain text splitters | The point of this project is understanding it. It's also only about 160 lines |
| Token windows | Character windows | Guarantees the limit; see above |
| `structure` as default | `fixed` | Cuts at natural boundaries, gives exact citations, and survives edits (results below) |
| No overlap between whole paragraphs | Overlap everywhere | Whole paragraphs don't cut facts in half, and overlap would break edit stability. **To verify in M6:** an answer spanning two chunks may still miss |
| Citing the page holding most of a window | The page where it starts | A fixed window often starts with overlap from the previous page, which would cite the wrong page. I first suggested "the start" and changed this while building |
| 300/50 default | The spec's 800/100 example | See the next section |
| Single `page` per chunk | Page range | Matches the spec's schema |

### Pipeline and API

| Chose | Over | Why |
|---|---|---|
| `run_in_threadpool(ingest, ...)` | Calling `ingest` directly | Parsing is CPU work with no `await`, so it would freeze every other request. Same mistake as the sync OpenAI client in M1 |
| `ingest()` with no FastAPI in it | Logic in the endpoint | M9 moves the call to a worker without changing anything inside |
| Delete the file and return 422 on extraction failure | Keep the file | No database row exists yet to explain an orphan file. **Revisit in M3,** when `status=failed` can be stored |
| Keep status 202 | 201 for now | The API stays the same when M9 makes it truly asynchronous. Until then, the work is finished by the time 202 returns |
| `os.getenv` | `pydantic-settings` in `config.py` | Matches the existing code. **Should move** when M3 adds database settings |

## What the measurements showed

Two real 30-page PDFs (cut from TeX Live manuals) plus the 11-page spec. All tokens are after cleaning.

| Size/overlap | kpathsea (603 tok/page): fixed | structure | dvipdfmx (406 tok/page): fixed | structure |
|---|---:|---:|---:|---:|
| 200/30 | 107 | 122 | 72 | 95 |
| **300/50** | 73 | **81** | 49 | **63** |
| 400/60 | 54 | 58 | 36 | 48 |
| 500/75 | 43 | 55 | 29 | 35 |
| 800/100 | 26 | 31 | 18 | 30 |

- **The spec's two numbers disagree.** 800/100 gives 18 to 31 chunks, well below its own 60 to 120 target. Structure chunking at 300/50 is the setting in this table that lands in range on both PDFs without going over (200/30 gives 122 on kpathsea). That's why the default is 300.
- **Chunk count follows page density.** Treat 60-120 as a rough sanity check, not a target to tune for.
- **Fixed cuts anywhere.** One real fixed chunk begins `.com/adobe-type-tools/agl-aglfn`, the tail of a URL, and ends mid-sentence at `Thus,`. Structure chunks begin and end on paragraphs.
- **Structure chunks vary more.** On dvipdfmx at 300/50 they range from 13 to 300 tokens, with 2 under 30. Very small chunks are a known weakness, so watch them in M6.
- **Edit stability is the biggest difference.** I added one sentence to page 1 of a 30-page PDF, using 300/50:

| Strategy | Chunks | Unchanged | Must re-embed |
|---|---:|---:|---:|
| fixed | 49 | 0 | **49 (100%)** |
| structure | 63 | 62 | **1 (2%)** |

Inserting text shifts every later window in fixed chunking, so every hash changes. The spec requires "changed files only re-embed changed chunks" (requirement 4). With fixed chunking, that requirement would rarely save anything for an edit near the start of a document.

Speed doesn't separate them: both took about 310 ms on dvipdfmx and 460 ms on kpathsea for the whole pipeline.

**What this doesn't show:** none of it measures whether retrieval finds the right answer. Chunks that look sensible aren't proven to retrieve well.

## How to decide on a chunking strategy

Decide in three steps: narrow it down from what you know, get limits from your models, then test on your own data.

### Step 1: Look at your documents

Run the debug CLI and read 10 to 20 chunks yourself.

| Your documents | Start with | Why |
|---|---|---|
| Docs with clear headings (Markdown, HTML, manuals) | Structure-aware | Authors have already divided topics for you |
| Long PDFs with paragraphs but no real headings | Structure-aware by paragraph | The structure we have is pages and paragraphs |
| Unstructured text (transcripts, OCR, logs) | Fixed with overlap | No reliable boundaries to use |
| Short items (FAQs, tickets, product entries) | One item per chunk | Each is already one idea. Don't merge or split them |
| Code | Split by function or class | Fixed windows cut functions in half |
| Tables | Keep rows with their header | A row without its header has no meaning |
| A mix | Choose by file type | Extractors already branch on type, so chunkers could too |

### Step 2: Look at your questions

The size should fit the answers people need:

| Question style | Example | Lean towards |
|---|---|---|
| Exact fact | "What's the default port?" | Smaller, about 100 to 300 tokens |
| Explanation | "How does indexing work?" | Larger, about 300 to 800 |
| Summary of a whole document | "Summarise this report" | Chunking won't solve it. Retrieving top-5 chunks can't cover a whole document, so use another route |

Those ranges are rules of thumb. Write down 10 real questions before choosing.

### Step 3: Work out the hard limits

1. **Embedding model limit:** `nomic-embed-text` reports a context length of **2048** tokens here, and `text-embedding-3-small` allows 8191. Text past the limit can be silently cut off and never searched. Stay well below, since our token counts are estimates.
2. **Prompt budget:** `top_k x chunk size` has to fit next to the system prompt, the question and the answer. 5 x 300 = 1,500 tokens; 5 x 800 = 4,000. On a CPU-only machine like this one, longer prompts also mean noticeably slower answers.
3. **Citation precision:** can a user check the claim? A large chunk makes a citation less useful, because they have to read 800 tokens to find the sentence.
4. **Storage and cost:** chunks x vector size, plus the overlap overhead measured above.
5. **How often documents change:** frequent edits favour structure-aware. Fixed windows re-embed almost everything after an edit.

### Step 4: Let the evals decide (M6)

Steps 1 to 3 only narrow the options. **The golden dataset decides.**

1. Fix everything else: same embedding model, same top-k, same search mode.
2. Change **one variable at a time**. Run sizes first, then overlap, then strategy.
3. A sensible first grid:
   - Size: 200, 300, 500, 800
   - Overlap: 0, 10%, 20% of the size
   - Strategy: fixed, structure
4. Compare Recall@5 and MRR first, because they're cheap and need no LLM. Then check faithfulness and latency on the best few.
5. Run each change as a config file: `configs/chunk_300_50.yaml`.

Build the dataset carefully: `expected_chunk_ids` depend on one chunking setup, and those IDs stop matching as soon as you rechunk. Match on `document_id` + page, or on a text span of the expected answer, so that you can compare different chunkers fairly.

### Reading the symptoms

Once evals run, failures point to specific fixes:

| Symptom | Likely cause | Try |
|---|---|---|
| Right chunk retrieved but the answer is incomplete | Chunks too small | Larger size, or return neighbouring chunks |
| Right topic but ranked low; low Recall@5 | Chunks too large and mixed | Smaller size |
| Facts missing when they sit near boundaries | Cut in half | More overlap, or structure-aware |
| Results repeat the same text | Too much overlap | Less overlap, or remove near-duplicates |
| Tiny chunks keep being retrieved, with no useful content | Very short sections | Merge small chunks with neighbours |
| Section is found by title words only | Heading isn't in the embedded text | Add `heading_path` to the text before embedding (M3) |
| Exact names or error codes aren't found | Not a chunking problem | Hybrid search (M7) |

The last row matters: **not every retrieval failure is a chunking problem.** Check the failed questions before tuning, or you could spend days on chunk size for a search problem.

### Other strategies, and when they're worth it

The spec only requires fixed and structure-aware. Don't start with these; add one only if evals show the problem it solves.

| Strategy | Idea | Worth it when | Cost |
|---|---|---|---|
| Sentence window | Embed one sentence; return its neighbours | Exact facts, with answers needing context | Many more vectors |
| Parent-child | Search small chunks; return the larger parent | Small chunks match well but lack context | More tables and logic |
| Semantic | Split where embedding similarity between sentences drops | Long text with no structure | Needs embedding calls during chunking, and results shift between runs and models |
| Contextual | An LLM writes a sentence of context for each chunk before embedding | Chunks are meaningless alone, and the budget allows it | One LLM call per chunk |
| Late chunking | Embed the document first, then split the vectors | Many references across chunks | Needs a suitable model; long documents still hit its limit |

## Known limitations

- **Varying chapter headers stay in.** A line like `Chapter 4: TEX directory structure 6` changes by chapter, so it never reaches the 50% threshold. It's a small amount of noise; the kpathsea PDF shows it.
- **Compound words can lose their hyphen.** `well-\nknown` becomes `wellknown`, because it can't be told apart from `exam-\nple`. Only lowercase words are joined, so the damage is limited.
- **PDFs have no heading paths.** Only page numbers, as the spec asks. A paragraph spanning two pages is split in two.
- **Code blocks containing blank lines can be split** across structure chunks in Markdown.
- **No duplicate check.** Re-uploading a file saves another copy. The SHA-256 is returned ready for this check, which needs the database (M3 and M9).
- **`collection_id` isn't validated.** Any UUID is accepted until M3.

## Carry these into later milestones

1. **M3, vector size:** `nomic-embed-text` produces **768**-dimension vectors, and the spec's schema says `VECTOR(1536)`, the size for `text-embedding-3-small`. The dimension must match your embedding model, or inserts will fail.
2. **M3, embedding text:** add `heading_path` in front of the text you embed. Headings aren't in the chunk's `content`, so without this a search for "docker" can miss a section titled Docker.
3. **M6, dataset:** don't tie the golden dataset to chunk IDs alone (see Step 4).
4. **M11, Docker:** tiktoken downloads its encoding file on first use and caches it in the temp folder (`/tmp/data-gym-cache` here). Set `TIKTOKEN_CACHE_DIR` and fetch the file at image build time, or the first upload in a container needs internet access.
