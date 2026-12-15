# Eval corpus

| File | Type | Source |
|---|---|---|
| `kpathsea.pdf` | PDF, 30 pages | First 30 pages of the Kpathsea manual (TeX Live), copyright Karl Berry & Olaf Weber. Distributed under the manual's own permission notice, which is kept on page 2. |
| `larkspur-handbook.md` | Markdown | Fictional operations handbook written for these evals. |
| `larkspur-api.html` | HTML | Fictional API reference written for these evals. |

The two Larkspur documents are invented, so the model can't answer from memory: a correct
answer has to come from retrieval. They are full of exact identifiers (error codes, header
names, limits) where keyword search should beat vector search.
