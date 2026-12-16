# Local RAG Notes Assistant

A local retrieval assistant that answers questions from your own Markdown and text notes, with source citations, and sends no data anywhere.

Built as a portfolio and lab project by Ravi Patha, an IT support professional in the Macarthur region of NSW exploring practical AI automation. Python 3 standard library only.

## What this is, and what it is not

Retrieval-augmented generation (RAG) has two stages. The retrieval stage finds the passages in your documents that are relevant to a question. The generation stage uses a language model to write an answer from those passages.

This project implements the retrieval stage properly and stops there on purpose:

- Notes are split into paragraph based chunks.
- Chunks are indexed with TF-IDF vectors.
- Questions are ranked against chunks by cosine similarity.
- Answers are extractive: the best matching sentences are quoted from your notes, each with a citation naming the source file and chunk.

There is no LLM generation step and no external API call, so no note content leaves the machine. That also means answers cannot invent facts beyond what the notes say. A local or hosted language model could later be added on top of the retrieved chunks, with the citations kept for checking.

## Usage

Ask a question of the included sample notes:

```bash
python3 rag_assistant.py "How should I roll out DMARC to reject?"
```

Point it at your own notes folder:

```bash
python3 rag_assistant.py "What is our backup restore process?" --notes ~/my-notes --top-k 5
```

JSON output is available with `--json`.

## Sample notes

The `sample_notes` folder contains three short notes written for this project, covering email security basics, accounts and backups, and practical AI automation. They are sample content, not client documentation.

## Limitations

- TF-IDF matches words, not meaning. A question using very different wording from the notes may rank poorly. Embedding based retrieval would handle synonyms better, at the cost of a model dependency.
- Extractive answers quote sentences. They do not summarise across documents or reason about conflicting notes.
- Chunking is paragraph based and simple. Large structured documents would benefit from heading aware splitting, which is partly handled here.
- The index is rebuilt on each run. That is fine for a notes folder and keeps the tool simple, but it would not scale to a large document library.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
