#!/usr/bin/env python3
"""Local retrieval assistant for Markdown and text notes.

This implements the retrieval stage of retrieval-augmented generation (RAG):
notes are chunked, indexed with TF-IDF, and the most relevant chunks are
ranked by cosine similarity. Answers are extractive, meaning the tool quotes
the best matching sentences from your own notes and cites the source file.

There is deliberately no LLM generation step and no external API call, so no
note content leaves the machine. A generative model could later be added on
top of the retrieved chunks, but the citations here come straight from the
source text.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "are",
    "what", "how", "why", "when", "should", "i", "we", "you", "do", "does",
    "can", "with", "if", "it", "this", "that", "be", "at", "by", "from",
}
DEFAULT_NOTES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_notes")


@dataclass
class Chunk:
    source: str
    index: int
    text: str


@dataclass
class Result:
    source: str
    chunk_index: int
    score: float
    excerpt: str


def tokenize(text: str) -> list:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS and len(word) > 1]


def chunk_text(text: str, max_chars: int = 700) -> list:
    """Split a note into paragraph based chunks of roughly max_chars."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks = []
    current = ""
    for paragraph in paragraphs:
        # Headings start a fresh chunk so citations stay on topic.
        if paragraph.startswith("#") and current:
            chunks.append(current.strip())
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}" if current else paragraph
        else:
            if current:
                chunks.append(current.strip())
            # A single very long paragraph is split on sentence boundaries.
            if len(paragraph) > max_chars:
                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
                piece = ""
                for sentence in sentences:
                    if len(piece) + len(sentence) + 1 > max_chars and piece:
                        chunks.append(piece.strip())
                        piece = sentence
                    else:
                        piece = f"{piece} {sentence}" if piece else sentence
                current = piece
            else:
                current = paragraph
    if current.strip():
        chunks.append(current.strip())
    return chunks


def load_notes(notes_dir: str) -> list:
    """Load and chunk every .md and .txt file under a directory."""
    chunks = []
    for root, _, files in os.walk(notes_dir):
        for filename in sorted(files):
            if not filename.lower().endswith((".md", ".txt")):
                continue
            path = os.path.join(root, filename)
            relative = os.path.relpath(path, notes_dir)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            for index, piece in enumerate(chunk_text(text)):
                chunks.append(Chunk(source=relative, index=index, text=piece))
    return chunks


class TfidfIndex:
    """TF-IDF vectors over note chunks with cosine similarity search."""

    def __init__(self, chunks):
        self.chunks = chunks
        document_frequency = Counter()
        tokenised = []
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tokenised.append(tokens)
            document_frequency.update(set(tokens))
        total = max(1, len(chunks))
        self.idf = {
            term: math.log((total + 1) / (count + 1)) + 1.0
            for term, count in document_frequency.items()
        }
        self.vectors = [self._vectorise(tokens) for tokens in tokenised]

    def _vectorise(self, tokens) -> dict:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self.idf.get(term, math.log(len(self.chunks) + 1) + 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list:
        query_vector = self._vectorise(tokenize(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            results.append(Result(
                source=chunk.source,
                chunk_index=chunk.index,
                score=round(score, 4),
                excerpt=best_excerpt(chunk.text, query),
            ))
        return results


def best_excerpt(text: str, query: str, max_sentences: int = 2) -> str:
    """Pick the sentences in a chunk that overlap most with the question."""
    query_terms = set(tokenize(query))
    clean = re.sub(r"^#+.*$", "", text, flags=re.MULTILINE)
    sentences = [s.strip().replace("\n", " ") for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not sentences:
        return clean.strip()[:300]
    ranked = sorted(
        sentences,
        key=lambda sentence: len(query_terms & set(tokenize(sentence))),
        reverse=True,
    )
    chosen = [sentence for sentence in ranked[:max_sentences]
              if query_terms & set(tokenize(sentence))]
    return " ".join(chosen) if chosen else sentences[0]


def answer_question(index: TfidfIndex, question: str, top_k: int = 3) -> dict:
    results = index.search(question, top_k=top_k)
    return {"question": question, "results": [asdict(result) for result in results]}


def render_text(payload: dict) -> str:
    lines = [f"Question: {payload['question']}", ""]
    if not payload["results"]:
        lines.append("No matching notes found. Try different words, or add a note on this topic.")
        return "\n".join(lines)
    lines.append("Best matches from your notes (extractive, with citations):")
    for number, result in enumerate(payload["results"], start=1):
        lines.append("")
        lines.append(f"{number}. {result['excerpt']}")
        lines.append(f"   Source: [{result['source']} chunk {result['chunk_index']}] (similarity {result['score']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions of local Markdown or text notes. No data leaves the machine.")
    parser.add_argument("question", help="Question to answer from the notes")
    parser.add_argument("--notes", default=DEFAULT_NOTES, help="Directory of .md and .txt notes")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to return")
    parser.add_argument("--json", action="store_true", help="Print output as JSON")
    args = parser.parse_args(argv)
    if not os.path.isdir(args.notes):
        print(f"Notes directory not found: {args.notes}", file=sys.stderr)
        return 1
    chunks = load_notes(args.notes)
    if not chunks:
        print(f"No .md or .txt notes found in {args.notes}", file=sys.stderr)
        return 1
    payload = answer_question(TfidfIndex(chunks), args.question, top_k=args.top_k)
    print(json.dumps(payload, indent=2) if args.json else render_text(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
