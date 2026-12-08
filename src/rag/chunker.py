from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


HEADING_RE = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Z0-9 /&,:()\-]{8,})$")


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _segments(markdown: str) -> list[tuple[str, str]]:
    section = "Document"
    segments: list[tuple[str, str]] = []
    buffer: list[str] = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if HEADING_RE.match(line) and len(line) < 180:
            if buffer:
                segments.append((section, " ".join(buffer)))
                buffer = []
            section = re.sub(r"^#+\s*", "", line)
        else:
            buffer.append(line)
    if buffer:
        segments.append((section, " ".join(buffer)))
    return segments


def chunk_document(extracted: dict[str, Any], target_words: int = 220, overlap_words: int = 40) -> list[dict[str, Any]]:
    doc = extracted["document"]
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in extracted["pages"]:
        for section, text in _segments(page["markdown"]):
            words = _words(text)
            if not words:
                continue
            step = max(target_words - overlap_words, 1)
            for start in range(0, len(words), step):
                window = words[start : start + target_words]
                if len(window) < 25 and chunks and chunks[-1]["page"] == page["page"]:
                    chunks[-1]["text"] += " " + " ".join(window)
                    chunks[-1]["word_count"] = len(_words(chunks[-1]["text"]))
                    continue
                text_value = " ".join(window)
                digest = hashlib.sha1(f"{doc['doc_id']}|{page['page']}|{section}|{text_value}".encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                chunks.append({
                    "chunk_id": digest,
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "page": int(page["page"]),
                    "section": section,
                    "text": text_value,
                    "word_count": len(window),
                    "year": doc["year"],
                    "organization": doc["organization"],
                    "source_url": doc["source_url"],
                    "sha256": doc["sha256"],
                    "extraction_method": extracted["extraction"]["method"],
                })
                if start + target_words >= len(words):
                    break
    # Recompute deterministic IDs after any short trailing window was merged.
    for chunk in chunks:
        chunk["word_count"] = len(_words(chunk["text"]))
        chunk["chunk_id"] = hashlib.sha1(
            f"{chunk['doc_id']}|{chunk['page']}|{chunk['section']}|{chunk['text']}".encode()
        ).hexdigest()
    return chunks


def chunk_corpus(extracted_dir: Path, output_file: Path, target_words: int, overlap_words: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted(extracted_dir.glob("*.json")):
        extracted = json.loads(path.read_text(encoding="utf-8"))
        chunks.extend(chunk_document(extracted, target_words, overlap_words))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    return chunks
