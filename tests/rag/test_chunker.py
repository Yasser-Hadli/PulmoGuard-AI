from src.rag.chunker import chunk_document


def test_chunking_keeps_page_and_metadata():
    extracted = {
        "document": {
            "doc_id": "d1",
            "title": "T",
            "year": 2023,
            "organization": "BTS",
            "source_url": "u",
            "sha256": "s",
        },
        "extraction": {"method": "docling"},
        "pages": [
            {
                "page": 2,
                "markdown": "# Acute management\n\n"
                + " ".join(f"word{i}" for i in range(300)),
            }
        ],
    }
    chunks = chunk_document(extracted, target_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert all(chunk["page"] == 2 for chunk in chunks)
    assert all(chunk["section"] == "Acute management" for chunk in chunks)
    assert all(chunk["doc_id"] == "d1" for chunk in chunks)
