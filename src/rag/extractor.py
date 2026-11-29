from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader


def _clean(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_with_pypdf(pdf_path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(pdf_path))
    return [
        {"page": index, "markdown": _clean(page.extract_text() or "")}
        for index, page in enumerate(reader.pages, start=1)
    ]


def create_docling_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False
    options.do_table_structure = True
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def extract_with_docling(pdf_path: Path, converter=None) -> list[dict[str, Any]]:
    converter = converter or create_docling_converter()
    result = converter.convert(str(pdf_path))
    document = result.document
    pages: list[dict[str, Any]] = []
    for page_number in sorted(document.pages):
        markdown = document.export_to_markdown(page_no=page_number)
        pages.append({"page": int(page_number), "markdown": _clean(markdown)})
    if not pages or sum(len(page["markdown"]) for page in pages) < 200:
        raise ValueError("Docling returned insufficient text")
    return pages


def extract_document(pdf_path: Path, metadata: dict[str, Any], method: str = "docling", converter=None) -> dict[str, Any]:
    fallback = False
    error = None
    try:
        pages = extract_with_docling(pdf_path, converter) if method == "docling" else extract_with_pypdf(pdf_path)
        used_method = method
    except Exception as exc:
        if method != "docling":
            raise
        pages = extract_with_pypdf(pdf_path)
        used_method = "pypdf_fallback"
        fallback = True
        error = f"{type(exc).__name__}: {exc}"

    return {
        "document": metadata,
        "extraction": {"method": used_method, "fallback": fallback, "error": error},
        "pages": pages,
    }


def extract_corpus(raw_dir: Path, metadata_file: Path, output_dir: Path, method: str = "docling") -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    documents = json.loads(metadata_file.read_text(encoding="utf-8"))
    results = []
    converter = create_docling_converter() if method == "docling" else None
    for metadata in documents:
        target = output_dir / f"{metadata['doc_id']}.json"
        if target.exists():
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached.get("pages") and cached.get("document", {}).get("sha256") == metadata["sha256"]:
                results.append(cached)
                continue
        result = extract_document(raw_dir / metadata["filename"], metadata, method, converter)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown = "\n\n".join(f"<!-- page {p['page']} -->\n{p['markdown']}" for p in result["pages"])
        target.with_suffix(".md").write_text(markdown, encoding="utf-8")
        results.append(result)
    return results
