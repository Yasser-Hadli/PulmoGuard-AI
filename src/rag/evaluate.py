from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from .config import get_settings
from .pipeline import RAGPipeline
from .schemas import SearchRequest


def evaluate(use_reranker: bool = False, use_mmr: bool = False, modes: list[str] | None = None) -> dict:
    settings = get_settings()
    questions = json.loads((settings.rag_data_dir / "eval" / "questions.json").read_text(encoding="utf-8"))
    pipeline = RAGPipeline(settings)
    variants = modes or ["bm25", "dense", "hybrid"]
    report = {}
    for mode in variants:
        rows = []
        for item in questions:
            result = pipeline.search(SearchRequest(
                question=item["question"], mode=mode,
                candidate_k=settings.candidate_k, top_k=settings.top_k,
                use_query_intelligence=False, use_reranker=use_reranker, use_mmr=use_mmr,
            ))
            docs = [passage.doc_id for passage in result["_passage_objects"]]
            relevant = set(item["relevant_docs"])
            first_rank = next((rank for rank, doc in enumerate(docs, 1) if doc in relevant), None)
            rows.append({"id": item["id"], "docs": docs, "hit": first_rank is not None, "reciprocal_rank": 1 / first_rank if first_rank else 0})
        report[mode] = {
            f"hit_at_{settings.top_k}": mean(row["hit"] for row in rows),
            f"mrr_at_{settings.top_k}": mean(row["reciprocal_rank"] for row in rows),
            "questions": rows,
        }
    suffix = "_reranked" if use_reranker else ""
    output = settings.rag_data_dir / "eval" / f"retrieval_report{suffix}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument("--mmr", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=["bm25", "dense", "hybrid"])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reranker, args.mmr, args.modes), ensure_ascii=False, indent=2))
