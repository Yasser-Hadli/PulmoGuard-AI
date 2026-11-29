from __future__ import annotations

import argparse
import json

from .pipeline import RAGPipeline
from .schemas import AskRequest, SearchRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="PulmoGuard AI RAG commands")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest")
    ingest.add_argument("--force", action="store_true")
    ingest.add_argument("--extractor", choices=["docling", "pypdf"], default="docling")
    search = sub.add_parser("search")
    search.add_argument("question")
    search.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    search.add_argument("--no-reranker", action="store_true")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    sub.add_parser("stats")
    args = parser.parse_args()
    pipeline = RAGPipeline()
    if args.command == "ingest":
        result = pipeline.ingest(args.force, args.extractor)
    elif args.command == "search":
        result = pipeline.search(SearchRequest(question=args.question, mode=args.mode, use_reranker=not args.no_reranker))
        result.pop("_passage_objects", None)
    elif args.command == "ask":
        result = pipeline.ask(AskRequest(question=args.question))
    else:
        result = pipeline.stats()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
