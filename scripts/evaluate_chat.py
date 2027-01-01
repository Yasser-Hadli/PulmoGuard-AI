"""Measure the chat agents on data/rag/eval/chat_questions.json.

`routing` compares the chosen agents with the expected ones. `answers` also runs the
documentary questions and reports retrieval, citations and the verifier's findings.
Both need Ollama. `answers` also needs the indexed corpus in Qdrant.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend import agents  # noqa: E402
from src.backend.assistant import chat_model, graph  # noqa: E402

QUESTIONS = ROOT / "data/rag/eval/chat_questions.json"


def routing(questions: list[dict], use_model: bool) -> list[dict]:
    rows = []
    for item in questions:
        # A selected exam is declared, as in a folder that already holds a radiograph.
        state = {"question": item["question"], "history": item.get("history", []), "exam": {"id": "evaluation"}}
        plan = agents.plan_message(state, chat_model() if use_model else None)
        rows.append({"id": item["id"], "question": item["question"], "expected": item["expected_agents"],
                     "agents": plan["task_names"], "planner": plan["planner"],
                     "correct": sorted(plan["task_names"]) == sorted(item["expected_agents"])})
    return rows


def answers(questions: list[dict]) -> list[dict]:
    rows = []
    for item in questions:
        if "documentation" not in item["expected_agents"]:
            continue
        started = perf_counter()
        result = graph.invoke({"question": item["question"], "history": item.get("history", []),
                               "exam": None, "exam_count": 0})
        block = next((block for block in result["blocks"] if block["type"] == "documentary"), {})
        text = " ".join(passage["text"] for passage in block.get("passages", [])).casefold()
        check = block.get("check")
        rows.append({
            "id": item["id"], "question": result["resolved_question"], "answer": block.get("text"),
            "passages": len(block.get("passages", [])),
            "retrieved": any(keyword in text for keyword in item["keywords"]),
            "answered": check is not None, "check": check, "seconds": round(perf_counter() - started, 1),
        })
        print(rows[-1]["id"], "rédigée" if check else "extraits seuls", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("routing", "answers"))
    parser.add_argument("--rules-only", action="store_true", help="Évaluer le routage sans modèle de langage")
    parser.add_argument("--timeout", type=float, help="Délai des agents en secondes, pour une machine lente")
    parser.add_argument("--output", type=Path, help="Fichier JSON des résultats détaillés")
    args = parser.parse_args()
    if args.timeout:
        agents.PLANNER_TIMEOUT = agents.VERIFIER_TIMEOUT = args.timeout
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.part == "routing":
        rows = routing(questions, not args.rules_only)
        for row in rows:
            if not row["correct"]:
                print(f"{row['id']} {row['question']} : {row['agents']} au lieu de {row['expected']}")
        print(f"Routage correct : {sum(row['correct'] for row in rows)}/{len(rows)}")
    else:
        rows = answers(questions)
        total = len(rows)
        print(f"Passage attendu trouvé : {sum(row['retrieved'] for row in rows)}/{total}")
        print(f"Réponses rédigées avec citations : {sum(row['answered'] for row in rows)}/{total}")
        print(f"Sans alerte du vérificateur : "
              f"{sum(bool(row['check']) and row['check']['status'] in ('ok', 'partial') for row in rows)}/{total}")
    if args.output:
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
