import sys
import json
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retrieve import retrieve
from rag.qa import ask_llm
from benchmark.evaluate import (
    detects_unknown,
    keyword_score,
    source_score,
    retrieval_hit,
)

QUESTIONS_FILE = ROOT / "benchmark/questions.json"
OUTPUT_FILE = ROOT / "benchmark/results_codellama_rag.json"
TEMP_FILE = ROOT / "benchmark/results_codellama_rag.tmp"
MODEL = "codellama:latest"
TOP_K = 5


def save_checkpoint(results, complete=False, metrics=None):
    """Atomically save completed question results."""
    data = {
        "model": MODEL,
        "complete": complete,
        "completed_questions": len(results),
        "total_questions": len(json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))),
        "metrics": metrics,
        "results": results,
    }

    TEMP_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(TEMP_FILE, OUTPUT_FILE)


def calculate_metrics(results, questions):
    answerable = [r for r in results if r["type"] == "answerable"]
    unanswerable = [r for r in results if r["type"] != "answerable"]

    def avg(rows, key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return sum(values) / len(values) if values else 0.0

    return {
        "model": f"{MODEL} + RAG",
        "rag": True,
        "top_k": TOP_K,
        "total_questions": len(questions),
        "completed_questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "average_keyword_score": round(avg(answerable, "keyword_score"), 3),
        "average_source_score": round(avg(answerable, "source_score"), 3),
        "hit_at_5": round(avg(answerable, "hit_at_5"), 3),
        "unknown_detection_rate": round(avg(unanswerable, "unknown_detected"), 3),
        "false_refusal_rate": round(avg(answerable, "unknown_detected"), 3),
        "average_latency_seconds": round(avg(results, "latency_seconds"), 3),
    }


def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    # Resume from the last saved checkpoint, if available.
    results_by_id = {}
    if OUTPUT_FILE.exists():
        try:
            saved = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
            if saved.get("model") == MODEL:
                results_by_id = {
                    row["id"]: row for row in saved.get("results", [])
                }
                print(
                    f"Resuming: {len(results_by_id)}/{len(questions)} "
                    "questions already saved."
                )
        except (json.JSONDecodeError, OSError, KeyError):
            print("Existing checkpoint unreadable; starting a new run.")

    print(f"\n{MODEL} + RAG | {len(questions)} questions | top_k={TOP_K}")

    for index, item in enumerate(questions, start=1):
        qid = item["id"]

        if qid in results_by_id:
            print(f"\n[{index}/{len(questions)}] Already saved; skipping ID {qid}.")
            continue

        print(f"\n[{index}/{len(questions)}] {item['question']}", flush=True)
        start = time.perf_counter()

        try:
            retrieved = retrieve(item["question"], top_k=TOP_K)
            answer = ask_llm(item["question"], retrieved, model=MODEL)
        except KeyboardInterrupt:
            save_checkpoint(list(results_by_id.values()))
            print("\nInterrupted. Completed answers are saved; rerun to resume.")
            return
        except Exception as exc:
            save_checkpoint(list(results_by_id.values()))
            print(f"\nQuestion {qid} failed: {exc}")
            print("Completed answers are saved. Fix the issue and rerun to resume.")
            raise

        latency = round(time.perf_counter() - start, 3)
        row = {
            "id": qid,
            "question": item["question"],
            "type": item["type"],
            "answer": answer,
            "retrieved_sources": [r["source"] for r in retrieved],
            "keyword_score": keyword_score(answer, item["gold_keywords"]),
            "source_score": source_score(retrieved, item["gold_sources"]),
            "hit_at_5": retrieval_hit(retrieved, item["gold_sources"]),
            "unknown_detected": detects_unknown(answer),
            "latency_seconds": latency,
        }

        results_by_id[qid] = row

        # Save immediately after each completed question.
        ordered_results = [
            results_by_id[q["id"]]
            for q in questions
            if q["id"] in results_by_id
        ]
        save_checkpoint(ordered_results)

        print(
            f"  keyword={row['keyword_score']:.2f} "
            f"source={row['source_score']:.2f} "
            f"hit@5={row['hit_at_5']} "
            f"unknown={row['unknown_detected']} "
            f"latency={latency:.1f}s",
            flush=True,
        )
        print(f"  Checkpoint saved ({len(results_by_id)}/{len(questions)}).")

    ordered_results = [results_by_id[q["id"]] for q in questions]
    metrics = calculate_metrics(ordered_results, questions)
    save_checkpoint(ordered_results, complete=True, metrics=metrics)

    print("\n--- CODE LLAMA METRICS ---")
    print(json.dumps(metrics, indent=2))
    print(f"\nAll results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
