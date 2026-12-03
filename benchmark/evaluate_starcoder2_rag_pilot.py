import json
import sys
import time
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
OUTPUT_FILE = ROOT / "benchmark/results_starcoder2_rag_pilot.json"
MODEL = "starcoder2:3b"
TOP_K = 5
PILOT_SIZE = 5


def main():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    pilot = questions[:PILOT_SIZE]
    results = []

    print(f"\n{MODEL} + RAG | Pilot: {len(pilot)} questions | top_k={TOP_K}")
    print("Results will be saved separately from your existing benchmarks.")

    for index, item in enumerate(pilot, start=1):
        print(f"\n[{index}/{len(pilot)}] {item['question']}", flush=True)
        start = time.perf_counter()

        try:
            retrieved = retrieve(item["question"], top_k=TOP_K)
            answer = ask_llm(item["question"], retrieved, model=MODEL)
        except KeyboardInterrupt:
            print("\nInterrupted. Completed pilot results are saved.")
            break
        except Exception as exc:
            print(f"\nQuestion {item['id']} failed: {exc}")
            break

        latency = round(time.perf_counter() - start, 3)
        row = {
            "id": item["id"],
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
        results.append(row)

        # Save after every completed question.
        OUTPUT_FILE.write_text(
            json.dumps({
                "model": MODEL,
                "rag": True,
                "top_k": TOP_K,
                "completed_questions": len(results),
                "total_questions": len(pilot),
                "results": results,
            }, indent=2),
            encoding="utf-8",
        )

        print(
            f"keyword={row['keyword_score']:.2f} "
            f"source={row['source_score']:.2f} "
            f"hit@5={row['hit_at_5']} "
            f"unknown={row['unknown_detected']} "
            f"latency={latency:.1f}s",
            flush=True,
        )

    print(f"\nPilot saved to: {OUTPUT_FILE}")
    print(f"Completed: {len(results)}/{len(pilot)}")

    answerable = [r for r in results if r["type"] == "answerable"]
    if answerable:
        print(
            "Mean keyword score on completed answerable questions:",
            round(sum(r["keyword_score"] for r in answerable) / len(answerable), 3),
        )
    if results:
        print(
            "Mean latency (seconds):",
            round(sum(r["latency_seconds"] for r in results) / len(results), 2),
        )


if __name__ == "__main__":
    main()
