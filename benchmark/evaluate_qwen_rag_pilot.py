import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import time
from pathlib import Path

import ollama
from rag.retrieve import retrieve
from rag.qa import build_prompt
from benchmark.evaluate import keyword_score, source_score, retrieval_hit

MODEL = "qwen2.5:3b"
TOP_K = 5
PILOT_SIZE = 5

QUESTIONS_FILE = Path("benchmark/questions.json")
OUTPUT_FILE = Path("benchmark/results_qwen_rag_pilot.json")


def main():
    with QUESTIONS_FILE.open() as f:
        questions = json.load(f)

    # Keep this pilot separate from every existing benchmark.
    questions = questions[:PILOT_SIZE]
    results = []

    for i, item in enumerate(questions, 1):
        question = item.get("question", item.get("query", ""))
        print(f"\n[{i}/{len(questions)}] {question}", flush=True)

        start = time.perf_counter()
        retrieved = retrieve(question, top_k=TOP_K)
        retrieval_seconds = time.perf_counter() - start

        prompt = build_prompt(question, retrieved)

        start = time.perf_counter()
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a repository question-answering assistant. "
                            "Answer using only the supplied repository evidence. "
                            "Be concise and cite relevant file paths. Do not invent "
                            "details. If evidence is insufficient, respond exactly "
                            "INSUFFICIENT EVIDENCE."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                options={"num_predict": 128, "num_ctx": 2048},
            )
            answer = response["message"]["content"].strip()
            generation_seconds = time.perf_counter() - start
        except Exception as exc:
            answer = f"ERROR: {type(exc).__name__}: {exc}"
            generation_seconds = time.perf_counter() - start

        gold_keywords = item.get("gold_keywords", [])
        gold_sources = item.get("gold_sources", [])

        record = {
            "id": item.get("id", i),
            "question": question,
            "model": MODEL,
            "answer": answer,
            "retrieved_sources": [r["source"] for r in retrieved],
            "retrieval_seconds": round(retrieval_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "total_seconds": round(retrieval_seconds + generation_seconds, 3),
            "keyword_score": keyword_score(answer, gold_keywords),
            "source_score": source_score(retrieved, gold_sources),
            "hit_at_5": retrieval_hit(retrieved, gold_sources),
        }
        results.append(record)

        # Save after each question so completed work is preserved.
        OUTPUT_FILE.write_text(json.dumps(results, indent=2))

        print(f"Retrieval: {retrieval_seconds:.2f}s")
        print(f"Generation: {generation_seconds:.2f}s")
        print(f"Answer: {answer[:500]}")
        print(f"Saved to {OUTPUT_FILE}", flush=True)

    completed = [r for r in results if not r["answer"].startswith("ERROR:")]
    print("\nPILOT SUMMARY")
    print(f"Completed: {len(completed)}/{len(questions)}")
    if completed:
        print(f"Average total time: "
              f"{sum(r['total_seconds'] for r in completed) / len(completed):.2f}s")
        print(f"Average keyword score: "
              f"{sum(r['keyword_score'] for r in completed) / len(completed):.3f}")
        print(f"Hit@5: "
              f"{sum(r['hit_at_5'] for r in completed) / len(completed):.3f}")
    print(f"Results: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
