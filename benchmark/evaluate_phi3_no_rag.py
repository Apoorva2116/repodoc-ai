
import json
import time
import requests
from pathlib import Path

# --------------------------------------------------
# Phi-3 Mini NO-RAG benchmark
# Uses the same 40 questions as the RAG benchmark.
# No repository chunks are retrieved or supplied.
# --------------------------------------------------

QUESTIONS_FILE = Path("benchmark/questions.json")
OUTPUT_FILE = Path("benchmark/results_phi3_no_rag.json")

MODEL = "phi3:mini"
OLLAMA_URL = "http://localhost:11434/api/generate"

def load_questions():
    with QUESTIONS_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Support either a list or a dictionary containing questions.
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("questions", "data", "items"):
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(
        "Could not find the questions list in benchmark/questions.json"
    )


def get_question_text(item):
    for key in ("question", "query", "prompt"):
        if isinstance(item.get(key), str):
            return item[key]
    raise ValueError(f"Question text not found in: {item}")


def generate_answer(question):
    # Deliberately no repository context and no retrieved chunks.
    prompt = f"""
You are a software engineering assistant.

Answer the following question using your general pretrained knowledge.
You do NOT have access to the target software repository or its files.
Do not pretend that you inspected any source code.
If the question requires details specific to an unseen repository,
clearly say that you cannot determine the repository-specific answer.

Question:
{question}

Answer:
"""

    start = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=600
    )
    response.raise_for_status()

    result = response.json()
    elapsed = time.perf_counter() - start

    return result.get("response", "").strip(), round(elapsed, 2)


def main():
    questions = load_questions()
    results = []

    # Resume safely if the script is interrupted.
    if OUTPUT_FILE.exists():
        try:
            existing = json.loads(
                OUTPUT_FILE.read_text(encoding="utf-8")
            )
            if isinstance(existing, list):
                results = existing
        except (json.JSONDecodeError, OSError):
            results = []

    completed = {
        str(r.get("question_id", r.get("id", r.get("question", ""))))
        for r in results
    }

    print(f"Model: {MODEL}")
    print(f"Total benchmark questions: {len(questions)}")
    print(f"Already saved: {len(results)}")
    print("Mode: NO RAG — no repository chunks provided\n")

    for index, item in enumerate(questions, start=1):
        question = get_question_text(item)
        question_id = item.get("id", index)
        resume_key = str(
            item.get("question_id", item.get("id", question))
        )

        if resume_key in completed:
            continue

        print(f"[{index}/{len(questions)}] {question}")

        try:
            answer, latency = generate_answer(question)

            record = {
                "question_id": question_id,
                "question": question,
                "answer": answer,
                "model": MODEL,
                "mode": "no_rag",
                "latency_seconds": latency,
                "retrieved_sources": [],
                "keyword_score": None,
                "source_score": None,
                "hit_at_5": None,
                "unknown_detection": None,
                "false_refusal": None
            }

            print(f"Latency: {latency}s")
            print(f"Answer: {answer[:350]}\n")

        except Exception as exc:
            print(f"ERROR on question {question_id}: {exc}")
            continue

        results.append(record)
        completed.add(resume_key)

        # Save after every question so progress is not lost.
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp_file = OUTPUT_FILE.with_suffix(".tmp")
        temp_file.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temp_file.replace(OUTPUT_FILE)

    print("\nNo-RAG generation finished.")
    print(f"Saved {len(results)} records to {OUTPUT_FILE}")
    print(
        "Next: apply the existing benchmark scoring functions "
        "to these answers before comparing with the RAG results."
    )


if __name__ == "__main__":
    main()
