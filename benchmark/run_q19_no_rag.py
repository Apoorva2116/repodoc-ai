import json
import time
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

QUESTIONS_FILE = Path("benchmark/questions.json")
OUTPUT_FILE = Path("benchmark/result_q19_no_rag.json")
MODEL = "phi3:mini"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Find question ID 19 without running any other questions.
with QUESTIONS_FILE.open("r", encoding="utf-8") as f:
    questions = json.load(f)

if isinstance(questions, dict):
    for key in ("questions", "data", "items"):
        if isinstance(questions.get(key), list):
            questions = questions[key]
            break

question = next(
    (q for q in questions if q.get("id") == 19
     or q.get("question_id") == 19),
    None,
)

if question is None:
    raise SystemExit("Question ID 19 was not found. Nothing was run.")

question_text = question["question"]

# No repository files or retrieved context are supplied.
prompt = (
    "Answer the following software engineering question using your "
    "general knowledge only. You do not have access to the repository. "
    "If the answer depends on details of a specific repository that "
    "you cannot know, say so rather than inventing details.\n\n"
    f"Question: {question_text}\n\nAnswer:"
)

payload = json.dumps({
    "model": MODEL,
    "prompt": prompt,
    "stream": False,
}).encode("utf-8")

request = urllib.request.Request(
    OLLAMA_URL,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)

print("Running question 19 only:")
print(question_text)
print("\nWaiting for Ollama...")

start = time.time()

try:
    with urllib.request.urlopen(request, timeout=600) as response:
        data = json.loads(response.read().decode("utf-8"))
except Exception as exc:
    raise SystemExit(
        f"Question failed: {exc}\n"
        "Your existing benchmark results have not been changed."
    )

record = {
    "question_id": 19,
    "question": question_text,
    "answer": data.get("response", "").strip(),
    "model": MODEL,
    "mode": "no_rag",
    "latency_seconds": round(time.time() - start, 3),
    "retrieved_sources": [],
    "keyword_score": None,
    "source_score": None,
    "hit_at_5": None,
    "unknown_detected": None,
    "generated_at": datetime.now(timezone.utc).isoformat(),
}

# Write only to the new output file.
with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(record, f, ensure_ascii=False, indent=2)

print("\nQuestion 19 completed.")
print(f"Answer saved separately to: {OUTPUT_FILE}")
print(f"Latency: {record['latency_seconds']} seconds")
print("\nAnswer:\n")
print(record["answer"])
