import time
import json
from pathlib import Path
import ollama

MODELS = ["phi3:mini", "codellama:latest"]

PROMPTS = [
    {
        "name": "Python function explanation",
        "prompt": (
            "Explain what a Python function does in exactly two sentences. "
            "Do not provide multiple-choice options."
        ),
    },
    {
        "name": "Code understanding",
        "prompt": (
            "Explain this code briefly:\n"
            "def add(a, b):\n    return a + b\n"
            "print(add(2, 3))"
        ),
    },
    {
        "name": "Insufficient evidence",
        "prompt": (
            "Question: What does the login route do in the realworld-flask "
            "repository?\n"
            "Repository evidence: NONE PROVIDED.\n"
            "If evidence is insufficient, respond exactly: INSUFFICIENT EVIDENCE"
        ),
    },
]

results = []

for test in PROMPTS:
    print(f"\n{'=' * 65}\nTEST: {test['name']}\n{'=' * 65}")

    for model in MODELS:
        print(f"\nRunning {model}...")
        start = time.perf_counter()

        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": test["prompt"]}],
                options={"temperature": 0},
            )
            elapsed = round(time.perf_counter() - start, 2)
            answer = response["message"]["content"].strip()

            print(f"Latency: {elapsed}s")
            print(f"Answer:\n{answer}")

            results.append({
                "test": test["name"],
                "model": model,
                "latency_seconds": elapsed,
                "answer": answer,
                "error": None,
            })

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "test": test["name"],
                "model": model,
                "latency_seconds": None,
                "answer": None,
                "error": str(e),
            })

output = Path("benchmark/model_comparison_results.json")
output.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nResults saved to: {output}")
