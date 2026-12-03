import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import keyword_score, detects_unknown

Q = Path("benchmark/questions.json")
RAG = Path("benchmark/results_phi3_rag.json")
NO_RAG = Path("benchmark/results_phi3_no_rag.json")
OUT = Path("benchmark/comparison_phi3_rag_vs_no_rag.json")


def load(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def evaluate(questions, records):
    answers = {r["question"]: r for r in records}
    kw, latencies = [], []
    unknown_correct = false_refusals = 0
    answerable = unanswerable = 0

    for q in questions:
        r = answers.get(q["question"])
        if r is None:
            continue

        answer = r.get("answer", "")
        unknown = detects_unknown(answer)
        latency = r.get("latency_seconds", r.get("latency"))
        if latency is not None:
            latencies.append(float(latency))

        if q["type"] == "answerable":
            answerable += 1
            kw.append(keyword_score(answer, q["gold_keywords"]))
            false_refusals += int(unknown)
        elif q["type"] == "unanswerable":
            unanswerable += 1
            unknown_correct += int(unknown)

    return {
        "completed": len(answers),
        "answerable_scored": answerable,
        "unanswerable_scored": unanswerable,
        "average_keyword_score": sum(kw) / len(kw) if kw else None,
        "unknown_detection_rate": (
            unknown_correct / unanswerable if unanswerable else None
        ),
        "false_refusal_rate": (
            false_refusals / answerable if answerable else None
        ),
        "average_latency_seconds": (
            sum(latencies) / len(latencies) if latencies else None
        ),
    }


def main():
    questions = load(Q)
    rag_records = load(RAG)
    no_rag_records = load(NO_RAG)

    rag = evaluate(questions, rag_records)
    no_rag = evaluate(questions, no_rag_records)

    print("\n========== PHI-3 MINI: RAG vs NO RAG ==========")
    print(f"{'Metric':<32} {'NO RAG':>12} {'RAG':>12}")
    print("-" * 58)

    for label, key in [
        ("Completed questions", "completed"),
        ("Answerable questions scored", "answerable_scored"),
        ("Unanswerable questions scored", "unanswerable_scored"),
        ("Average keyword score", "average_keyword_score"),
        ("Unknown detection rate", "unknown_detection_rate"),
        ("False refusal rate", "false_refusal_rate"),
        ("Average latency (seconds)", "average_latency_seconds"),
    ]:
        a, b = no_rag[key], rag[key]
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"{label:<32} {fmt(a):>12} {fmt(b):>12}")

    done = {r["question"] for r in no_rag_records}
    missing = [q["question"] for q in questions if q["question"] not in done]
    print(f"\nMissing no-RAG questions: {len(missing)}")
    for question in missing:
        print(" -", question)

    OUT.write_text(json.dumps({
        "no_rag": no_rag,
        "rag": rag,
        "missing_no_rag_questions": missing,
        "note": "Hit@5 and source score are retrieval-only RAG metrics."
    }, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {OUT}")


if __name__ == "__main__":
    main()
