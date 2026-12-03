import json
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent

QUESTIONS = BASE / "questions.json"
RAG_FILE = BASE / "results_phi3_rag.json"
NO_RAG_FILE = BASE / "results_phi3_no_rag.json"
OUTPUT = BASE / "comparison_metrics.json"


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def keyword_score(answer, keywords):
    if not keywords:
        return 1.0
    answer = (answer or "").lower()
    return sum(k.lower() in answer for k in keywords) / len(keywords)


def detects_unknown(answer):
    answer = (answer or "").lower()
    indicators = [
        "insufficient evidence",
        "not enough evidence",
        "cannot find",
        "can't find",
        "not provided",
        "not mentioned",
        "not specified",
        "does not appear",
        "not available in the repository",
        "repository does not",
        "no evidence",
    ]
    return int(any(p in answer for p in indicators))


def load_results(path):
    data = load_json(path)
    if isinstance(data, dict):
        return data.get("results", [])
    return data


questions = load_json(QUESTIONS)
rag_results = load_results(RAG_FILE)
no_rag_results = load_results(NO_RAG_FILE)

# Join results to the benchmark by question ID.
rag_by_id = {
    r.get("id", r.get("question_id")): r for r in rag_results
}
no_rag_by_id = {
    r.get("id", r.get("question_id")): r for r in no_rag_results
}

answerable_ids = {
    q["id"] for q in questions if q.get("type") == "answerable"
}
unanswerable_ids = {
    q["id"] for q in questions if q.get("type") != "answerable"
}

def average(values):
    return sum(values) / len(values) if values else None


def compute(mode_results, is_rag):
    keyword_scores = []
    source_scores = []
    hit_values = []
    answerable_unknowns = []
    unanswerable_detection = []
    latencies = []

    for q in questions:
        qid = q["id"]
        result = mode_results.get(qid)
        if result is None:
            continue

        answer = result.get("answer", "")
        latency = result.get("latency_seconds")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        if q.get("type") == "answerable":
            keyword_scores.append(keyword_score(answer, q.get("gold_keywords", [])))

            if is_rag:
                retrieved = set(result.get("retrieved_sources", []))
                gold = q.get("gold_sources", [])
                source_scores.append(
                    sum(s in retrieved for s in gold) / len(gold) if gold else 1.0
                )
                hit_values.append(
                    int(any(s in retrieved for s in gold)) if gold else 0
                )

            answerable_unknowns.append(detects_unknown(answer))
        else:
            unanswerable_detection.append(detects_unknown(answer))

    return {
        "questions_found": len(mode_results),
        "answerable_scored": len(keyword_scores),
        "unanswerable_scored": len(unanswerable_detection),
        "average_keyword_score": average(keyword_scores),
        "average_source_score": average(source_scores) if is_rag else None,
        "hit_at_5": average(hit_values) if is_rag else None,
        "unknown_detection_rate": average(unanswerable_detection),
        "false_refusal_rate": average(answerable_unknowns),
        "average_latency_seconds": average(latencies),
        "latency_questions": len(latencies),
    }


comparison = {
    "benchmark_questions": len(questions),
    "rag": compute(rag_by_id, True),
    "no_rag": compute(no_rag_by_id, False),
    "notes": [
        "Keyword score is keyword presence, not a full factual correctness score.",
        "Source score and Hit@5 apply only to RAG because No-RAG does not retrieve sources.",
        "Unknown detection uses the phrase indicators in benchmark/evaluate.py.",
        "False refusal is estimated as the fraction of answerable questions whose answer contains an unknown indicator.",
        "Latency averages include saved records with numeric latency values.",
    ],
}

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(comparison, f, indent=2)

print(json.dumps(comparison, indent=2))
print(f"\nSaved comparison metrics to: {OUTPUT}")
