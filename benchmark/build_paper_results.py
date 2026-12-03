"""
benchmark/build_paper_results.py -- recompute the paper's headline numbers from raw result files.

Writes benchmark/paper_results.json, which the Benchmark page of app.py displays.
Every value is derived from saved answers with one set of scoring functions, so the
app and the paper (Tables III, V and VI) show the same numbers.

    python benchmark/build_paper_results.py
"""
import ast
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "benchmark"

Q = {q["id"]: q for q in json.load(open(B / "questions.json"))}
ANS = [i for i in Q if Q[i]["type"] == "answerable"]
UNA = [i for i in Q if Q[i]["type"] != "answerable"]
TOKEN = "insufficient evidence"
LENIENT = [TOKEN, "i don't know", "i do not know", "not enough information", "cannot determine",
           "can't determine", "cannot be determined", "unable to determine", "no information",
           "don't have access", "do not have access", "no evidence", "not possible to determine"]


def load(path):
    if not path.exists():
        return None
    d = json.load(open(path))
    d = d["results"] if isinstance(d, dict) else d
    out = {}
    for r in d:
        i = int(r.get("id", r.get("question_id")))
        s = r.get("retrieved_sources", [])
        s = ast.literal_eval(s) if isinstance(s, str) else (s or [])
        lat = r.get("latency_seconds", r.get("total_seconds", r.get("total_time_seconds")))
        try:
            lat = float(lat)
        except (TypeError, ValueError):
            lat = None
        out[i] = {"a": r.get("answer") or "", "s": s, "lat": lat}
    return out


def kw(a, k):
    return 1.0 if not k else sum(x.lower() in a.lower() for x in k) / len(k)


def has(a, phrases):
    a = a.lower()
    return int(any(p in a for p in phrases))


def only(a):
    return int(a.strip().strip(".").lower() in (TOKEN, "not shown in the evidence"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 3) if xs else None


def summarise(recs, rag=True):
    a = [i for i in ANS if i in recs]
    u = [i for i in UNA if i in recs]
    lat = [recs[i]["lat"] for i in recs if recs[i]["lat"] is not None]
    out = {
        "questions": len(recs),
        "keyword_score": mean([kw(recs[i]["a"], Q[i]["gold_keywords"]) for i in a]),
        "abstention_strict": mean([has(recs[i]["a"], [TOKEN]) for i in u]),
        "abstention_lenient": mean([has(recs[i]["a"], LENIENT) for i in u]),
        "abstention_refusal_only": mean([only(recs[i]["a"]) for i in u]),
        "false_refusal_strict": mean([has(recs[i]["a"], [TOKEN]) for i in a]),
        "false_refusal_lenient": mean([has(recs[i]["a"], LENIENT) for i in a]),
        "false_refusal_refusal_only": mean([only(recs[i]["a"]) for i in a]),
        "latency_mean": round(st.mean(lat), 1) if lat else None,
        "latency_sd": round(st.stdev(lat), 1) if len(lat) > 1 else None,
        "latency_median": round(st.median(lat), 1) if lat else None,
    }
    if rag:
        out["hit_at_5"] = mean([int(any(s in Q[i]["gold_sources"] for s in recs[i]["s"])) for i in a])
        out["source_score"] = mean([len(set(Q[i]["gold_sources"]) & set(recs[i]["s"])) / len(Q[i]["gold_sources"]) for i in a])
    return out


configs = {
    "phi3_v1": ("Phi-3 Mini + RAG (v1)", B / "results_phi3_rag.json", True),
    "phi3_no_rag": ("Phi-3 Mini, no RAG", B / "results_phi3_no_rag.json", False),
    "qwen_v1": ("Qwen 2.5 3B + RAG (v1)", B / "results_qwen_rag.json", True),
    "phi3_v2": ("Phi-3 Mini + RAG (v2)", B / "runs_v2" / "phi3_v2_run1.json", True),
    "qwen_v2": ("Qwen 2.5 3B + RAG (v2)", B / "runs_v2" / "qwen_v2_run1.json", True),
}
result = {"generation": {}, "retrieval": None}
for key, (label, path, rag) in configs.items():
    recs = load(path)
    if recs:
        result["generation"][key] = {"label": label, **summarise(recs, rag)}

stats = B / "paper_stats.json"
if stats.exists():
    result["retrieval"] = json.load(open(stats)).get("retrieval_ablation", {}).get("methods")

json.dump(result, open(B / "paper_results.json", "w"), indent=2)
for k, v in result["generation"].items():
    print(k, {m: v[m] for m in ("questions", "keyword_score", "hit_at_5", "abstention_strict",
                               "false_refusal_strict", "latency_mean") if m in v})
print("retrieval:", "yes" if result["retrieval"] else "missing (run benchmark/paper_stats.py)")
print("wrote", B / "paper_results.json")
