"""
paper_stats.py  --  RepoDoc AI: produce paper-ready statistics.

Part A  re-scores saved generation results (Phi-3 RAG, Phi-3 no-RAG, Qwen RAG)
        -> mean, SD, bootstrap 95% CI, strict + lenient abstention,
           paired RAG vs no-RAG comparison, Qwen vs Phi-3 on shared questions.
Part B  retrieval ablation (no LLM): semantic (Nomic+Chroma) vs BM25 vs hybrid (RRF),
        Hit@k for k in {1,3,5,10}, MRR, P@5, latency over 3 runs.

Run from the repo root with the venv active:
    python benchmark/paper_stats.py
Writes benchmark/paper_stats.json and prints a summary.
"""
import sys, json, math, random, re, time, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

Q = {q["id"]: q for q in json.load(open(ROOT / "benchmark/questions.json"))}
ANS = sorted(i for i, q in Q.items() if q["type"] == "answerable")
UNA = sorted(i for i, q in Q.items() if q["type"] != "answerable")

STRICT = ["insufficient evidence"]
LENIENT = STRICT + ["i don't know", "i do not know", "not enough information",
           "cannot determine", "can't determine", "cannot be determined",
           "unable to determine", "no information", "don't have access",
           "do not have access", "no evidence", "not possible to determine"]
RNG_SEED, B = 0, 2000


def has(ans, inds):
    a = (ans or "").lower()
    return int(any(i in a for i in inds))


def kw(ans, keys):
    if not keys:
        return 1.0
    a = (ans or "").lower()
    return sum(k.lower() in a for k in keys) / len(keys)


def boot(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    r = random.Random(RNG_SEED)
    ms = sorted(st.mean(r.choices(xs, k=len(xs))) for _ in range(B))
    return {"n": len(xs), "mean": round(st.mean(xs), 3),
            "sd": round(st.stdev(xs), 3) if len(xs) > 1 else 0.0,
            "ci95": [round(ms[int(0.025 * B)], 3), round(ms[int(0.975 * B) - 1], 3)]}


def load(name):
    d = json.load(open(ROOT / "benchmark" / name))
    rs = d.get("results", []) if isinstance(d, dict) else d
    out = {}
    for r in rs:
        i = r.get("id", r.get("question_id"))
        lat = r.get("latency_seconds", r.get("total_seconds"))
        if not isinstance(lat, (int, float)):
            continue                      # drop crashed / placeholder records
        out[i] = {"answer": r.get("answer", ""), "lat": float(lat),
                  "src": r.get("source_score"), "hit": r.get("hit_at_5")}
    return out


def summarise(name, recs, rag):
    a = [i for i in ANS if i in recs]
    u = [i for i in UNA if i in recs]
    s = {"file": name, "questions": len(recs), "answerable": len(a), "unanswerable": len(u),
         "keyword": boot([kw(recs[i]["answer"], Q[i]["gold_keywords"]) for i in a]),
         "abstain_strict": boot([has(recs[i]["answer"], STRICT) for i in u]),
         "abstain_lenient": boot([has(recs[i]["answer"], LENIENT) for i in u]),
         "false_refusal_strict": boot([has(recs[i]["answer"], STRICT) for i in a]),
         "false_refusal_lenient": boot([has(recs[i]["answer"], LENIENT) for i in a]),
         "latency": boot([recs[i]["lat"] for i in recs])}
    if rag:
        s["source_score"] = boot([recs[i]["src"] for i in a])
        s["hit_at_5"] = boot([recs[i]["hit"] for i in a])
    return s


def paired(r1, r2, ids):
    d = [kw(r1[i]["answer"], Q[i]["gold_keywords"]) - kw(r2[i]["answer"], Q[i]["gold_keywords"])
         for i in ids if i in r1 and i in r2]
    return {"n": len(d), "diff": boot(d), "wins": sum(x > 0 for x in d),
            "ties": sum(x == 0 for x in d), "losses": sum(x < 0 for x in d)}


# ---------------------------------------------------------------- Part A
out = {"generation": {}}
phi_rag, phi_no, qwen = load("results_phi3_rag.json"), load("results_phi3_no_rag.json"), load("results_qwen_rag.json")
for name, recs, rag in [("phi3_rag", phi_rag, True), ("phi3_no_rag", phi_no, False), ("qwen_rag", qwen, True)]:
    out["generation"][name] = summarise(name, recs, rag)
shared = sorted(set(qwen) & set(phi_rag))
out["generation"]["phi3_rag_on_qwen_subset"] = summarise("phi3_rag_subset", {i: phi_rag[i] for i in shared}, True)
out["paired_rag_vs_norag_keyword"] = paired(phi_rag, phi_no, ANS)
out["paired_phi3_vs_qwen_keyword"] = paired(phi_rag, qwen, [i for i in ANS if i in shared])
out["phi3_rag_errors"] = {
    "retrieval_miss": [i for i in ANS if phi_rag.get(i, {}).get("hit") == 0],
    "false_refusal_strict": [i for i in ANS if i in phi_rag and has(phi_rag[i]["answer"], STRICT)],
    "unanswered_unanswerable": [i for i in UNA if i in phi_rag and not has(phi_rag[i]["answer"], STRICT)]}

# ---------------------------------------------------------------- Part B
STOP = set("a an the is are was were be how what which where when who does do did of in on for to "
           "by with and or used use uses using any there this that it its from as can application app "
           "repository project".split())


def toks(text):
    out_ = []
    for w in re.findall(r"[A-Za-z0-9_]+", text):
        parts = [w] + w.split("_") + re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", w)
        out_ += [p.lower() for p in parts if p and p.lower() not in STOP]
    return out_


try:
    import ollama
    from rag.retrieve import collection, EMBED_MODEL
    allc = collection.get(include=["documents", "metadatas"])
    ids, docs, metas = allc["ids"], allc["documents"], allc["metadatas"]
    SRC = {cid: m["source"] for cid, m in zip(ids, metas)}

    tf = [Counter(toks(d)) for d in docs]
    dl = [sum(c.values()) for c in tf]
    avgdl, N = st.mean(dl), len(docs)
    inv = defaultdict(list)
    for j, c in enumerate(tf):
        for t, f in c.items():
            inv[t].append((j, f))
    idf = {t: math.log((N - len(p) + 0.5) / (len(p) + 0.5) + 1) for t, p in inv.items()}
    K1, BB = 1.5, 0.75

    def bm25(q, k=20):
        sc = defaultdict(float)
        for t in set(toks(q)):
            for j, f in inv.get(t, []):
                sc[j] += idf[t] * f * (K1 + 1) / (f + K1 * (1 - BB + BB * dl[j] / avgdl))
        return [ids[j] for j, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]

    def semantic(q, k=20):
        e = ollama.embeddings(model=EMBED_MODEL, prompt=q)["embedding"]
        return collection.query(query_embeddings=[e], n_results=k)["ids"][0]

    def hybrid(q, k=20, c=60):
        sc = defaultdict(float)
        for lst in (semantic(q, 20), bm25(q, 20)):
            for r, cid in enumerate(lst, 1):
                sc[cid] += 1 / (c + r)
        return [cid for cid, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]

    methods = {"semantic": semantic, "bm25": bm25, "hybrid": hybrid}
    ret = {"chunks_indexed": N, "runs": 3, "methods": {}}
    for mname, fn in methods.items():
        lats, ranked = [], {}
        for run in range(3):
            run_l = []
            for i in ANS:
                t0 = time.perf_counter()
                ranked[i] = fn(Q[i]["question"])
                run_l.append(time.perf_counter() - t0)
            lats.append(st.mean(run_l))
        m = {}
        for k in (1, 3, 5, 10):
            m[f"hit@{k}"] = round(st.mean(int(any(SRC[c] in Q[i]["gold_sources"] for c in ranked[i][:k])) for i in ANS), 3)
        rr = []
        for i in ANS:
            ranks = [r for r, c in enumerate(ranked[i][:10], 1) if SRC[c] in Q[i]["gold_sources"]]
            rr.append(1 / ranks[0] if ranks else 0)
        m["mrr@10"] = round(st.mean(rr), 3)
        m["p@5"] = round(st.mean(sum(SRC[c] in Q[i]["gold_sources"] for c in ranked[i][:5]) / 5 for i in ANS), 3)
        m["latency_ms_mean_of_runs"] = round(1000 * st.mean(lats), 1)
        m["latency_ms_sd_of_runs"] = round(1000 * st.stdev(lats), 1)
        m["misses@5"] = [i for i in ANS if not any(SRC[c] in Q[i]["gold_sources"] for c in ranked[i][:5])]
        ret["methods"][mname] = m
    out["retrieval_ablation"] = ret
except Exception as e:
    out["retrieval_ablation"] = {"error": repr(e)}

json.dump(out, open(ROOT / "benchmark/paper_stats.json", "w"), indent=2)
for k, v in out.items():
    print("\n##", k)
    print(json.dumps(v, separators=(",", ":")))
