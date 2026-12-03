"""
v2_eval.py -- RepoDoc AI v2: hybrid retrieval + refined abstention prompt + output cap.

Does NOT modify rag/ or any existing result file. Results go to benchmark/runs_v2/.
Order: Phi-3 v2 run1 -> Qwen v2 run1 -> Phi-3 v2 run2 -> Phi-3 v2 run3.
Each answer is saved immediately; rerun the same command to resume.

    nohup python benchmark/v2_eval.py > ~/v2.log 2>&1 &
    tail -f ~/v2.log
"""
import sys, json, math, re, time, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ollama
from rag.retrieve import collection, EMBED_MODEL

TOP_K = 5
CANDIDATES = 20
RRF_K = 60
NUM_PREDICT = 350          # output cap (tokens)
TOKEN = "INSUFFICIENT EVIDENCE"

QUESTIONS = json.load(open(ROOT / "benchmark/questions.json"))
OUT_DIR = ROOT / "benchmark/runs_v2"
OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------ index
allc = collection.get(include=["documents", "metadatas"])
IDS, DOCS, METAS = allc["ids"], allc["documents"], allc["metadatas"]
POS = {cid: j for j, cid in enumerate(IDS)}

STOP = set("a an the is are was were be how what which where when who does do did of in on for to "
           "by with and or used use uses using any there this that it its from as can application app "
           "repository project".split())


def toks(text):
    out = []
    for w in re.findall(r"[A-Za-z0-9_]+", text):
        parts = [w] + w.split("_") + re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", w)
        out += [p.lower() for p in parts if p and p.lower() not in STOP]
    return out


TF = [Counter(toks(d)) for d in DOCS]
DL = [sum(c.values()) for c in TF]
AVGDL, N = st.mean(DL), len(DOCS)
INV = defaultdict(list)
for j, c in enumerate(TF):
    for t, f in c.items():
        INV[t].append((j, f))
IDF = {t: math.log((N - len(p) + 0.5) / (len(p) + 0.5) + 1) for t, p in INV.items()}


def bm25(q, k=CANDIDATES):
    sc = defaultdict(float)
    for t in set(toks(q)):
        for j, f in INV.get(t, []):
            sc[j] += IDF[t] * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * DL[j] / AVGDL))
    return [IDS[j] for j, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]


def dense(q, k=CANDIDATES):
    e = ollama.embeddings(model=EMBED_MODEL, prompt=q)["embedding"]
    return collection.query(query_embeddings=[e], n_results=k)["ids"][0]


def hybrid(q, k=TOP_K):
    sc = defaultdict(float)
    for lst in (dense(q), bm25(q)):
        for r, cid in enumerate(lst, 1):
            sc[cid] += 1 / (RRF_K + r)
    top = [cid for cid, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]
    return [{"source": METAS[POS[c]]["source"], "text": DOCS[POS[c]]} for c in top]


# ------------------------------------------------------------ prompt v2
def prompt_v2(question, results):
    context = "\n\n".join(f"File: {r['source']}\n{r['text']}" for r in results)
    return (
        "You are RepoDoc AI, a software repository question-answering assistant.\n"
        "Answer ONLY the user's question at the end of this prompt.\n"
        "Use only the supplied repository evidence and cite the exact file paths it gives.\n"
        "Do not invent code, functions, configuration, or behaviour.\n"
        "If the question names a specific technology, library, service or product, answer about it "
        "only if that exact name appears in the evidence; a different but related technology is not "
        "evidence for it.\n"
        "If relevant evidence exists, answer the question directly. If one specific detail is "
        "missing, write 'not shown in the evidence' for that detail only and still answer the rest.\n"
        f"Reply with exactly {TOKEN} and nothing else only when none of the evidence is relevant "
        "to the question.\n"
        "Write one concise answer only. Do not add follow-up questions, revised answers, or extra sections.\n\n"
        f"REPOSITORY EVIDENCE:\n{context}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Begin your answer now and stop when the answer is complete."
    )


def generate(model, question, results):
    r = ollama.chat(model=model, messages=[{"role": "user", "content": prompt_v2(question, results)}],
                    options={"num_predict": NUM_PREDICT})
    a = r.message.content
    return a.strip() if isinstance(a, str) and a.strip() else TOKEN


def keyword_score(answer, keywords):
    if not keywords:
        return 1.0
    a = answer.lower()
    return sum(k.lower() in a for k in keywords) / len(keywords)


def run(model, tag):
    out = OUT_DIR / f"{tag}.json"
    done = json.load(open(out)) if out.exists() else []
    have = {r["id"] for r in done}
    for q in QUESTIONS:
        if q["id"] in have:
            continue
        t0 = time.perf_counter()
        results = hybrid(q["question"])
        t1 = time.perf_counter()
        try:
            answer = generate(model, q["question"], results)
        except Exception as e:
            answer = f"ERROR: {e!r}"
        t2 = time.perf_counter()
        srcs = [r["source"] for r in results]
        gold = q.get("gold_sources", [])
        done.append({
            "id": q["id"], "question": q["question"], "type": q["type"], "model": model, "run": tag,
            "answer": answer, "retrieved_sources": srcs,
            "keyword_score": keyword_score(answer, q.get("gold_keywords", [])),
            "source_score": (len(set(gold) & set(srcs)) / len(gold)) if gold else None,
            "hit_at_5": int(any(s in gold for s in srcs)) if gold else None,
            "abstain_token_anywhere": int(TOKEN.lower() in answer.lower()),
            "abstain_token_only": int(answer.strip().strip(".").upper() == TOKEN),
            "retrieval_seconds": round(t1 - t0, 3),
            "generation_seconds": round(t2 - t1, 3),
            "latency_seconds": round(t2 - t0, 3),
        })
        json.dump(done, open(out, "w"), indent=2)
        print(f"{time.strftime('%H:%M:%S')} {tag} Q{q['id']} {t2 - t0:.1f}s", flush=True)
    print(f"DONE {tag}", flush=True)


if __name__ == "__main__":
    print(f"chunks indexed: {N}", flush=True)
    run("phi3:mini", "phi3_v2_run1")
    run("qwen2.5:3b", "qwen_v2_run1")
    run("phi3:mini", "phi3_v2_run2")
    run("phi3:mini", "phi3_v2_run3")
    print("ALL DONE", flush=True)
