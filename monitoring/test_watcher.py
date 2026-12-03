"""
monitoring/test_watcher.py -- end-to-end test of incremental indexing.

Requires monitoring/watcher.py to be running in another terminal.
Creates a new file in corpus/, edits it, then deletes it, and checks after each step
(from a fresh process) that the ChromaDB collection and retrieval reflect the change.
The corpus and collection are left exactly as they were at the start.

    python monitoring/test_watcher.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

TEST_FILE = Path("corpus/realworld/api/core/feature_flags.py")
SOURCE = str(TEST_FILE)
QUESTION = "How are beta feature flags enabled?"
V1 = '''"""Feature flag helpers for beta functionality."""
import os


def is_beta_enabled() -> bool:
    """Return True when the BETA_FEATURES environment variable is set to 'on'."""
    return os.getenv("BETA_FEATURES", "off") == "on"
'''
V2 = V1.replace("BETA_FEATURES", "REPODOC_BETA")
TIMEOUT = 120


def fresh(code):
    """Run code in a new Python process so we read what is on disk, not a cached client."""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def db_state():
    return fresh(
        "import chromadb, json\n"
        "c = chromadb.PersistentClient(path='chroma_db').get_collection('realworld_flask')\n"
        f"r = c.get(where={{'source': {SOURCE!r}}})\n"
        "print(json.dumps({'count': c.count(), 'docs': r['documents']}))\n")


def retrieved_sources():
    return fresh(
        "import sys, json; sys.path.insert(0, '.')\n"
        "from rag.retrieve import retrieve\n"
        f"print(json.dumps([r['source'] for r in retrieve({QUESTION!r}, top_k=5)]))\n")


def wait_for(condition, label):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < TIMEOUT:
        st = db_state()
        if condition(st):
            dt = time.perf_counter() - t0
            print(f"  {label}: visible after {dt:.1f}s (collection={st['count']})")
            return dt, st
        time.sleep(1)
    raise SystemExit(f"  {label}: NOT visible after {TIMEOUT}s -- is watcher.py running?")


def main():
    if TEST_FILE.exists():
        sys.exit(f"{TEST_FILE} already exists; remove it first.")
    base = db_state()["count"]
    print(f"Baseline collection size: {base}")
    results = {"baseline_count": base}
    try:
        print("1. Create file")
        TEST_FILE.write_text(V1)
        results["create_s"], st = wait_for(lambda s: any("BETA_FEATURES" in d for d in s["docs"]), "new chunks")
        results["after_create_count"] = st["count"]
        srcs = retrieved_sources()
        results["retrieved_after_create"] = SOURCE in srcs
        print(f"  retrieval for '{QUESTION}': {'FOUND' if SOURCE in srcs else 'not found'} in top-5 {srcs}")

        print("2. Modify file (BETA_FEATURES -> REPODOC_BETA)")
        TEST_FILE.write_text(V2)
        results["modify_s"], st = wait_for(
            lambda s: any("REPODOC_BETA" in d for d in s["docs"]) and not any("BETA_FEATURES" in d for d in s["docs"]),
            "updated chunks")
        results["after_modify_count"] = st["count"]

        print("3. Delete file")
        TEST_FILE.unlink()
        results["delete_s"], st = wait_for(lambda s: not s["docs"], "chunks removed")
        results["after_delete_count"] = st["count"]
        srcs = retrieved_sources()
        results["retrieved_after_delete"] = SOURCE in srcs
        print(f"  retrieval after delete: {'STILL FOUND (bad)' if SOURCE in srcs else 'gone (good)'}")
    finally:
        if TEST_FILE.exists():
            TEST_FILE.unlink()

    results["restored"] = results.get("after_delete_count") == base
    print("\nSUMMARY " + json.dumps(results))
    print("PASS" if results["restored"] and results.get("retrieved_after_create")
          and not results.get("retrieved_after_delete") else "CHECK RESULTS")


if __name__ == "__main__":
    main()
