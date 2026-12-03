"""
monitoring/watcher.py -- RepoDoc AI incremental indexing.

Watches the indexed repository (corpus/) and keeps the ChromaDB collection in sync:
  * created / modified file -> re-chunk with the same rules as ingestion/build_kb.py,
                               embed only chunks that are new, delete stale chunks
  * deleted file            -> delete all of its chunks
  * renamed / moved file    -> delete chunks under the old path, index the new path
Bursts of events for the same file are debounced (DEBOUNCE seconds of quiet).
Every update is logged and appended to logs/index_status.json.

Run from the repository root:
    python monitoring/watcher.py                 # watch continuously
    python monitoring/watcher.py --once FILE     # re-index one file and exit
    python monitoring/watcher.py --measure-full  # time a full re-embedding (no DB writes)
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import chromadb
import ollama
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from ingestion.build_kb import (COLLECTION_NAME, DB_DIR, EMBED_MODEL, REPO,
                                make_chunks, should_include)

DEBOUNCE = 2.0
STATUS_FILE = ROOT / "logs" / "index_status.json"

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION_NAME)
db_lock = threading.Lock()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def to_rel(path_str):
    """Absolute event path -> repository-relative Path such as corpus/realworld/x.py."""
    try:
        rel = Path(os.path.relpath(os.path.abspath(path_str), ROOT))
    except ValueError:
        return None
    if not rel.parts or rel.parts[0] != REPO.name:
        return None
    return rel


def embed(text):
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def write_status(rec):
    STATUS_FILE.parent.mkdir(exist_ok=True)
    history = []
    if STATUS_FILE.exists():
        try:
            history = json.load(open(STATUS_FILE)).get("history", [])
        except Exception:
            history = []
    history = (history + [rec])[-50:]
    json.dump({"last_update": rec, "history": history}, open(STATUS_FILE, "w"), indent=2)


def reindex(path: Path, event="modified"):
    """Bring the collection in line with the current state of one file."""
    t0 = time.perf_counter()
    source = str(path)
    with db_lock:
        old_ids = set(collection.get(where={"source": source})["ids"])

        new_chunks = []
        if path.is_file() and should_include(path):
            content = path.read_text(encoding="utf-8", errors="ignore")
            if content.strip():
                new_chunks = make_chunks(path, content)

        if not old_ids and not new_chunks:
            return None                      # not an indexed file type: ignore quietly

        new_ids = {c["id"] for c in new_chunks}
        stale = sorted(old_ids - new_ids)
        to_add = [c for c in new_chunks if c["id"] not in old_ids]

        if stale:
            collection.delete(ids=stale)
        t_embed = time.perf_counter()
        if to_add:
            collection.upsert(
                ids=[c["id"] for c in to_add],
                documents=[c["text"] for c in to_add],
                metadatas=[c["metadata"] for c in to_add],
                embeddings=[embed(c["text"]) for c in to_add],
            )
        t1 = time.perf_counter()
        count = collection.count()

    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        "file": source,
        "chunks_total": len(new_chunks),
        "embedded": len(to_add),
        "reused": len(new_chunks) - len(to_add),
        "removed": len(stale),
        "embed_seconds": round(t1 - t_embed, 3),
        "seconds": round(t1 - t0, 3),
        "collection_count": count,
    }
    log(f"REINDEX [{event}] {source}: total={rec['chunks_total']} embedded={rec['embedded']} "
        f"reused={rec['reused']} removed={rec['removed']} in {rec['seconds']:.2f}s "
        f"(collection={count})")
    write_status(rec)
    return rec


class DebouncedHandler(FileSystemEventHandler):
    def __init__(self):
        self.pending = {}                    # rel path -> (last event time, event kind)
        self.lock = threading.Lock()

    def _queue(self, path_str, kind):
        rel = to_rel(path_str)
        if rel is None:
            return
        with self.lock:
            prev = self.pending.get(rel)
            if prev and prev[1] == "created" and kind == "modified":
                kind = "created"             # keep the original event kind for the log
            self.pending[rel] = (time.time(), kind)

    def on_created(self, e):
        if not e.is_directory:
            self._queue(e.src_path, "created")

    def on_modified(self, e):
        if not e.is_directory:
            self._queue(e.src_path, "modified")

    def on_deleted(self, e):
        self._queue(e.src_path, "deleted")

    def on_moved(self, e):
        self._queue(e.src_path, "moved-from")
        self._queue(e.dest_path, "moved-to")

    def due(self):
        now, ready = time.time(), []
        with self.lock:
            for rel, (t, kind) in list(self.pending.items()):
                if now - t >= DEBOUNCE:
                    ready.append((rel, kind))
                    del self.pending[rel]
        return ready


def watch():
    handler = DebouncedHandler()
    observer = Observer()
    observer.schedule(handler, str(ROOT / REPO), recursive=True)
    observer.start()
    log(f"Watching {ROOT / REPO} (collection '{COLLECTION_NAME}', {collection.count()} chunks, "
        f"debounce {DEBOUNCE}s). Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
            for rel, kind in handler.due():
                try:
                    reindex(rel, kind)
                except Exception as ex:
                    log(f"ERROR {rel}: {ex!r}")
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join()


def measure_full():
    """Time re-embedding every indexed chunk, as a full rebuild would (no DB writes)."""
    files = [p for p in REPO.rglob("*") if p.is_file() and should_include(p)]
    chunks = []
    for p in sorted(files):
        content = p.read_text(encoding="utf-8", errors="ignore")
        if content.strip():
            chunks.extend(make_chunks(p, content))
    t0 = time.perf_counter()
    for c in chunks:
        embed(c["text"])
    dt = time.perf_counter() - t0
    log(f"FULL files={len(files)} chunks={len(chunks)} embed_seconds={dt:.2f} "
        f"per_chunk={dt / max(len(chunks), 1):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", metavar="FILE")
    ap.add_argument("--measure-full", action="store_true")
    a = ap.parse_args()
    if a.measure_full:
        measure_full()
    elif a.once:
        rel = to_rel(a.once)
        if rel is None:
            sys.exit(f"{a.once} is not inside {REPO}/")
        print(reindex(rel, "manual"))
    else:
        watch()
