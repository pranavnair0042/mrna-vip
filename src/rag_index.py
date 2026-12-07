"""Module 3 — retrieval index over the mRNA safety guidelines.

FR-3.1  token-window chunking, 300-500 tokens with ~50-token overlap
FR-3.2  one dense embedding per chunk
FR-3.3  persisted in a local ChromaDB collection that survives restarts
FR-3.4  query_guidelines() returns exactly k chunks ordered by similarity (default k=3)
FR-3.5  retrieval latency is recorded and logged for every query

Embedding backends:
  * "sentence-transformers" — all-MiniLM-L6-v2 (the PRD default; needs a one-time
    model download from Hugging Face)
  * "tfidf" — offline fallback: TF-IDF + LSA dense vectors fitted on the guideline text
  * "auto" — use sentence-transformers if it loads, otherwise fall back to tfidf
"""
from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np

from config import CHROMA_DIR, GUIDELINES_PATH, LATENCY_LOG_PATH, ensure_dirs
from embeddings import make_embedder

COLLECTION = "mrna_safety_guidelines"
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


# ----------------------------------------------------------------- chunking (FR-3.1)
@dataclass
class Chunk:
    text: str
    n_tokens: int
    start_token: int
    end_token: int
    section: str


def _section_for(text: str, start: int, end: int | None = None) -> str:
    """Section numbers a character range covers, e.g. 'Sections 1-2'."""
    end = start if end is None else end
    heads = [(m.start(), int(m.group(1))) for m in re.finditer(r"^Section (\d+):", text, re.M)]
    nums = [n for pos, n in heads if pos <= start][-1:] + [n for pos, n in heads if start < pos < end]
    if not nums:
        return "Title"
    return f"Section {nums[0]}" if len(nums) == 1 else f"Sections {nums[0]}-{nums[-1]}"


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50,
               min_tokens: int = 300, max_tokens: int = 500) -> list[Chunk]:
    """Split text into overlapping token windows whose sizes stay within [min, max].

    Within each window the cut point snaps to the nearest sentence/paragraph end
    between min_tokens and max_tokens, so chunks rarely end mid-sentence. Chunks are
    slices of the original text, so guideline sentences stay verbatim.
    """
    spans = [m.span() for m in TOKEN_RE.finditer(text)]
    n = len(spans)
    if n <= max_tokens:
        return [Chunk(text.strip(), n, 0, n, _section_for(text, 0, len(text)))]

    def is_boundary(i: int) -> bool:  # token i is the last token of a sentence/paragraph
        tok = text[spans[i][0]:spans[i][1]]
        gap = text[spans[i][1]:spans[i + 1][0]] if i + 1 < n else "\n"
        return tok in {".", ":"} or "\n" in gap

    bounds, start = [], 0
    while True:
        if n - start <= max_tokens:  # final window
            s = start if n - start >= min_tokens else max(0, n - min_tokens)
            bounds.append((s, n))
            break
        lo, hi = start + min_tokens, min(start + max_tokens, n)
        target = start + chunk_size
        cands = [e for e in range(lo, hi + 1) if is_boundary(e - 1)]
        end = min(cands, key=lambda e: abs(e - target)) if cands else target
        bounds.append((start, end))
        start = end - overlap

    return [Chunk(text[spans[s][0]:spans[e - 1][1]].strip(), e - s, s, e,
                  _section_for(text, spans[s][0], spans[e - 1][1])) for s, e in bounds]


# ------------------------------------------------------------- index (FR-3.3/3.4)
def _client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def _paragraph_corpus(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 20]


def build_index(doc_path=GUIDELINES_PATH, backend: str = "auto", chunk_size: int = 400,
                overlap: int = 50) -> dict:
    ensure_dirs()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    text = open(doc_path, encoding="utf-8").read()
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    embedder = make_embedder(backend).fit(_paragraph_corpus(text) + [c.text for c in chunks])
    vectors = embedder.embed([c.text for c in chunks])

    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine",
                                                         "embedder": embedder.name})
    col.add(ids=[f"chunk-{i:03d}" for i in range(len(chunks))],
            documents=[c.text for c in chunks],
            embeddings=vectors.tolist(),
            metadatas=[{"chunk_index": i, "n_tokens": c.n_tokens, "section": c.section,
                        "start_token": c.start_token, "end_token": c.end_token}
                       for i, c in enumerate(chunks)])
    joblib.dump(embedder, CHROMA_DIR / "embedder.joblib")
    return {"n_chunks": len(chunks), "n_embeddings": col.count(), "embedder": embedder.name,
            "chunks": chunks}


class GuidelineIndex:
    """Reloads the persisted collection + embedder; no re-embedding of chunks."""

    def __init__(self):
        self.col = _client().get_collection(COLLECTION)
        self.embedder = joblib.load(CHROMA_DIR / "embedder.joblib")
        self.embedder_name = self.col.metadata.get("embedder", "?")

    def count(self) -> int:
        return self.col.count()

    def all_chunks(self) -> list[dict]:
        got = self.col.get(include=["documents", "metadatas"])
        rows = [{"id": i, "text": d, **m} for i, d, m in
                zip(got["ids"], got["documents"], got["metadatas"])]
        return sorted(rows, key=lambda r: r["chunk_index"])

    def query(self, question: str, k: int = 3, log: bool = True, stage: str = "rag_query"):
        start = time.perf_counter()
        qv = self.embedder.embed([question])
        k = min(k, self.count())
        res = self.col.query(query_embeddings=qv.tolist(), n_results=k,
                             include=["documents", "distances", "metadatas"])
        elapsed = time.perf_counter() - start
        hits = [{"text": d, "similarity": 1 - float(dist), **m} for d, dist, m in
                zip(res["documents"][0], res["distances"][0], res["metadatas"][0])]
        hits.sort(key=lambda h: -h["similarity"])
        if log:
            log_latency(stage, elapsed, question, self.embedder_name)
        return hits, elapsed


_INDEX: GuidelineIndex | None = None


def get_index(refresh: bool = False) -> GuidelineIndex:
    global _INDEX
    if _INDEX is None or refresh:
        _INDEX = GuidelineIndex()
    return _INDEX


def query_guidelines(question: str, k: int = 3, index: GuidelineIndex | None = None):
    """PRD signature: returns (list of k chunk strings ordered by similarity, latency_s)."""
    hits, elapsed = (index or get_index()).query(question, k=k)
    return [h["text"] for h in hits], elapsed


# ---------------------------------------------------------------- latency (FR-3.5)
def log_latency(stage: str, seconds: float, detail: str = "", backend: str = "") -> None:
    ensure_dirs()
    new = not LATENCY_LOG_PATH.exists()
    with open(LATENCY_LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "stage", "latency_s", "detail", "backend"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), stage,
                    f"{seconds:.6f}", detail[:200], backend])


def patient_queries(patient: dict, elevated_biomarker: bool) -> list[str]:
    """Natural-language retrieval queries derived from the patient's profile."""
    q = ["What is the standard adult dose range in micrograms and when is secondary clinician review required?"]
    age = patient["Age"]
    if age >= 65:
        q.append("Dosing guidance for patients aged 65 and older with pre-existing conditions")
    elif age < 12:
        q.append("Pediatric dose tier for children")
    else:
        q.append("Standard adult dosing for ages 12 to 64")
    if patient["Vaccine_Dose_mcg"] > 100:
        q.append("Doses above 100 micrograms high reactogenicity review")
    if elevated_biomarker:
        q.append("Dose adjustment for elevated inflammatory biomarker level")
    if patient["Pre_Existing_Conditions"] >= 3:
        q.append("Precautions for three or more pre-existing conditions")
    if patient["Prior_Reaction_History"] != "None":
        q.append("Prior reaction history precautions and post-administration monitoring time")
    q.append("Contraindications and warnings for mRNA vaccine administration")
    return q


def retrieve_for_patient(patient: dict, elevated_biomarker: bool, k: int = 3,
                         index: GuidelineIndex | None = None):
    """Run each profile query, union the hits (deduplicated, best similarity first)."""
    index = index or get_index()
    seen, total, log = {}, 0.0, []
    for q in patient_queries(patient, elevated_biomarker):
        hits, t = index.query(q, k=k)
        total += t
        log.append({"query": q, "latency_s": t, "top_chunk": hits[0]["chunk_index"] if hits else None})
        for h in hits:
            cur = seen.get(h["chunk_index"])
            if cur is None or h["similarity"] > cur["similarity"]:
                seen[h["chunk_index"]] = h
    chunks = sorted(seen.values(), key=lambda h: -h["similarity"])
    return chunks, total, log


if __name__ == "__main__":
    info = build_index()
    print(f"{info['n_chunks']} chunks, {info['n_embeddings']} embeddings via {info['embedder']}")
    for c in info["chunks"]:
        print(f"  {c.n_tokens} tokens [{c.start_token}-{c.end_token}] {c.section}")
    for q in ["What are the storage requirements below -20C?",
              "What dose requires secondary clinician review?",
              "How long should patients be monitored after vaccination?",
              "What should be done if the inflammatory biomarker is elevated?",
              "When must adverse events be reported?"]:
        hits, t = get_index().query(q, k=3)
        print(f"{t*1000:6.1f} ms  top=chunk {hits[0]['chunk_index']} ({hits[0]['similarity']:.2f})  {q}")
