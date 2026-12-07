"""Embedding backends for the RAG index (kept in their own module so pickled
embedders always resolve to `embeddings.<Class>`, whatever script built the index)."""
from __future__ import annotations

import numpy as np

ST_MODEL = "all-MiniLM-L6-v2"


class TfidfEmbedder:
    name = "tfidf-lsa (offline)"

    def __init__(self, n_components: int = 64):
        self.n_components = n_components

    def fit(self, corpus: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        X = self.tfidf.fit_transform(corpus)
        k = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.lsa = make_pipeline(TruncatedSVD(n_components=k, random_state=42), Normalizer(copy=False))
        self.lsa.fit(X)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        X = self.tfidf.transform(texts)
        sparse = np.asarray(X.todense())
        dense = self.lsa.transform(X)
        # concatenate exact-term (tf-idf) and latent (LSA) views, then L2-normalize
        v = np.hstack([sparse, dense])
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


class STEmbedder:
    name = f"sentence-transformers/{ST_MODEL}"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(ST_MODEL)

    def fit(self, corpus):
        return self

    def embed(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))

    # the SentenceTransformer itself is not pickled; it reloads from the HF cache
    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__init__()


def make_embedder(backend: str = "auto"):
    if backend in ("auto", "sentence-transformers"):
        try:
            return STEmbedder()
        except Exception as e:  # package missing or model cannot be downloaded
            if backend == "sentence-transformers":
                raise RuntimeError(f"sentence-transformers unavailable: {e}") from e
    return TfidfEmbedder()
