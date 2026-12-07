"""Module 2 — scaled dot-product self-attention over mRNA sequences, from scratch (NumPy).

FR-2.1  encode_sequence('ACGU') -> (4, EMBED_DIM)
FR-2.2  reject characters outside {A, C, G, U}; run_attention() also enforces length 5-50
FR-2.3  self_attention() returns a (seq_len, seq_len) weight matrix
FR-2.4  every row of the weights sums to 1
FR-2.5  heatmap saved to outputs/figures/attention_heatmap.png

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ATTENTION_PATH, FIGURES_DIR, ensure_dirs

VOCAB = ["A", "C", "G", "U"]
EMBED_DIM = 8
MIN_LEN, MAX_LEN = 5, 50
DEFAULT_SEQUENCE = "AUGGCUACGUUAGCCGAUCGUA"  # starts with the AUG start codon


class InvalidSequenceError(ValueError):
    pass


def make_embedding_table(seed: int = 42, embed_dim: int = EMBED_DIM) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {b: rng.standard_normal(embed_dim) for b in VOCAB}


EMBEDDING_TABLE = make_embedding_table()


def validate_sequence(sequence: str, check_length: bool = False) -> str:
    seq = sequence.strip().upper()
    if not seq:
        raise InvalidSequenceError("Sequence is empty.")
    bad = sorted({c for c in seq if c not in VOCAB})
    if bad:
        raise InvalidSequenceError(
            f"Invalid nucleotide(s) {bad} — mRNA sequences may contain only A, C, G, U.")
    if check_length and not (MIN_LEN <= len(seq) <= MAX_LEN):
        raise InvalidSequenceError(f"Sequence length must be {MIN_LEN}-{MAX_LEN}; got {len(seq)}.")
    return seq


def encode_sequence(sequence: str, table: dict | None = None) -> np.ndarray:
    """Turn 'ACGU...' into a (seq_len, embed_dim) matrix (character check only).

    The PRD's own acceptance test calls encode_sequence('ACGU') (length 4), so the
    5-50 length rule is enforced by run_attention(), the user-facing entry point.
    """
    seq = validate_sequence(sequence)
    table = table or EMBEDDING_TABLE
    return np.stack([table[b] for b in seq])


def positional_encoding(seq_len: int, dim: int) -> np.ndarray:
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""
    pos = np.arange(seq_len)[:, None]
    i = np.arange(dim)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / dim)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)  # numerical stability
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def init_projections(embed_dim: int, d_k: int, seed: int = 7, scale: float = 0.5):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal((embed_dim, d_k)) * scale for _ in range(3))


def self_attention(X: np.ndarray, d_k: int = EMBED_DIM, seed: int = 7, weights=None):
    """Single-head scaled dot-product attention.

    Returns (attention_weights [seq_len, seq_len], output [seq_len, d_k], details dict).
    """
    _, embed_dim = X.shape
    W_q, W_k, W_v = weights if weights is not None else init_projections(embed_dim, d_k, seed)
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    scores = (Q @ K.T) / np.sqrt(d_k)
    attn = softmax(scores)
    out = attn @ V
    return attn, out, {"Q": Q, "K": K, "V": V, "scores": scores}


def multi_head_attention(X: np.ndarray, n_heads: int = 4, d_k: int = 4, seed: int = 7):
    """Bonus: n independent heads, outputs concatenated -> (seq_len, n_heads*d_k)."""
    heads, outs = [], []
    for h in range(n_heads):
        a, o, _ = self_attention(X, d_k=d_k, seed=seed + h)
        heads.append(a)
        outs.append(o)
    return np.stack(heads), np.concatenate(outs, axis=-1)


def run_attention(sequence: str = DEFAULT_SEQUENCE, use_positional: bool = True, seed: int = 7):
    seq = validate_sequence(sequence, check_length=True)
    X = encode_sequence(seq)
    if use_positional:
        X = X + positional_encoding(len(seq), X.shape[1])
    attn, out, details = self_attention(X, seed=seed)
    assert np.allclose(attn.sum(axis=1), 1.0), "Softmax rows must sum to 1"
    return seq, attn, out, details


def plot_attention(attention_weights: np.ndarray, sequence: str, save_path=None, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 6.5))
    n = len(sequence)
    im = ax.imshow(attention_weights, cmap="viridis")
    labels = [f"{b}{i + 1}" for i, b in enumerate(sequence)]
    fs = 7 if n > 25 else 8
    ax.set_xticks(range(n), labels, rotation=90, fontsize=fs)
    ax.set_yticks(range(n), labels, fontsize=fs)
    ax.set_xlabel("Attending TO position (key)")
    ax.set_ylabel("Attending FROM position (query)")
    ax.set_title("mRNA Sequence Self-Attention Weights")
    if own:
        fig.colorbar(im, ax=ax, label="Attention weight")
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig
    return im


def save_attention(sequence: str = DEFAULT_SEQUENCE, seed: int = 7):
    ensure_dirs()
    seq, attn, _, _ = run_attention(sequence, seed=seed)
    np.savez(ATTENTION_PATH, weights=attn, sequence=np.array(seq))
    fig = plot_attention(attn, seq, FIGURES_DIR / "attention_heatmap.png")
    plt.close(fig)
    return seq, attn


def load_attention():
    d = np.load(ATTENTION_PATH)
    return str(d["sequence"]), d["weights"]


if __name__ == "__main__":
    s, w = save_attention()
    print(f"Sequence {s} -> weights {w.shape}; rows sum to 1: {np.allclose(w.sum(1), 1)}")
