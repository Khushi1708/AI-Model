"""Text embedder.

Uses sentence-transformers (all-MiniLM-L6-v2) when it is installed and can be loaded.
Otherwise it falls back to a deterministic, dependency-free hashing embedder
(word uni/bi-grams + character tri-grams) so the whole project runs offline.
"""
import zlib
import numpy as np
from .text_utils import tokenize

_ST_MODEL = None
_ST_TRIED = False


def _load_sentence_transformer():
    global _ST_MODEL, _ST_TRIED
    if _ST_TRIED:
        return _ST_MODEL
    _ST_TRIED = True
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _ST_MODEL = None
    return _ST_MODEL


class TextEmbedder:
    def __init__(self, dim: int = 768, prefer_neural: bool = True):
        self.dim = dim
        self.model = _load_sentence_transformer() if prefer_neural else None

    @property
    def backend(self) -> str:
        return "sentence-transformers (all-MiniLM-L6-v2)" if self.model is not None else "hashing n-gram embedder (offline)"

    @staticmethod
    def _h(token: str) -> int:
        return zlib.crc32(token.encode("utf-8"))

    def _hash_embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        toks = tokenize(text)
        feats = []
        feats += [(t, 1.0) for t in toks]
        feats += [(a + "_" + b, 0.8) for a, b in zip(toks, toks[1:])]
        joined = " ".join(toks)
        feats += [("c:" + joined[i:i + 3], 0.15) for i in range(max(0, len(joined) - 2))]
        for tok, w in feats:
            h = self._h(tok)
            idx = h % self.dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] += sign * w
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec

    def embed(self, texts):
        texts = list(texts)
        if self.model is not None:
            arr = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float64)
            return arr
        return np.vstack([self._hash_embed(t) for t in texts]) if texts else np.zeros((0, self.dim))

    @staticmethod
    def cosine_matrix(emb: np.ndarray) -> np.ndarray:
        if len(emb) == 0:
            return np.zeros((0, 0))
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        e = emb / norms
        return np.clip(e @ e.T, -1.0, 1.0)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))

    @staticmethod
    def pca_2d(emb: np.ndarray) -> np.ndarray:
        """Project embeddings to 2-D with PCA (numpy SVD, no sklearn needed)."""
        n = len(emb)
        if n == 0:
            return np.zeros((0, 2))
        if n == 1:
            return np.zeros((1, 2))
        x = emb - emb.mean(axis=0, keepdims=True)
        try:
            u, s, _ = np.linalg.svd(x, full_matrices=False)
            coords = u[:, :2] * s[:2]
        except np.linalg.LinAlgError:
            coords = np.zeros((n, 2))
        if coords.shape[1] < 2:
            coords = np.hstack([coords, np.zeros((n, 2 - coords.shape[1]))])
        return coords
