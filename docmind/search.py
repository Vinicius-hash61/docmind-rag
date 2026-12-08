"""Busca hibrida (E5 denso + BM25 proprio, fusao RRF) sobre chunks por artigo.

Reproduz o baseline medido no E12 (artigo hit@10 = 65,7%). Sem frameworks de RAG.
"""
from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from .chunking import chunk_documento

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "referred_legal_documents_QA_2024_v1.1.json"
VETORES = ROOT / "data" / "index" / "chunks_com_prefixo.npy"
MODELO = "intfloat/multilingual-e5-small"


@dataclass
class Trecho:
    posicao: int          # indice do chunk no corpus completo
    doc: str
    artigo: int | None
    texto: str
    score: float


def _tok(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"\w+", s) if len(t) > 1]


class Indice:
    """Carrega chunks, vetores E5 e matriz BM25. `excluir_docs` remove documentos do universo de busca."""

    def __init__(self, excluir_docs: set[str] | None = None, k1: float = 1.5, b: float = 0.75):
        docs = json.load(open(RAW, encoding="utf8"))
        self.chunks = [c for d in docs for c in chunk_documento(d["filename"], d["filedata"])]
        if not VETORES.exists():
            raise FileNotFoundError(f"{VETORES} nao existe; rode scripts/exp_E10_E14_recall_numpy.py")
        self.vetores = np.load(VETORES)
        assert len(self.vetores) == len(self.chunks), "vetores desatualizados em relacao aos chunks"
        excluir = excluir_docs or set()
        self.ativos = np.array([i for i, c in enumerate(self.chunks) if c["doc"] not in excluir])
        self._cv = CountVectorizer(tokenizer=_tok, lowercase=False, token_pattern=None)
        tf = self._cv.fit_transform([self.chunks[i]["texto"] for i in self.ativos]).tocoo().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        dl = np.asarray(tf.tocsr().sum(1)).ravel()
        den = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        self._w = sp.csr_matrix((tf.data * (k1 + 1) / den * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
        self._modelo = None

    def _embutir_consulta(self, q: str) -> np.ndarray:
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer
            self._modelo = SentenceTransformer(MODELO)
        return self._modelo.encode("query: " + q, normalize_embeddings=True)

    @staticmethod
    def _rrf(rank_idx: np.ndarray, n: int) -> np.ndarray:
        r = np.zeros(n, dtype=np.float32)
        r[rank_idx] = 1.0 / (60 + np.arange(1, len(rank_idx) + 1))
        return r

    def buscar(self, consulta: str, k: int = 5, modo: str = "hibrido", excluir_docs: set[str] | None = None) -> list[Trecho]:
        """`excluir_docs`: documentos ignorados nesta consulta (usado no teste de recusa, E17)."""
        v = self.vetores[self.ativos]
        s_den = v @ self._embutir_consulta(consulta) if modo in ("hibrido", "denso") else None
        qb = (self._cv.transform([consulta]) > 0).astype(np.float32)
        s_bm = np.asarray((qb @ self._w.T).todense()).ravel() if modo in ("hibrido", "bm25") else None
        n = len(self.ativos)
        if excluir_docs:
            if not hasattr(self, "_docs_ativos"):
                self._docs_ativos = np.array([self.chunks[i]["doc"] for i in self.ativos])
            fora = np.isin(self._docs_ativos, list(excluir_docs))
            if s_den is not None: s_den = np.where(fora, -np.inf, s_den)
            if s_bm is not None: s_bm = np.where(fora, -np.inf, s_bm)
        top = lambda s: np.argsort(-s)[:200]
        if modo == "denso":
            score = s_den
        elif modo == "bm25":
            score = s_bm
        else:
            score = self._rrf(top(s_den), n) + self._rrf(top(s_bm), n)
        if excluir_docs:
            score = np.where(fora, -np.inf, score)
        melhores = np.argsort(-score)[:k]
        out = []
        for j in melhores:
            i = int(self.ativos[j]); c = self.chunks[i]
            out.append(Trecho(i, c["doc"], c["artigo"], c["texto"], float(score[j])))
        return out
