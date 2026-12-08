"""E12: BM25 x denso (E5) x hibrido (RRF). Mesmas 598 perguntas e metricas do E10/E14."""
import json, pathlib, re, sys, unicodedata
import numpy as np, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold

D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
chunks = [c for d in D for c in chunk_documento(d["filename"], d["filedata"])]
docs = np.array([c["doc"] for c in chunks]); arts = np.array([-1 if c["artigo"] is None else c["artigo"] for c in chunks])

def tok(s):  # minusculas, sem acento, palavras com 2+ letras/digitos
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"\w+", s) if len(t) > 1]

# --- BM25 (k1=1.5, b=0.75) com matriz esparsa ---
cv = CountVectorizer(tokenizer=tok, lowercase=False, token_pattern=None)
TF = cv.fit_transform([c["texto"] for c in chunks]).tocsr().astype(np.float32)
N = TF.shape[0]; df = np.asarray((TF > 0).sum(0)).ravel(); idf = np.log(1 + (N - df + .5) / (df + .5))
dl = np.asarray(TF.sum(1)).ravel(); k1, b = 1.5, .75
TF = TF.tocoo(); den = TF.data + k1 * (1 - b + b * dl[TF.row] / dl.mean())
W = sp.csr_matrix((TF.data * (k1 + 1) / den * idf[TF.col], (TF.row, TF.col)), shape=TF.shape)
QB = (cv.transform([q["question_text"] for q in Q]) > 0).astype(np.float32)
S_bm25 = (QB @ W.T).toarray()
# --- denso (vetores do E10) ---
m = SentenceTransformer("intfloat/multilingual-e5-small")
P = np.load(ROOT/"data/index/chunks_com_prefixo.npy")
S_den = m.encode(["query: " + q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True) @ P.T
# --- RRF ---
def ranks(S, n=200):
    top = np.argsort(-S, axis=1)[:, :n]; R = np.zeros_like(S, dtype=np.float32)
    for i in range(len(S)): R[i, top[i]] = 1 / (60 + np.arange(1, n + 1))
    return R
S_hib = ranks(S_den) + ranks(S_bm25)

KS = (1, 5, 10, 20, 50); existentes = set(zip(docs.tolist(), arts.tolist()))
def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            dg.add(r["file"]); pg |= {(r["file"], n) for a in r["artigos"] for n in parse_gold(a["artigo"])}
    return dg, pg
G = [gold(q) for q in Q]
def avaliar(S):
    top = np.argsort(-S, axis=1)[:, :max(KS)]; out = {}
    for nivel in ("documento", "artigo"):
        hit = {k: [] for k in KS}; rr = []
        for i, (dg, pg) in enumerate(G):
            if nivel == "artigo":
                pg = {p for p in pg if p in existentes}
                if not pg: continue
            ok = [(docs[j] in dg) if nivel == "documento" else ((docs[j], arts[j]) in pg) for j in top[i]]
            for k in KS: hit[k].append(any(ok[:k]))
            rr.append(next((1/(r+1) for r, o in enumerate(ok[:10]) if o), 0.0))
        out[nivel] = {"n_perguntas": len(rr), **{f"hit@{k}": round(float(np.mean(hit[k])), 3) for k in KS}, "MRR@10": round(float(np.mean(rr)), 3)}
    return out
res = {"n_chunks": len(chunks), "vocab": len(cv.vocabulary_), "bm25_k1": k1, "bm25_b": b, "rrf_k": 60}
for nome, S in {"denso": S_den, "bm25": S_bm25, "hibrido_rrf": S_hib}.items():
    res[nome] = avaliar(S); print(nome, json.dumps(res[nome], ensure_ascii=False))
json.dump(res, open(ROOT/"reports/E12_bm25_hibrido.json", "w"), indent=2, ensure_ascii=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, nivel in zip(axs, ("documento", "artigo")):
    for nome, cor in (("denso", "#1f77b4"), ("bm25", "#ff7f0e"), ("hibrido_rrf", "#2ca02c")):
        ax.plot(KS, [res[nome][nivel][f"hit@{k}"] for k in KS], "o-", label=nome, color=cor)
    ax.set_title(f"Nível {nivel} (n={res['denso'][nivel]['n_perguntas']})"); ax.set_xlabel("k (chunks recuperados)"); ax.set_xscale("log"); ax.set_xticks(KS, KS); ax.grid(alpha=.3)
axs[0].set_ylabel("hit@k (acertou algum gabarito)"); axs[0].legend()
fig.suptitle("E12 – BM25 × denso (E5-small) × híbrido (RRF) | BR-TaxQA-R v1.1, 20.216 chunks"); fig.tight_layout(); fig.savefig(ROOT/"reports/figs/E12_bm25_hibrido.png", dpi=130)
