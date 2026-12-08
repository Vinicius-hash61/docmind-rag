"""E11 (tamanho do chunk) e E13 (modelo de embedding): denso x BM25 x hibrido, mesmas 598 perguntas e metricas do E10/E12.
Configs: (e5-small, tam 500/1000/1500/2500) e (e5-base, tam 1500). Vetores em cache em data/index/. Saida: reports/E11_E13_chunk_modelo.json (gravada a cada config)."""
import json, pathlib, re, sys, time, unicodedata
import numpy as np, scipy.sparse as sp
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold

D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
KS = (1, 5, 10, 20, 50)
CONFIGS = [("e5-small", "intfloat/multilingual-e5-small", 1500, 200), ("e5-small", "intfloat/multilingual-e5-small", 2500, 300), ("e5-small", "intfloat/multilingual-e5-small", 1000, 200),
           ("e5-small", "intfloat/multilingual-e5-small", 500, 100), ("e5-base", "intfloat/multilingual-e5-base", 1500, 200)]
def tok(s):
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode(); return [t for t in re.findall(r"\w+", s) if len(t) > 1]
def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l: dg.add(r["file"]); pg |= {(r["file"], n) for a in r["artigos"] for n in parse_gold(a["artigo"])}
    return dg, pg
G = [gold(q) for q in Q]
out = {"n_perguntas": len(Q), "configs": {}}
for nome, hf, tam, sobre in CONFIGS:
    chave = f"{nome}_tam{tam}"; t0 = time.time()
    chunks = [c for d in D for c in chunk_documento(d["filename"], d["filedata"], tam, sobre)]
    docs = np.array([c["doc"] for c in chunks]); arts = np.array([-1 if c["artigo"] is None else c["artigo"] for c in chunks]); ex = set(zip(docs.tolist(), arts.tolist()))
    m = SentenceTransformer(hf); f = ROOT/f"data/index/E11_{chave}.npy"
    if f.exists(): P = np.load(f); t_emb = 0.0
    else:
        t = time.time(); P = m.encode(["passage: " + c["texto"] for c in chunks], batch_size=32, normalize_embeddings=True).astype(np.float32); t_emb = time.time() - t; np.save(f, P)
    S_den = m.encode(["query: " + q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True) @ P.T
    cv = CountVectorizer(tokenizer=tok, lowercase=False, token_pattern=None); TF = cv.fit_transform([c["texto"] for c in chunks]).tocoo().astype(np.float32)
    N = TF.shape[0]; df = np.bincount(TF.col, minlength=TF.shape[1]); idf = np.log(1 + (N - df + .5) / (df + .5)); dl = np.asarray(TF.tocsr().sum(1)).ravel()
    W = sp.csr_matrix((TF.data * 2.5 / (TF.data + 1.5 * (.25 + .75 * dl[TF.row] / dl.mean())) * idf[TF.col], (TF.row, TF.col)), shape=TF.shape)
    S_bm = (cv.transform([q["question_text"] for q in Q]).astype(bool).astype(np.float32) @ W.T).toarray()
    def rrf(S):
        top = np.argsort(-S, axis=1)[:, :200]; R = np.zeros_like(S, dtype=np.float32)
        for i in range(len(S)): R[i, top[i]] = 1 / (60 + np.arange(1, 201))
        return R
    def avalia(S):
        top = np.argsort(-S, axis=1)[:, :max(KS)]; r = {}
        for nivel in ("documento", "artigo"):
            hit = {k: [] for k in KS}; rr = []
            for i, (dg, pg) in enumerate(G):
                if nivel == "artigo":
                    pg = {p for p in pg if p in ex}
                    if not pg: continue
                ok = [(docs[j] in dg) if nivel == "documento" else ((docs[j], arts[j]) in pg) for j in top[i]]
                for k in KS: hit[k].append(any(ok[:k]))
                rr.append(next((1 / (x + 1) for x, o in enumerate(ok[:10]) if o), 0.0))
            r[nivel] = {"n": len(rr), **{f"hit@{k}": round(float(np.mean(hit[k])), 3) for k in KS}, "MRR@10": round(float(np.mean(rr)), 3)}
        return r
    out["configs"][chave] = {"modelo": hf, "tam": tam, "sobreposicao": sobre, "n_chunks": len(chunks), "dim": int(P.shape[1]), "segundos_embeddings": round(t_emb, 1),
                              "denso": avalia(S_den), "bm25": avalia(S_bm), "hibrido": avalia(rrf(S_den) + rrf(S_bm)), "segundos_total": round(time.time() - t0, 1)}
    print(chave, "chunks", len(chunks), "| artigo hit@10 denso/bm25/hibrido:", out["configs"][chave]["denso"]["artigo"]["hit@10"], out["configs"][chave]["bm25"]["artigo"]["hit@10"], out["configs"][chave]["hibrido"]["artigo"]["hit@10"], flush=True)
    json.dump(out, open(ROOT/"reports/E11_E13_chunk_modelo.json", "w"), indent=2, ensure_ascii=False)
    del m, P, S_den, S_bm
