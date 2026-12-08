"""E10 (prefixos) + E14 (doc x artigo): busca por cosseno em NumPy sobre todos os chunks.
Gabarito: BR-TaxQA-R v1.1. Consulta = question_text. Saida: reports/E10_E14_recall.json"""
import json, pathlib, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold

IDX = ROOT/"data/index"; IDX.mkdir(parents=True, exist_ok=True)
D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
chunks = [c for d in D for c in chunk_documento(d["filename"], d["filedata"])]
docs = np.array([c["doc"] for c in chunks]); arts = np.array([-1 if c["artigo"] is None else c["artigo"] for c in chunks])
m = SentenceTransformer("intfloat/multilingual-e5-small")
KS = (1, 5, 10, 20, 50)

def embutir(nome, textos):
    f = IDX/f"{nome}.npy"
    if f.exists(): return np.load(f)
    t = time.time(); E = m.encode(textos, batch_size=32, normalize_embeddings=True).astype(np.float32)
    np.save(f, E); print(f"  {nome}: {len(textos)} em {time.time()-t:.0f}s"); return E

def gold(q):
    docs_g, pares = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            docs_g.add(r["file"])
            for a in r["artigos"]:
                for n in parse_gold(a["artigo"]): pares.add((r["file"], n))
    return docs_g, pares

existentes = set(zip(docs.tolist(), arts.tolist()))
G = [gold(q) for q in Q]
res = {"n_chunks": len(chunks), "n_perguntas": len(Q)}
for cfg, (pp, pq) in {"com_prefixo": ("passage: ", "query: "), "sem_prefixo": ("", "")}.items():
    P = embutir(f"chunks_{cfg}", [pp + c["texto"] for c in chunks])
    S = m.encode([pq + q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True) @ P.T
    top = np.argsort(-S, axis=1)[:, :max(KS)]
    out = {}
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
    res[cfg] = out; print(cfg, json.dumps(out, ensure_ascii=False))
json.dump(res, open(ROOT/"reports/E10_E14_recall.json", "w"), indent=2, ensure_ascii=False)
