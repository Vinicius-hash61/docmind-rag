"""E19: Qdrant (modo local persistente) x NumPy. Mesmos vetores (E10 com prefixo), mesmas 598 perguntas."""
import json, pathlib, shutil, sys, time
import numpy as np, psutil
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold

D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
chunks = [c for d in D for c in chunk_documento(d["filename"], d["filedata"])]
docs = np.array([c["doc"] for c in chunks]); arts = np.array([-1 if c["artigo"] is None else c["artigo"] for c in chunks])
P = np.load(ROOT/"data/index/chunks_com_prefixo.npy"); assert len(P) == len(chunks)
m = SentenceTransformer("intfloat/multilingual-e5-small")
E = m.encode(["query: " + q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True)
KS = (1, 5, 10, 20, 50); proc = psutil.Process(); res = {"n_chunks": len(chunks), "n_perguntas": len(Q)}

# --- NumPy (referencia): latencia por pergunta, uma a uma ---
t_np = []; top_np = []
for v in E:
    t = time.perf_counter(); s = P @ v; idx = np.argpartition(-s, 50)[:50]; idx = idx[np.argsort(-s[idx])]; t_np.append(time.perf_counter() - t); top_np.append(idx)
res["numpy"] = {"ms_por_consulta_mediana": round(1000 * float(np.median(t_np)), 2), "ms_p95": round(1000 * float(np.percentile(t_np, 95)), 2), "total_s": round(sum(t_np), 2)}

# --- Qdrant local persistente ---
path = ROOT/"data/qdrant"; shutil.rmtree(path, ignore_errors=True)
rss0 = proc.memory_info().rss / 2**20
cl = QdrantClient(path=str(path)); cl.create_collection("chunks", vectors_config=models.VectorParams(size=P.shape[1], distance=models.Distance.COSINE))
t = time.time()
for i in range(0, len(P), 1000):
    cl.upsert("chunks", points=[models.PointStruct(id=j, vector=P[j].tolist(), payload={"doc": chunks[j]["doc"], "artigo": int(arts[j])}) for j in range(i, min(i + 1000, len(P)))])
t_ind = time.time() - t
t_q = []; top_q = []
for v in E:
    t = time.perf_counter(); r = cl.query_points("chunks", query=v.tolist(), limit=50).points; t_q.append(time.perf_counter() - t); top_q.append([p.id for p in r])
res["qdrant_local"] = {"tempo_indexacao_s": round(t_ind, 1), "ms_por_consulta_mediana": round(1000 * float(np.median(t_q)), 2), "ms_p95": round(1000 * float(np.percentile(t_q, 95)), 2), "total_s": round(sum(t_q), 2),
                       "disco_MB": round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 1), "aumento_RAM_MB": round(proc.memory_info().rss / 2**20 - rss0, 0)}
cl.close()
# --- Qdrant: reabrir o banco persistido e consultar de novo (persistencia) ---
cl2 = QdrantClient(path=str(path)); n = cl2.count("chunks").count; r2 = [p.id for p in cl2.query_points("chunks", query=E[0].tolist(), limit=50).points]; cl2.close()
res["persistencia"] = {"pontos_apos_reabrir": n, "mesma_resposta_pergunta0": r2 == top_q[0]}

# --- equivalencia dos resultados ---
for k in (10, 50):
    iguais = np.mean([set(a[:k].tolist()) == set(b[:k]) for a, b in zip(top_np, top_q)]); jac = np.mean([len(set(a[:k].tolist()) & set(b[:k])) / k for a, b in zip(top_np, top_q)])
    res[f"equivalencia_top{k}"] = {"conjuntos_identicos": round(float(iguais), 4), "sobreposicao_media": round(float(jac), 4)}
gold = []
for q in Q:
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r_ in l: dg.add(r_["file"]); pg |= {(r_["file"], n_) for a in r_["artigos"] for n_ in parse_gold(a["artigo"])}
    gold.append((dg, pg))
ex = set(zip(docs.tolist(), arts.tolist()))
def avalia(tops):
    out = {}
    for nivel in ("documento", "artigo"):
        hit = {k: [] for k in KS}
        for tp, (dg, pg) in zip(tops, gold):
            if nivel == "artigo":
                pg = {p for p in pg if p in ex}
                if not pg: continue
            ok = [(docs[j] in dg) if nivel == "documento" else ((docs[j], arts[j]) in pg) for j in tp]
            for k in KS: hit[k].append(any(ok[:k]))
        out[nivel] = {f"hit@{k}": round(float(np.mean(hit[k])), 3) for k in KS}
    return out
res["metricas_numpy"] = avalia(top_np); res["metricas_qdrant"] = avalia(top_q); res["latencias_ms"] = {"numpy": [round(1000 * x, 2) for x in t_np], "qdrant": [round(1000 * x, 2) for x in t_q]}
json.dump(res, open(ROOT/"reports/E19_qdrant.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "latencias_ms"}, ensure_ascii=False, indent=1))
