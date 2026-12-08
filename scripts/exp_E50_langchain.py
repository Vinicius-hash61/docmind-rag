"""E50: o mesmo RAG (so a busca) feito com LangChain vs. nossa implementacao.
LC-A = uso de tutorial (splitter generico, sem prefixos E5, so denso).
LC-B = nossos chunks por artigo + prefixos, com BM25Retriever / EnsembleRetriever do LangChain.
Rodar com .venv-lc. Mesmas 598 perguntas e metricas do E10/E12."""
import json, pathlib, re, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

KS = (1, 5, 10, 20, 50)
D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            dg.add(r["file"]); pg |= {(r["file"], n) for a in r["artigos"] for n in parse_gold(a["artigo"])}
    return dg, pg
G = [gold(q) for q in Q]
nossos = [c for d in D for c in chunk_documento(d["filename"], d["filedata"])]
existentes = {(c["doc"], c["artigo"]) for c in nossos if c["artigo"] is not None}

def avaliar(ranked, modo_artigo):
    """ranked: lista (por pergunta) de Documents ordenados. modo_artigo: 'rotulo' (metadata) ou 'texto' (contem 'Art. N')."""
    out = {}
    for nivel in ("documento", "artigo"):
        hit = {k: [] for k in KS}; rr = []
        for docs_q, (dg, pg) in zip(ranked, G):
            if nivel == "artigo":
                pg = {p for p in pg if p in existentes}
                if not pg: continue
                if modo_artigo == "rotulo": ok = [(d.metadata["doc"], d.metadata["artigo"]) in pg for d in docs_q]
                else: ok = [any(d.metadata["doc"] == p[0] and re.search(rf"\bArt\. ?{p[1]}\b", d.page_content) for p in pg) for d in docs_q]
            else: ok = [d.metadata["doc"] in dg for d in docs_q]
            for k in KS: hit[k].append(any(ok[:k]))
            rr.append(next((1/(r+1) for r, o in enumerate(ok[:10]) if o), 0.0))
        out[nivel] = {"n_perguntas": len(rr), **{f"hit@{k}": round(float(np.mean(hit[k])), 3) for k in KS}, "MRR@10": round(float(np.mean(rr)), 3)}
    return out

class ST(Embeddings):  # equivale ao HuggingFaceEmbeddings (langchain-huggingface conflita com o huggingface_hub do ambiente)
    def __init__(s, prefixo_doc="", prefixo_q=""):
        s.m = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda"); s.pd, s.pq = prefixo_doc, prefixo_q
    def embed_documents(s, t): return s.m.encode([s.pd + x for x in t], batch_size=32, normalize_embeddings=True).tolist()
    def embed_query(s, t): return s.m.encode(s.pq + t, normalize_embeddings=True).tolist()
base = ST()                                   # LC-A: sem prefixos (comportamento padrao dos tutoriais)
base_e5 = ST("passage: ", "query: ")          # LC-B: com prefixos
res = {"langchain_versions": {}, "configs": {}}
from importlib.metadata import version
res["langchain_versions"] = {p: version(p) for p in ("langchain-core", "langchain-community", "langchain-classic", "langchain-text-splitters", "rank-bm25")}
perguntas = [q["question_text"] for q in Q]

def rodar(nome, retriever, modo):
    t = time.time(); ranked = [retriever.invoke(p) for p in perguntas]; dt = time.time() - t
    res["configs"][nome] = {"tempo_consultas_s": round(dt, 1), **avaliar(ranked, modo)}; print(nome, json.dumps(res["configs"][nome], ensure_ascii=False)); return ranked

# ---- LC-A: tutorial ----
t = time.time(); sp = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docsA = sp.create_documents([d["filedata"] for d in D], metadatas=[{"doc": d["filename"]} for d in D]); tsplit = time.time() - t
t = time.time(); vsA = InMemoryVectorStore.from_documents(docsA, base); tindexA = time.time() - t
res["LC-A_info"] = {"chunks": len(docsA), "tempo_split_s": round(tsplit, 1), "tempo_indexacao_s": round(tindexA, 1)}; print(res["LC-A_info"])
rodar("LC-A_denso_tutorial", vsA.as_retriever(search_kwargs={"k": 50}), "texto"); del vsA

# ---- LC-B: nossos chunks ----
docsB = [Document(page_content=c["texto"], metadata={"doc": c["doc"], "artigo": -1 if c["artigo"] is None else c["artigo"]}) for c in nossos]
t = time.time(); vsB = InMemoryVectorStore.from_documents(docsB, base_e5); tindexB = time.time() - t
t = time.time(); bm = BM25Retriever.from_documents(docsB, k=50); tbm = time.time() - t
res["LC-B_info"] = {"chunks": len(docsB), "tempo_indexacao_densa_s": round(tindexB, 1), "tempo_indexacao_bm25_s": round(tbm, 1)}; print(res["LC-B_info"])
dens = vsB.as_retriever(search_kwargs={"k": 50})
rodar("LC-B1_denso_prefixos", dens, "rotulo"); rodar("LC-B2_bm25_padrao", bm, "rotulo")
rodar("LC-B3_ensemble", EnsembleRetriever(retrievers=[bm, dens], weights=[.5, .5]), "rotulo")
json.dump(res, open(ROOT/"reports/E50_langchain.json", "w"), indent=2, ensure_ascii=False)
