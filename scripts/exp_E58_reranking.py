"""E58: reordenar os 50 primeiros da busca hibrida com cross-encoder. Protocolo: reports/E58_protocolo.md
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/exp_E58_reranking.py
"""
import json, pathlib, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import CountVectorizer

ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold
from docmind.search import _tok

D = json.load(open(ROOT / "data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
C = [c for d in D for c in chunk_documento(d["filename"], d["filedata"])]
V = np.load(ROOT / "data/index/chunks_com_prefixo.npy"); assert len(V) == len(C)
docs = [c["doc"] for c in C]; arts = [c["artigo"] for c in C]; exist = {(d, a) for d, a in zip(docs, arts) if a is not None}

# gabarito por artigo (mesma regra do E55)
G = {}
for i, q in enumerate(Q):
    pg = {(r["file"], n) for l in q["all_formatted_references"].values() for r in l for a in r["artigos"] for n in parse_gold(a["artigo"])} & exist
    if pg: G[i] = pg
idx = sorted(G); print("perguntas:", len(idx), flush=True)
n_rel = {i: sum((d, a) in G[i] for d, a in zip(docs, arts)) for i in idx}

# A1: hibrido (igual ao E12)
m = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda")
S = m.encode(["query: " + Q[i]["question_text"] for i in idx], batch_size=32, normalize_embeddings=True) @ V.T
cv = CountVectorizer(tokenizer=_tok, lowercase=False, token_pattern=None); tf = cv.fit_transform([c["texto"] for c in C]).tocoo().astype(np.float32)
n = tf.shape[0]; df = np.bincount(tf.col, minlength=tf.shape[1]); idf = np.log(1 + (n - df + .5) / (df + .5)); dl = np.asarray(tf.tocsr().sum(1)).ravel()
den = tf.data + 1.5 * (.25 + .75 * dl[tf.row] / dl.mean()); W = sp.csr_matrix((tf.data * 2.5 / den * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
B = np.asarray(((cv.transform([Q[i]["question_text"] for i in idx]) > 0).astype(np.float32) @ W.T).todense())


def rr(s):
    r = np.zeros_like(s, dtype=np.float32)
    for k in range(len(s)):
        t = np.argsort(-s[k])[:200]; r[k, t] = 1 / (60 + np.arange(1, 201))
    return r


H = rr(S) + rr(B); TOP50 = np.argsort(-H, axis=1)[:, :50]
del m


def medidas(rank):  # rank: lista de listas de indices de trecho, por pergunta
    out = {f"hit@{k}": [] for k in (1, 5, 10, 50)}; out["rr10"] = []; out["ndcg10"] = []
    for row, i in zip(rank, idx):
        rel = [(docs[j], arts[j]) in G[i] for j in row]
        for k in (1, 5, 10, 50): out[f"hit@{k}"].append(any(rel[:k]))
        out["rr10"].append(next((1 / (p + 1) for p, o in enumerate(rel[:10]) if o), 0.0))
        dcg = sum(1 / np.log2(p + 2) for p, o in enumerate(rel[:10]) if o); idcg = sum(1 / np.log2(p + 2) for p in range(min(10, n_rel[i])))
        out["ndcg10"].append(dcg / idcg if idcg else 0.0)
    return {k: np.array(v, float) for k, v in out.items()}


res = {"protocolo": "reports/E58_protocolo.md", "n": len(idx), "sistemas": {}, "comparacoes": {}}
R = {"A1_hibrido": medidas(TOP50.tolist())}
brutos = {"A1_hibrido": TOP50.tolist()}
for nome, modelo in (("A2_bge_reranker_v2_m3", "BAAI/bge-reranker-v2-m3"), ("A2b_mmarco_minilm", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")):
    ce = CrossEncoder(modelo, device="cuda", max_length=512, model_kwargs={"torch_dtype": "float16"} if "bge" in modelo else {})
    t = time.time(); rank = []
    for k, i in enumerate(idx):
        cand = TOP50[k].tolist(); sc = ce.predict([(Q[i]["question_text"], C[j]["texto"]) for j in cand], batch_size=16)
        rank.append([cand[p] for p in np.argsort(-np.asarray(sc, float), kind="stable")])
        if k % 100 == 0: print(nome, k, round(time.time() - t), "s", flush=True)
    res["sistemas"][nome] = {"modelo": modelo, "segundos_total": round(time.time() - t, 1)}
    R[nome] = medidas(rank); brutos[nome] = rank
    del ce
rng = np.random.default_rng(0)
for nome, r in R.items():
    res["sistemas"].setdefault(nome, {}).update({k: round(float(v.mean()), 4) for k, v in r.items()})
for nome in [k for k in R if k != "A1_hibrido"]:
    a, b = R["A1_hibrido"], R[nome]; c = {}
    for k in ("hit@1", "hit@5", "hit@10"):
        mais, menos = int((b[k] > a[k]).sum()), int((b[k] < a[k]).sum())
        c[k] = {"so_reordenado_acerta": mais, "so_A1_acerta": menos, "p_mcnemar": float(binomtest(mais, mais + menos).pvalue) if mais + menos else 1.0}
    d = b["ndcg10"] - a["ndcg10"]; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    c["ndcg10_dif"] = {"media": round(float(d.mean()), 4), "ic95": [round(float(np.quantile(bs, q)), 4) for q in (.025, .975)]}
    res["comparacoes"][nome] = c
json.dump(res, open(ROOT / "reports/E58_reranking.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
json.dump({"perguntas": [Q[i]["question_number"] for i in idx], "rankings": brutos}, open(ROOT / "reports/E58_rankings_brutos.json", "w", encoding="utf8"))
L = ["**Tabela E58 – Reordenar os 50 primeiros da busca híbrida (artigo, 533 perguntas).**", "", "| Sistema | Acerto@1 | Acerto@5 | Acerto@10 | MRR@10 | nDCG@10 | Tempo total (s) |", "|---|---|---|---|---|---|---|"]
for nome, s in res["sistemas"].items():
    L.append(f"| {nome} | {100*s['hit@1']:.1f}% | {100*s['hit@5']:.1f}% | {100*s['hit@10']:.1f}% | {s['rr10']:.3f} | {s['ndcg10']:.3f} | {s.get('segundos_total', '–')} |")
L += ["", "| Comparação com A1 | Medida | Só reordenado acerta | Só A1 acerta | p |", "|---|---|---|---|---|"]
for nome, c in res["comparacoes"].items():
    for k in ("hit@1", "hit@5", "hit@10"): L.append(f"| {nome} | {k} | {c[k]['so_reordenado_acerta']} | {c[k]['so_A1_acerta']} | {c[k]['p_mcnemar']:.2g} |")
    L.append(f"| {nome} | nDCG@10 (dif. média, IC95) | {c['ndcg10_dif']['media']:+.3f} | {c['ndcg10_dif']['ic95'][0]:+.3f} a {c['ndcg10_dif']['ic95'][1]:+.3f} | – |")
L += ["", "*Protocolo em reports/E58_protocolo.md; limite 0,025 para o acerto@5. Teto do reordenamento = acerto@50 do A1.*"]
(ROOT / "reports/tabelas").mkdir(exist_ok=True); (ROOT / "reports/tabelas/E58_reranking.md").write_text("\n".join(L) + "\n", encoding="utf8")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ks = ["hit@1", "hit@5", "hit@10"]; nomes = list(res["sistemas"]); w = 0.26
for j, nome in enumerate(nomes):
    b = ax.bar([x + (j - 1) * w for x in range(3)], [100 * res["sistemas"][nome][k] for k in ks], w, label=nome); ax.bar_label(b, fmt="%.1f", fontsize=8)
ax.set_xticks(range(3), ["1 trecho", "5 trechos", "10 trechos"]); ax.set_ylabel("% de perguntas com o artigo certo"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
ax.set_title("Reordenar depois da busca (533 perguntas)"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
fig.savefig(ROOT / "reports/figs/F43_reranking.png", dpi=150)
print("\n".join(L))
