"""E55: testes pareados (nivel de artigo) para prefixos (E10), tamanho do trecho (E11) e E5-base (E13), com os vetores ja gravados.
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/exp_E55_testes_busca.py
"""
import json, pathlib, sys
import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold
from docmind.search import _tok

D = json.load(open(ROOT / "data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
Q = [q for q in json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
m = {"small": SentenceTransformer("intfloat/multilingual-e5-small", device="cpu"), "base": SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")}
EQ = {k: v.encode(["query: " + q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True) for k, v in m.items()}
EQsem = m["small"].encode([q["question_text"] for q in Q], batch_size=32, normalize_embeddings=True)
SOBRE = {500: 100, 1000: 200, 1500: 200, 2500: 300}  # mesmas janelas do E11


def hits(nome_vetores, tamanho, eq, hibrido):
    C = [c for d in D for c in chunk_documento(d["filename"], d["filedata"], tamanho, SOBRE[tamanho])]
    V = np.load(ROOT / "data/index" / nome_vetores); assert len(V) == len(C), (nome_vetores, len(V), len(C))
    docs = [c["doc"] for c in C]; arts = [c["artigo"] for c in C]; exist = {(d, a) for d, a in zip(docs, arts) if a is not None}
    S = eq @ V.T
    if hibrido:
        cv = CountVectorizer(tokenizer=_tok, lowercase=False, token_pattern=None); tf = cv.fit_transform([c["texto"] for c in C]).tocoo().astype(np.float32)
        n = tf.shape[0]; df = np.bincount(tf.col, minlength=tf.shape[1]); idf = np.log(1 + (n - df + .5) / (df + .5)); dl = np.asarray(tf.tocsr().sum(1)).ravel()
        den = tf.data + 1.5 * (.25 + .75 * dl[tf.row] / dl.mean()); W = sp.csr_matrix((tf.data * 2.5 / den * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
        B = np.asarray(((cv.transform([q["question_text"] for q in Q]) > 0).astype(np.float32) @ W.T).todense())

        def rr(s):
            r = np.zeros_like(s, dtype=np.float32)
            for i in range(len(s)):
                t = np.argsort(-s[i])[:200]; r[i, t] = 1 / (60 + np.arange(1, 201))
            return r
        S = rr(S) + rr(B)
    top = np.argsort(-S, axis=1)[:, :10]; out = {}
    for i, q in enumerate(Q):
        pg = {(r["file"], n) for l in q["all_formatted_references"].values() for r in l for a in r["artigos"] for n in parse_gold(a["artigo"])} & exist
        if pg: out[q["question_number"]] = any((docs[j], arts[j]) in pg for j in top[i])
    return out


rng = np.random.default_rng(0); res = {}


def comparar(nome, a, b):
    ns = sorted(set(a) & set(b)); x = np.array([a[n] for n in ns], float); y = np.array([b[n] for n in ns], float); d = y - x
    bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1); mais, menos = int((d > 0).sum()), int((d < 0).sum())
    res[nome] = {"n": len(ns), "a": round(100 * x.mean(), 1), "b": round(100 * y.mean(), 1), "dif_b_menos_a": round(100 * d.mean(), 1),
                 "ic95": [round(100 * float(np.quantile(bs, q)), 1) for q in (.025, .975)], "p_mcnemar": float(binomtest(mais, mais + menos).pvalue) if mais + menos else 1.0}
    print(nome, res[nome], flush=True)


ref_d = hits("E11_e5-small_tam1500.npy", 1500, EQ["small"], False); ref_h = hits("E11_e5-small_tam1500.npy", 1500, EQ["small"], True)
comparar("prefixos: sem -> com (denso)", hits("chunks_sem_prefixo.npy", 1500, EQsem, False), hits("chunks_com_prefixo.npy", 1500, EQ["small"], False))
for t in (500, 1000, 2500):
    comparar(f"trecho {t} -> 1500 (hibrido)", hits(f"E11_e5-small_tam{t}.npy", t, EQ["small"], True), ref_h)
comparar("e5-small -> e5-base (denso)", ref_d, hits("E11_e5-base_tam1500.npy", 1500, EQ["base"], False))
comparar("e5-small -> e5-base (hibrido)", ref_h, hits("E11_e5-base_tam1500.npy", 1500, EQ["base"], True))
json.dump({"nivel": "artigo", "k": 10, "comparacoes": res}, open(ROOT / "reports/E55_testes_busca.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
(ROOT / "reports/tabelas/E55_testes_busca.md").write_text("\n".join(["**Tabela E55 – Comparações pareadas na busca (artigo, 10 resultados).**", "", "| Comparação | n | A % | B % | B − A | IC95 | p |", "|---|---|---|---|---|---|---|"] +
    [f"| {k} | {v['n']} | {v['a']} | {v['b']} | {v['dif_b_menos_a']} | {v['ic95'][0]} a {v['ic95'][1]} | {v['p_mcnemar']:.2g} |" for k, v in res.items()]) + "\n", encoding="utf8")
(ROOT / "reports/tabelas/E55_testes_busca.csv").write_text("comparacao;n;a;b;dif;ic_inf;ic_sup;p\n" + "".join(f"{k};{v['n']};{v['a']};{v['b']};{v['dif_b_menos_a']};{v['ic95'][0]};{v['ic95'][1]};{v['p_mcnemar']}\n" for k, v in res.items()), encoding="utf-8-sig")
