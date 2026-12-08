"""Mapa 2D (t-SNE) de embeddings E5 de chunks legais reais + perguntas reais."""
import collections, json, pathlib, random, sys, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold

random.seed(0)
D = {d["filename"]: d["filedata"] for d in json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))}
Q = json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8"))
cont = collections.Counter(r["file"] for q in Q for l in q["all_formatted_references"].values() for r in l)
docs = [n for n, _ in cont.most_common(40) if any(c["artigo"] for c in chunk_documento(n, D[n]))][:6]
chunks = []
for n in docs:
    cs = list(chunk_documento(n, D[n])); chunks += random.sample(cs, min(250, len(cs)))
# perguntas: 1 gabarito dentro dos 6 docs, com artigo, mapeado a um chunk
perg = []
for q in Q:
    for l in q["all_formatted_references"].values():
        for r in l:
            if r["file"] in docs and r["artigos"] and len(perg) < 5 and all(p["question_number"] != q["question_number"] for p in perg):
                nums = set().union(*(parse_gold(a["artigo"]) for a in r["artigos"]))
                todos = [c for c in chunk_documento(r["file"], D[r["file"]]) if c["artigo"] in nums]
                if todos:
                    chunks += [c for c in todos[:1] if c not in chunks]
                    perg.append({"question_number": q["question_number"], "texto": q["question_text"], "gold": todos[0]})
m = SentenceTransformer("intfloat/multilingual-e5-small")
t = time.time(); P = m.encode(["passage: " + c["texto"] for c in chunks], normalize_embeddings=True, batch_size=32); dt = time.time() - t
print(f"{len(chunks)} chunks em {dt:.1f}s = {len(chunks)/dt:.1f} chunks/s -> estimativa p/ 20216: {20216/(len(chunks)/dt)/60:.1f} min")
Qv = m.encode(["query: " + p["texto"] for p in perg], normalize_embeddings=True)
sims = Qv @ P.T
for i, p in enumerate(perg):
    gi = next(k for k, c in enumerate(chunks) if c is p["gold"] or c == p["gold"])
    rank = int((sims[i] > sims[i][gi]).sum()) + 1
    print(f"Q{p['question_number']}: gold {p['gold']['doc'][:30]} art.{p['gold']['artigo']} -> posicao {rank} de {len(chunks)} (cos={sims[i][gi]:.3f}) | {p['texto'][:70]}")
    p["gi"] = gi
X = TSNE(n_components=2, perplexity=30, random_state=0, metric="cosine").fit_transform(np.vstack([P, Qv]))
fig, ax = plt.subplots(figsize=(11, 8)); cores = plt.cm.tab10.colors
for k, n in enumerate(docs):
    idx = [j for j, c in enumerate(chunks) if c["doc"] == n]
    ax.scatter(X[idx, 0], X[idx, 1], s=12, color=cores[k], alpha=.55, label=n.replace(".txt", "")[:38])
for i, p in enumerate(perg):
    qx, gx = X[len(chunks) + i], X[p["gi"]]
    ax.plot([qx[0], gx[0]], [qx[1], gx[1]], "k--", lw=.8, alpha=.6)
    ax.scatter(*gx, s=120, facecolors="none", edgecolors="k", lw=1.6)
    ax.scatter(*qx, marker="*", s=300, color="gold", edgecolors="k", zorder=5); ax.annotate(f"Q{p['question_number']}", qx, xytext=(5, 5), textcoords="offset points", weight="bold")
ax.set_title("Embeddings E5 de chunks legais reais (t-SNE)  |  estrela = pergunta, circulo = chunk do gabarito"); ax.legend(fontsize=7, loc="best"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); out = ROOT/"reports/embeddings_map.png"; fig.savefig(out, dpi=130); print("salvo", out)
