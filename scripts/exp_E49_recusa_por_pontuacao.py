"""E49: recusar quando a busca nao acha nada parecido (limiar na similaridade do melhor trecho) separa "com evidencia" de "sem evidencia"?
Mesma amostra de 100 perguntas do E16/E17/E18 (random.seed(0)). Dois bracos, como no E17: dentro (indice completo) e fora (documentos do gabarito removidos da busca).
Mede o cosseno do melhor trecho (modo denso) e a diferenca entre o 1o e o 2o. Varre limiares: recusa correta (fora) x recusa indevida (dentro).
Sem LLM. Saida: reports/E49_recusa_por_pontuacao.json"""
import json, pathlib, random, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import parse_gold
from docmind.search import Indice

Q = [q for q in json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]


def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            dg.add(r["file"]); pg |= {(r["file"], n) for x in r["artigos"] for n in parse_gold(x["artigo"])}
    return dg, pg


idx = Indice()
existentes = {(c["doc"], c["artigo"]) for c in idx.chunks if c["artigo"] is not None}
com_artigo = [q for q in Q if {p for p in gold(q)[1] if p in existentes}]
random.seed(0); amostra = random.sample(com_artigo, 100)
linhas = []
for q in amostra:
    dg, pg = gold(q); pg = {p for p in pg if p in existentes}; p = q["question_text"]
    d = idx.buscar(p, k=5, modo="denso"); f = idx.buscar(p, k=5, modo="denso", excluir_docs=dg)
    linhas.append({"numero": q["question_number"], "dentro_top1": d[0].score, "dentro_margem": d[0].score - d[1].score, "fora_top1": f[0].score, "fora_margem": f[0].score - f[1].score,
                   "gold_artigo_no_top5_dentro": any((t.doc, t.artigo) in pg for t in d), "fora_top1_doc": f[0].doc})
Din = np.array([l["dentro_top1"] for l in linhas]); Fo = np.array([l["fora_top1"] for l in linhas])


def auc(pos, neg):  # P(pontuacao dentro > pontuacao fora), empates = 1/2
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


rng = np.random.default_rng(0); bs = []
for _ in range(2000): bs.append(auc(rng.choice(Din, len(Din)), rng.choice(Fo, len(Fo))))
ts = np.linspace(min(Din.min(), Fo.min()) - .001, max(Din.max(), Fo.max()) + .001, 121)
curva = [{"limiar": round(float(t), 4), "recusa_fora_correta": round(float((Fo < t).mean()), 3), "recusa_dentro_indevida": round(float((Din < t).mean()), 3)} for t in ts]
# melhor limiar pela estatistica de Youden (recusa correta - recusa indevida)
melhor = max(curva, key=lambda c: c["recusa_fora_correta"] - c["recusa_dentro_indevida"])
no5 = np.array([l["gold_artigo_no_top5_dentro"] for l in linhas])
res = {"n": len(linhas), "auc_dentro_vs_fora": round(auc(Din, Fo), 3), "auc_ic95_bootstrap": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
       "top1_dentro": {"mediana": round(float(np.median(Din)), 4), "min": round(float(Din.min()), 4), "max": round(float(Din.max()), 4)},
       "top1_fora": {"mediana": round(float(np.median(Fo)), 4), "min": round(float(Fo.min()), 4), "max": round(float(Fo.max()), 4)},
       "dentro_top1_quando_gold_no_top5": round(float(np.median(Din[no5])), 4) if no5.any() else None, "dentro_top1_quando_gold_fora_do_top5": round(float(np.median(Din[~no5])), 4) if (~no5).any() else None,
       "n_gold_no_top5_dentro": int(no5.sum()), "melhor_limiar_youden": melhor, "curva": curva, "linhas": linhas,
       "comparacao_LLM_E17_E18": {"1.7b_recusa_dentro_fora": [0.51, 0.52], "0.6b": [0.52, 0.55], "4b": [0.04, 0.02]}}
json.dump(res, open(ROOT / "reports" / "E49_recusa_por_pontuacao.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print({k: v for k, v in res.items() if k not in ("curva", "linhas")})
