"""E51: metricas, intervalos, comparacao pareada, tabelas, figuras e planilha cega. Escrito antes de ver as respostas.
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/analisar_E51.py
"""
import collections, csv, json, pathlib, random, re, unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parent.parent
REL = ROOT / "reports" / "E51"; TAB = ROOT / "reports" / "tabelas"; FIG = ROOT / "reports" / "figs"
rng = np.random.default_rng(0)

R = {}  # (sistema, condicao) -> {numero: registro}
for f in sorted((REL / "raw").glob("*.jsonl")):
    if f.name.startswith("fumaca"): continue
    for l in open(f, encoding="utf8"):
        r = json.loads(l); R.setdefault((r["sistema"], r["condicao"]), {})[r["numero"]] = r
assert R, "sem respostas em reports/E51/raw"


def norm(s): return re.findall(r"\w+", unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode())


def f1(a, b):
    A, B = norm(a), norm(b)
    c = sum((collections.Counter(A) & collections.Counter(B)).values())
    return 0.0 if not c else 2 * c / (len(A) + len(B))


def ic(v):
    """Media, contagem e intervalo de 95% (bootstrap sobre perguntas)."""
    v = np.asarray(v, float)
    if not len(v): return {"n": 0}
    b = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
    return {"media": round(float(v.mean()), 3), "soma": round(float(v.sum()), 2), "n": len(v), "ic95": [round(float(np.quantile(b, q)), 3) for q in (0.025, 0.975)]}


from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")


def similaridade(regs):
    if not regs: return []
    a = emb.encode(["passage: " + r["referencia"] for r in regs], normalize_embeddings=True)
    b = emb.encode(["passage: " + r["texto"] for r in regs], normalize_embeddings=True)
    return (a * b).sum(1)


def artigos_citados(t): return {int(x) for x in re.findall(r"\bart(?:igo|\.)?\s*(\d{1,4})", t, re.I)}


res = {}
for (sis, cond), d in sorted(R.items()):
    regs = list(d.values()); resp = [r for r in regs if not r["recusou"]]
    m = {"n": len(regs), "recusa": ic([r["recusou"] for r in regs]), "cortadas_em_400_tokens": ic([r["cortada"] for r in regs]),
         "f1_palavras_respondidas": ic([f1(r["referencia"], r["texto"]) for r in resp]), "similaridade_e5_respondidas": ic(similaridade(resp))}
    if cond != "fechado":
        com = [r for r in regs if r["gold_no_contexto_artigo"]]; sem = [r for r in regs if not r["gold_no_contexto_artigo"]]
        m.update(recusa_com_artigo_no_contexto=ic([r["recusou"] for r in com]), recusa_sem_artigo_no_contexto=ic([r["recusou"] for r in sem]),
                 com_citacao_valida_respondidas=ic([bool(r["citacoes"]) and not r["citacoes_invalidas"] for r in resp]),
                 citou_artigo_do_gabarito_respondidas=ic([r["citou_gold_artigo"] for r in resp]),
                 acertou_decisao=ic([r["recusou"] != r["gold_no_contexto_artigo"] for r in regs]))
    else:
        cit = [(artigos_citados(r["texto"]), {a for _, a in r["gold"]}) for r in resp]
        com = [(c, g) for c, g in cit if c]
        m.update(menciona_artigo=ic([bool(c) for c, _ in cit]), fracao_artigos_mencionados_no_gabarito=ic([len(c & g) / len(c) for c, g in com]))
    res[f"{sis}|{cond}"] = m

# comparacoes pareadas (mesmas perguntas)
pares = {}


def pareado(nome, a, b, campo):
    if a not in R or b not in R: return
    ns = sorted(set(R[a]) & set(R[b]))
    x = np.array([campo(R[a][n]) for n in ns], float); y = np.array([campo(R[b][n]) for n in ns], float)
    d = y - x; bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    mais, menos = int((d > 0).sum()), int((d < 0).sum())
    pares[nome] = {"a": "|".join(a), "b": "|".join(b), "n": len(ns), "media_a": round(float(x.mean()), 3), "media_b": round(float(y.mean()), 3),
                   "diferenca_b_menos_a": round(float(d.mean()), 3), "ic95": [round(float(np.quantile(bs, q)), 3) for q in (0.025, 0.975)],
                   "discordantes": [mais, menos], "p_mcnemar_exato": float(binomtest(mais, mais + menos, 0.5).pvalue) if mais + menos else 1.0}


sementes = sorted({s for s, c in R if s.startswith("lora_rag_s")})
for s in sementes:
    for c in ("dentro", "sem_doc", "sem_art"):
        pareado(f"recusa {c}: base_rag x {s}", ("base_rag", c), (s, c), lambda r: r["recusou"])
        pareado(f"decisao certa {c}: base_rag x {s}", ("base_rag", c), (s, c), lambda r: r["recusou"] != r["gold_no_contexto_artigo"])
    pareado(f"atalho {s}: recusa sem_art x sem_doc", (s, "sem_art"), (s, "sem_doc"), lambda r: r["recusou"])
pareado("f1 (recusa conta como esta): base_fechado x lora_fechado_s0", ("base_fechado", "fechado"), ("lora_fechado_s0", "fechado"), lambda r: f1(r["referencia"], r["texto"]))

# sensibilidade: sem as perguntas de teste quase duplicadas no treino
q = json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")); por = {x["question_number"]: x["question_text"] for x in q}
teste = json.load(open(REL / "E51_dados.json", encoding="utf8"))["numeros_teste"]
treino = [json.loads(l)["numero"] for l in open(ROOT / "data/lora_e51/fechado_treino.jsonl", encoding="utf8")]
ET = emb.encode(["query: " + por[n] for n in teste], normalize_embeddings=True); Er = emb.encode(["query: " + por[n] for n in treino], normalize_embeddings=True)
smax = (ET @ Er.T).max(1); dup = [n for n, s in zip(teste, smax) if s > 0.97]
sens = {"quase_duplicadas": dup, "recusa_sem_elas": {f"{s}|{c}": ic([r["recusou"] for n, r in d.items() if n not in dup]) for (s, c), d in sorted(R.items())}}

json.dump({"resultados": res, "pareadas": pares, "sensibilidade": sens}, open(REL / "E51_resultados.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

# tabela
TAB.mkdir(exist_ok=True)


def fmt(m, k):
    v = m.get(k)
    return "–" if not v or not v.get("n") else f"{100 * v['media']:.0f}% ({v['soma']:.0f}/{v['n']}) [{100 * v['ic95'][0]:.0f}–{100 * v['ic95'][1]:.0f}]"


def num(m, k):
    v = m.get(k)
    return "–" if not v or not v.get("n") else f"{v['media']:.3f} (n={v['n']})"


linhas = [["Sistema", "Condição", "Recusa [IC95]", "Recusa com artigo no contexto", "Recusa sem artigo no contexto", "Citou artigo do gabarito (respondidas)", "F1 palavras (respondidas)", "Cortadas"]]
for k, m in res.items():
    s, c = k.split("|")
    linhas.append([s, c, fmt(m, "recusa"), fmt(m, "recusa_com_artigo_no_contexto"), fmt(m, "recusa_sem_artigo_no_contexto"), fmt(m, "citou_artigo_do_gabarito_respondidas"), num(m, "f1_palavras_respondidas"), fmt(m, "cortadas_em_400_tokens")])
with open(TAB / "E51_lora_x_rag.csv", "w", newline="", encoding="utf-8-sig") as f: csv.writer(f, delimiter=";").writerows(linhas)
with open(TAB / "E51_lora_x_rag.md", "w", encoding="utf8") as f:
    f.write("**Tabela E51 – LoRA × RAG no BR-TaxQA-R.**\n\n")
    f.write("\n".join(["| " + " | ".join(l) + " |" for l in [linhas[0], ["---"] * len(linhas[0])] + linhas[1:]]) + "\n")

# figura F30: recusa por condicao
conds = ["dentro", "sem_doc", "sem_art"]; sistemas = [s for s in ["base_rag"] + sementes if (s, "dentro") in R]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for eixo, chave, titulo in ((ax[0], "recusa", "Todas as perguntas (n=100)"), (ax[1], None, "Índice completo, separado por presença do artigo")):
    grupos = conds if chave else ["recusa_com_artigo_no_contexto", "recusa_sem_artigo_no_contexto"]
    larg = 0.8 / len(sistemas)
    for i, s in enumerate(sistemas):
        vs = [res[f"{s}|{g}"][chave] if chave else res[f"{s}|dentro"][g] for g in grupos]
        h = [100 * v.get("media", 0) for v in vs]
        erro = [[100 * (v["media"] - v["ic95"][0]) for v in vs], [100 * (v["ic95"][1] - v["media"]) for v in vs]]
        eixo.bar(np.arange(len(grupos)) + i * larg - 0.4 + larg / 2, h, larg, yerr=erro, capsize=3, label=s)
    eixo.set_xticks(range(len(grupos)), ["índice completo", "sem o documento", "sem o artigo"] if chave else ["artigo no contexto\n(ideal: baixo)", "artigo ausente\n(ideal: alto)"])
    eixo.set_title(titulo, fontsize=10)
ax[0].set_ylabel("% de recusa (IC 95%)"); ax[0].legend(fontsize=8)
fig.suptitle("E51 – Recusa: Qwen3-0,6B com busca, sem e com LoRA (BR-TaxQA-R)"); fig.tight_layout(); fig.savefig(FIG / "F30_E51_recusa.png", dpi=150); plt.close(fig)

# figura F31: curvas de treino
fig, ax = plt.subplots(figsize=(8, 4))
for f in sorted(REL.glob("E51_treino_*.json")):
    t = json.load(open(f)); ax.plot([p["passo"] for p in t["curva"]], [p["loss"] for p in t["curva"]], label=f.stem.replace("E51_treino_", ""))
ax.set_xlabel("passo"); ax.set_ylabel("perda de treino"); ax.set_title("E51 – Treino do LoRA (321 perguntas)"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "F31_E51_treino.png", dpi=150); plt.close(fig)

# planilha cega para avaliacao humana: 25 perguntas x 4 sistemas, ordem embaralhada por pergunta
alvos = [("base_fechado", "fechado"), ("lora_fechado_s0", "fechado"), ("base_rag", "dentro"), ("lora_rag_s0", "dentro")]
csv_cego = REL / "E51_avaliacao_humana_cega.csv"
if all(a in R for a in alvos) and not csv_cego.exists():  # nunca sobrescreve notas ja preenchidas
    rr = random.Random(1); chave = []
    with open(csv_cego, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";"); w.writerow(["item", "numero", "pergunta", "resposta_referencia_RFB", "resposta_do_modelo", "NOTA_0_errada_1_parcial_2_correta", "comentario"])
        i = 0
        for n in rr.sample(sorted(teste), 25):
            for a in rr.sample(alvos, 4):
                i += 1; r = R[a][n]; w.writerow([i, n, r["pergunta"], r["referencia"][:2000], r["texto"], "", ""]); chave.append([i, a[0]])
    with open(REL / "E51_avaliacao_humana_CHAVE_nao_abrir.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows([["item", "sistema"]] + chave)

print((TAB / "E51_lora_x_rag.md").read_text(encoding="utf8"))
for k, v in pares.items(): print(k, v["media_a"], "->", v["media_b"], v["ic95"], "p=%.4f" % v["p_mcnemar_exato"])
print("quase duplicadas:", dup)
