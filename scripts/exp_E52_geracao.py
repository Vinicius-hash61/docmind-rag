"""E52: refaz E16-E18 com os furos corrigidos (protocolo em docs/18_PROTOCOLO_CORRECOES.md).
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/exp_E52_geracao.py gerar --modelo qwen3:1.7b --n 100
                         ../.venv/Scripts/python -X utf8 scripts/exp_E52_geracao.py analisar
Retomavel: uma linha por resposta em reports/E52/raw/. As 100 perguntas do E16 vem primeiro.
"""
import argparse, collections, csv, json, pathlib, random, re, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import parse_gold
from docmind.generate import OLLAMA, RECUSA, SISTEMA, montar_contexto

REL = ROOT / "reports" / "E52"
FRASE = re.compile(r"\[?\s*\**\s*N[ÃA]O H[ÁA] EVID[ÊE]NCIA SUFICIENTE NOS DOCUMENTOS\.?\**\s*\]?", re.I)


def tipo_saida(t):
    resto = FRASE.sub(" ", t)
    if "NÃO HÁ EVIDÊNCIA" in t.upper().replace("NAO HA EVIDENCIA", "NÃO HÁ EVIDÊNCIA"):
        return "so_recusa" if len(re.findall(r"\w+", resto)) <= 3 else "mistura"
    if not re.sub(r"\[\d+\]|\([^()]*\)|[\s.,;:\-*]|\be\b", "", t): return "so_fontes" if t.strip() else "vazia"
    return "resposta"


def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            dg.add(r["file"]); pg |= {(r["file"], n) for x in r["artigos"] for n in parse_gold(x["artigo"])}
    return dg, pg


def preparar():
    from docmind.search import Indice
    idx = Indice()
    por_art = collections.defaultdict(lambda: collections.defaultdict(set))  # artigo -> doc -> 5-gramas
    for c in idx.chunks:
        if c["artigo"] is None: continue
        p = re.findall(r"\w+", c["texto"].lower())
        por_art[c["artigo"]][c["doc"]] |= {tuple(p[i:i + 5]) for i in range(max(1, len(p) - 4))}
    existentes = {(c["doc"], c["artigo"]) for c in idx.chunks if c["artigo"] is not None}

    def duplicados(dg, pg):
        out = set()
        for d, a in pg:
            base = por_art[a][d]
            for outro, g in por_art[a].items():
                if outro not in dg and base and len(base & g) / len(base | g) >= 0.8: out.add(outro)
        return out

    Q = [q for q in json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
    com_art = [q for q in Q if gold(q)[1] & existentes]
    random.seed(0); primeiras = random.sample(com_art, 100)  # mesma amostra do E16
    ja = {q["question_number"] for q in primeiras}
    return idx, existentes, duplicados, primeiras + [q for q in com_art if q["question_number"] not in ja]


def gerar(modelo, n):
    idx, existentes, duplicados, todas = preparar()
    tag = modelo.replace(":", "_").replace(".", "")
    for q_i, q in enumerate(todas[:n]):
        dg, pg = gold(q); pg &= existentes; p = q["question_text"]; extra = duplicados(dg, pg)
        for braco in ("rag", "fora"):
            arq = REL / "raw" / f"{tag}_{braco}.jsonl"; arq.parent.mkdir(parents=True, exist_ok=True)
            if arq.exists() and any(json.loads(l)["numero"] == q["question_number"] for l in open(arq, encoding="utf8")): continue
            tr = idx.buscar(p, k=5, excluir_docs=(dg | extra) if braco == "fora" else None)
            corpo = {"model": modelo, "stream": False, "think": False, "keep_alive": "10m",
                     "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 600},
                     "messages": [{"role": "system", "content": SISTEMA}, {"role": "user", "content": f"Trechos:\n\n{montar_contexto(tr)}\n\nPergunta: {p}"}]}
            for tentativa in range(3):
                try:
                    r = json.load(urllib.request.urlopen(urllib.request.Request(OLLAMA, json.dumps(corpo).encode(), {"Content-Type": "application/json"}), timeout=600)); break
                except Exception as e:
                    print("erro", q["question_number"], braco, e, flush=True)
                    if tentativa == 2: raise
                    time.sleep(20)
            t = r["message"]["content"].strip(); cit = sorted({int(x) for x in re.findall(r"\[(\d+)\]", t) if 1 <= int(x) <= len(tr)})
            rec = {"numero": q["question_number"], "ordem": q_i, "pergunta": p, "texto": t, "tipo": tipo_saida(t), "citacoes": cit,
                   "artigo_no_contexto": any((x.doc, x.artigo) in pg for x in tr), "citou_artigo_gabarito": any((tr[c - 1].doc, tr[c - 1].artigo) in pg for c in cit),
                   "docs_duplicados_excluidos": sorted(extra) if braco == "fora" else [], "fontes": [[x.doc, x.artigo] for x in tr],
                   "tokens_entrada": r.get("prompt_eval_count"), "tokens_saida": r.get("eval_count"), "fim": r.get("done_reason"),
                   "raciocinio_separado": len(r["message"].get("thinking", "") or "")}
            with open(arq, "a", encoding="utf8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if q_i % 10 == 9: print(f"{modelo}: {q_i + 1}/{n}", flush=True)
    print(f"{modelo} ok ate {n}", flush=True)


def analisar():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import binomtest
    rng = np.random.default_rng(0); res = {}; tipos = ["so_recusa", "mistura", "so_fontes", "resposta", "vazia"]

    def ic(v):
        v = np.asarray(v, float); b = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
        return [round(float(100 * v.mean()), 1), round(float(100 * np.quantile(b, .025)), 1), round(float(100 * np.quantile(b, .975)), 1)]

    for arq in sorted((REL / "raw").glob("*_rag.jsonl")):
        tag = arq.name[:-len("_rag.jsonl")]
        A = {b: {r["numero"]: r for r in map(json.loads, open(REL / "raw" / f"{tag}_{b}.jsonl", encoding="utf8"))} for b in ("rag", "fora") if (REL / "raw" / f"{tag}_{b}.jsonl").exists()}
        if len(A) < 2: continue
        ns = sorted(set(A["rag"]) & set(A["fora"])); d = {"n_pares": len(ns)}
        for b in A:
            L = [A[b][n] for n in ns]; resp = [r for r in L if r["tipo"] == "resposta"]
            d[b] = {**{t: ic([r["tipo"] == t for r in L]) for t in tipos}, "contagem": dict(collections.Counter(r["tipo"] for r in L)),
                    "cortadas": sum(r["fim"] == "length" for r in L), "citou_artigo_gabarito_entre_respostas": f"{sum(r['citou_artigo_gabarito'] for r in resp)}/{len(resp)}"}
        for nome, g in (("com_artigo", True), ("sem_artigo", False)):
            S = [A["rag"][n] for n in ns if A["rag"][n]["artigo_no_contexto"] == g]
            d[f"rag_{nome}"] = {"n": len(S), "contagem": dict(collections.Counter(r["tipo"] for r in S)), "so_recusa": ic([r["tipo"] == "so_recusa" for r in S])}
        x = np.array([A["rag"][n]["tipo"] == "so_recusa" for n in ns]); y = np.array([A["fora"][n]["tipo"] == "so_recusa" for n in ns])
        mais, menos = int((y & ~x).sum()), int((x & ~y).sum())
        d["principal_so_recusa_fora_menos_rag"] = {"pontos_ic": ic(y.astype(float) - x.astype(float)), "passou_a_recusar": mais, "deixou_de_recusar": menos,
                                                   "p_mcnemar": float(binomtest(mais, mais + menos).pvalue) if mais + menos else 1.0, "limite_corrigido": 0.0167}
        d["fora_com_artigo_do_gabarito"] = sum(A["fora"][n]["artigo_no_contexto"] for n in ns)
        res[tag] = d
    assert res, "sem pares"
    json.dump(res, open(REL / "E52_resultados.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
    linhas = [["Modelo", "n", "Condição"] + tipos]
    for tag, d in res.items():
        for b, nome in (("rag", "com fonte"), ("fora", "sem fonte")):
            linhas.append([tag, d["n_pares"], nome] + [f"{d[b][t][0]:.1f}% [{d[b][t][1]:.0f}–{d[b][t][2]:.0f}]" for t in tipos])
    TAB = ROOT / "reports" / "tabelas"
    with open(TAB / "E52_tipos_de_saida.csv", "w", newline="", encoding="utf-8-sig") as f: csv.writer(f, delimiter=";").writerows(linhas)
    with open(TAB / "E52_tipos_de_saida.md", "w", encoding="utf8") as f:
        f.write("**Tabela E52 – Tipo de saída com e sem a fonte.**\n\n" + "\n".join("| " + " | ".join(map(str, l)) + " |" for l in [linhas[0], ["---"] * len(linhas[0])] + linhas[1:]) + "\n")
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.9 * len(res))); rotulos = []; base = []
    dados = [(f"{tag} · {nome} (n={d['n_pares']})", d[b]) for tag, d in res.items() for b, nome in (("rag", "com fonte"), ("fora", "sem fonte"))]
    esq = np.zeros(len(dados))
    for t, cor in zip(tipos, ["#3b5bdb", "#f08c00", "#ae3ec9", "#2b8a3e", "#adb5bd"]):
        v = np.array([x[1][t][0] for x in dados]); ax.barh(range(len(dados)), v, left=esq, color=cor, label=t); esq += v
    ax.set_yticks(range(len(dados)), [x[0] for x in dados], fontsize=8); ax.invert_yaxis(); ax.set_xlabel("% das perguntas"); ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "figs" / "F33_E52_tipos_de_saida.png", dpi=150)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gerar", "analisar"]); ap.add_argument("--modelo", default="qwen3:1.7b"); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    gerar(a.modelo, a.n) if a.cmd == "gerar" else analisar()
