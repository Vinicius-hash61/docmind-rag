"""E51, contagens EXPLORATORIAS (definidas depois de ler as respostas).
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/extra_E51.py
"""
import json, pathlib, re

REL = pathlib.Path(__file__).resolve().parent.parent / "reports" / "E51"
R = [json.loads(l) for f in sorted((REL / "raw").glob("*.jsonl")) if not f.name.startswith("fumaca") for l in open(f, encoding="utf8")]


def so_lista(t):
    """Resposta feita apenas de marcas [n] e rotulos '(documento, art. X)', sem frase."""
    return not re.sub(r"\[\d+\]|\([^()]*\)|[\s.,;:\-*]|\be\b", "", t)


def repete(t):
    """Algum trecho de 8 palavras aparece 3 vezes ou mais."""
    p = re.findall(r"\w+", t.lower()); g = [" ".join(p[i:i + 8]) for i in range(len(p) - 7)]
    c = {}
    for x in g: c[x] = c.get(x, 0) + 1
    return max(c.values(), default=0) >= 3


def sim_nao(t):
    m = re.match(r"\W*(sim|n[ãa]o)\b", t.strip(), re.I)
    if not m or t.strip().upper().startswith("NÃO HÁ EVID"): return None
    return "sim" if m.group(1).lower() == "sim" else "nao"


out = {}
for k in sorted({(r["sistema"], r["condicao"]) for r in R}):
    S = [r for r in R if (r["sistema"], r["condicao"]) == k]
    resp = [r for r in S if not r["recusou"]]
    ref = [r for r in S if sim_nao(r["referencia"])]
    ambos = [r for r in ref if not r["recusou"] and sim_nao(r["texto"])]
    out["|".join(k)] = {"n": len(S), "respondidas": len(resp), "respondidas_so_lista_de_fontes": sum(so_lista(r["texto"]) for r in resp),
                        "com_repeticao": sum(repete(r["texto"]) for r in S), "recusa_junto_com_outro_texto": sum(r["recusou"] and len(r["texto"]) > 70 for r in S),
                        "referencia_comeca_sim_nao": len(ref), "modelo_tambem_comeca_sim_nao": len(ambos),
                        "mesma_palavra_inicial": sum(sim_nao(r["texto"]) == sim_nao(r["referencia"]) for r in ambos),
                        "referencia_sim_entre_ambos": sum(sim_nao(r["referencia"]) == "sim" for r in ambos),
                        "modelo_sim_entre_ambos": sum(sim_nao(r["texto"]) == "sim" for r in ambos)}
json.dump({"exploratorio": True, "contagens": out}, open(REL / "E51_extra.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
for k, v in out.items(): print(k, v)
