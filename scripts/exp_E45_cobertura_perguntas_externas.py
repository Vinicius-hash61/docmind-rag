"""E45: para cada pergunta de uma lista externa (gerada por ChatGPT, nao do dataset), qual a pergunta mais parecida entre as 715 do BR-TaxQA-R?
Similaridade de cosseno (multilingual-e5-small, prefixo "query: " nos dois lados). Mostra quais perguntas externas tem uma equivalente com resposta oficial
(candidatas a gabarito) e quais nao tem (nao ha o que corrigir automaticamente).
Saida: reports/E45_cobertura_perguntas_externas.json"""
import json, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer
ROOT = pathlib.Path(__file__).resolve().parent.parent
ext = [l.rstrip("\n").split("|", 1) for l in open(ROOT / "data/externas/perguntas_lista_chatgpt.txt", encoding="utf8") if l.strip()]
qs = json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8"))
m = SentenceTransformer("intfloat/multilingual-e5-small")
E = m.encode(["query: " + t for _, t in ext], normalize_embeddings=True)
D = m.encode(["query: " + q["question_summary"] for q in qs], normalize_embeddings=True)
S = E @ D.T; best = S.argmax(1); sim = S.max(1)
linhas = [{"id": i, "pergunta": t, "sim": round(float(sim[k]), 3), "mais_parecida_numero": qs[best[k]]["question_number"], "mais_parecida": qs[best[k]]["question_summary"]} for k, (i, t) in enumerate(ext)]
faixas = {"alta >=0.90": int((sim >= .90).sum()), "media 0.85-0.90": int(((sim >= .85) & (sim < .90)).sum()), "baixa <0.85": int((sim < .85).sum())}
json.dump({"n": len(ext), "faixas": faixas, "mediana": round(float(np.median(sim)), 3), "linhas": linhas}, open(ROOT / "reports/E45_cobertura_perguntas_externas.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(len(ext), faixas, "mediana", round(float(np.median(sim)), 3))
for l in sorted(linhas, key=lambda x: x["sim"])[:8]: print("BAIXA", l["id"], l["sim"], l["pergunta"][:70], "|", l["mais_parecida"][:70])
for l in sorted(linhas, key=lambda x: -x["sim"])[:6]: print("ALTA", l["id"], l["sim"], l["pergunta"][:70], "|", l["mais_parecida"][:70])
