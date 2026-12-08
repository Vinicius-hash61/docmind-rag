"""E04: quantos pares (documento, artigo) do gabarito existem nos chunks?"""
import collections, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento, parse_gold
D = {d["filename"]: d["filedata"] for d in json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))}
Q = json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8"))
idx = collections.defaultdict(set)
for n, t in D.items():
    for c in chunk_documento(n, t):
        if c["artigo"]: idx[n].add(c["artigo"])
r = collections.Counter()
for q in Q:
    for l in q["all_formatted_references"].values():
        for ref in l:
            r["refs"] += 1; r["refs_arquivo_ausente"] += ref["file"] not in D
            for a in ref["artigos"]:
                for n in parse_gold(a["artigo"]):
                    r["pares_doc_artigo"] += 1
                    if n in idx.get(ref["file"], set()): r["pares_presentes"] += 1
                    elif ref["file"] not in idx: r["ausente_doc_sem_artigos"] += 1
                    else: r["ausente_artigo_nao_detectado"] += 1
r["perguntas"] = len(Q); r["perguntas_com_ref"] = sum(bool(q["all_formatted_references"]) for q in Q)
r["pct_presentes"] = round(100 * r["pares_presentes"] / r["pares_doc_artigo"], 1)
out = ROOT/"reports/E04_cobertura_gabarito.json"; json.dump(dict(r), open(out, "w"), indent=2); print(dict(r))
