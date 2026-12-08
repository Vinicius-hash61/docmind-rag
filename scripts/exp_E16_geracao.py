"""E16/E17/E18: avaliacao da geracao com citacao (P1).

Tres bracos, mesma amostra fixa de perguntas reais do BR-TaxQA-R (seed=0):
  rag      : busca hibrida top-k -> LLM com trechos numerados (E16)
  sem_rag  : mesma pergunta, LLM sem trechos (E16, controle)
  fora     : busca com os documentos do gabarito REMOVIDOS do indice -> o certo e recusar (E17)
Modelo via --modelo (E18). Retomavel: respostas gravadas em reports/raw/*.jsonl.
Metricas automaticas sao PROXIES; a amostra para avaliacao humana vai em CSV separado.
"""
import argparse, csv, json, pathlib, random, re, sys, time, unicodedata
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import parse_gold
from docmind.generate import OLLAMA, RECUSA, responder
from docmind.search import Indice
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--modelo", default="qwen3:1.7b"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--bracos", default="rag,sem_rag,fora")
a = ap.parse_args()
tag = a.modelo.replace(":", "_").replace(".", "")
RAW = ROOT/"reports/raw"; RAW.mkdir(parents=True, exist_ok=True)

Q = [q for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
def gold(q):
    dg, pg = set(), set()
    for l in q["all_formatted_references"].values():
        for r in l:
            dg.add(r["file"]); pg |= {(r["file"], n) for x in r["artigos"] for n in parse_gold(x["artigo"])}
    return dg, pg
idx = Indice()
existentes = {(c["doc"], c["artigo"]) for c in idx.chunks if c["artigo"] is not None}
com_artigo = [q for q in Q if {p for p in gold(q)[1] if p in existentes}]
random.seed(0); amostra = random.sample(com_artigo, a.n)

def sem_rag(pergunta):
    corpo = {"model": a.modelo, "stream": False, "think": False, "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 400},
             "messages": [{"role": "system", "content": "Você responde perguntas sobre imposto de renda de pessoa física no Brasil. Seja objetivo."},
                          {"role": "user", "content": pergunta}]}
    r = json.load(urllib.request.urlopen(urllib.request.Request(OLLAMA, json.dumps(corpo).encode(), {"Content-Type": "application/json"}), timeout=300))
    return r["message"]["content"].strip(), r.get("eval_count", 0)

done = {}
for braco in a.bracos.split(","):
    f = RAW/f"E16_{tag}_{braco}.jsonl"; feitos = {json.loads(l)["numero"] for l in open(f, encoding="utf8")} if f.exists() else set()
    t0 = time.time()
    with open(f, "a", encoding="utf8") as out:
        for q in amostra:
            if q["question_number"] in feitos: continue
            dg, pg = gold(q); pg = {p for p in pg if p in existentes}; p = q["question_text"]
            if braco == "sem_rag":
                txt, ntok = sem_rag(p); rec = {"texto": txt, "recusou": False, "tokens": ntok}
            else:
                tr = idx.buscar(p, k=a.k, excluir_docs=dg if braco == "fora" else None)
                r = responder(p, tr, modelo=a.modelo)
                rec = {"texto": r.texto, "recusou": r.recusou, "citacoes": r.citacoes, "citacoes_invalidas": r.citacoes_invalidas,
                       "gold_no_contexto_artigo": any((t.doc, t.artigo) in pg for t in tr), "gold_no_contexto_doc": any(t.doc in dg for t in tr),
                       "citou_gold_artigo": any((tr[c-1].doc, tr[c-1].artigo) in pg for c in r.citacoes),
                       "citou_gold_doc": any(tr[c-1].doc in dg for c in r.citacoes),
                       "fontes": [[t.doc, t.artigo] for t in tr], "tokens": r.bruto.get("eval_count")}
            rec.update({"numero": q["question_number"], "pergunta": p, "referencia": " ".join(q["answer_cleaned"]) if isinstance(q["answer_cleaned"], list) else str(q["answer_cleaned"])})
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    print(f"[{a.modelo}] braco {braco} ok em {time.time()-t0:.0f}s")

# ---------------- metricas ----------------
def norm(s): return re.findall(r"\w+", unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode())
def f1(a_, b_):
    A, B = norm(a_), norm(b_)
    if not A or not B: return 0.0
    from collections import Counter
    c = sum((Counter(A) & Counter(B)).values());
    return 0.0 if c == 0 else 2 * (c / len(A)) * (c / len(B)) / ((c / len(A)) + (c / len(B)))
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("intfloat/multilingual-e5-small")
def sim(g, r): v = emb.encode(["passage: " + g, "passage: " + r], normalize_embeddings=True); return float(v[0] @ v[1])
L = lambda b: [json.loads(l) for l in open(RAW/f"E16_{tag}_{b}.jsonl", encoding="utf8")]
res = {"modelo": a.modelo, "n": a.n, "k": a.k}
m = lambda x: round(float(np.mean(x)), 3) if len(x) else None
if (RAW/f"E16_{tag}_rag.jsonl").exists():
    R = L("rag"); resp = [r for r in R if not r["recusou"]]
    res["rag"] = {"n": len(R), "taxa_recusa": m([r["recusou"] for r in R]), "gold_no_contexto_artigo": m([r["gold_no_contexto_artigo"] for r in R]), "gold_no_contexto_doc": m([r["gold_no_contexto_doc"] for r in R]),
        "respondidas": len(resp), "com_citacao_valida": m([bool(r["citacoes"]) and not r["citacoes_invalidas"] for r in resp]), "citou_gold_artigo": m([r["citou_gold_artigo"] for r in resp]), "citou_gold_doc": m([r["citou_gold_doc"] for r in resp]),
        "similaridade_ref_embedding": m([sim(r["referencia"], r["texto"]) for r in resp]), "f1_palavras_ref": m([f1(r["referencia"], r["texto"]) for r in resp]),
        "recusa_quando_gold_no_contexto": m([r["recusou"] for r in R if r["gold_no_contexto_artigo"]]), "recusa_quando_gold_ausente": m([r["recusou"] for r in R if not r["gold_no_contexto_artigo"]])}
if (RAW/f"E16_{tag}_sem_rag.jsonl").exists():
    S = L("sem_rag"); res["sem_rag"] = {"n": len(S), "similaridade_ref_embedding": m([sim(r["referencia"], r["texto"]) for r in S]), "f1_palavras_ref": m([f1(r["referencia"], r["texto"]) for r in S]),
        "cita_artigo_ou_lei_na_resposta": m([bool(re.search(r"\b(art\.?|artigo|lei n)", r["texto"], re.I)) for r in S])}
if (RAW/f"E16_{tag}_fora.jsonl").exists():
    F = L("fora"); res["fora_do_corpus"] = {"n": len(F), "taxa_recusa": m([r["recusou"] for r in F]), "respondeu_com_citacao": m([(not r["recusou"]) and bool(r["citacoes"]) for r in F]),
        "citou_doc_removido_ou_gold": m([r["citou_gold_doc"] for r in F])}
json.dump(res, open(ROOT/f"reports/E16_E17_{tag}.json", "w"), indent=2, ensure_ascii=False); print(json.dumps(res, ensure_ascii=False, indent=1))
# planilha para avaliacao humana (50 respostas do braco rag)
if a.bracos.startswith("rag") and (RAW/f"E16_{tag}_rag.jsonl").exists():
    R = L("rag"); random.seed(1); S50 = random.sample(R, min(50, len(R)))
    with open(ROOT/f"reports/E16_{tag}_avaliacao_manual.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(["numero", "pergunta", "resposta_modelo", "resposta_referencia_RFB", "fontes_recuperadas", "NOTA_0_errada_1_parcial_2_correta", "CITACAO_OK_0_1", "comentario"])
        for r in S50: w.writerow([r["numero"], r["pergunta"], r["texto"], r["referencia"][:1500], " | ".join(f"[{i+1}] {d.removesuffix('.txt')} art.{ar}" for i, (d, ar) in enumerate(r["fontes"])), "", "", ""])
