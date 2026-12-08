"""E51, analise EXPLORATORIA (feita depois de ver que D recusou tudo): probabilidade da frase de recusa.
Mede, para cada contexto, P(primeiro token da recusa) no sistema D (LoRA), no treino (amostra), na validacao e no teste.
Uso (pasta docmind-rag): ../.venv/Scripts/python -X utf8 scripts/diag_E51_recusa.py
"""
import json, pathlib, random, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp_E51_lora_rag import BASE, CORTE, DADOS, REL, RECUSA, ROOT, SISTEMA, gold, montar_contexto, montar_prompt, pasta, recuperar, separar

torch.cuda.set_per_process_memory_fraction(0.85)
idx, existentes, teste, _, _ = separar()
tok = AutoTokenizer.from_pretrained(BASE)
ids_rec = tok(RECUSA + "<|im_end|>", add_special_tokens=False)["input_ids"]

casos = []  # (grupo, numero, prompt)
for nome, n in (("treino", 40), ("val", 60)):
    ex = [json.loads(l) for l in open(DADOS / f"rag_{nome}.jsonl", encoding="utf8")]
    if len(ex) > n: ex = random.Random(0).sample(ex, n)
    for e in ex:
        g = f"{nome}: " + ("positivo (inserido)" if e.get("inserido") else "positivo (busca)" if e["tipo"] == "positivo" else "negativo")
        casos.append((g, e["numero"], montar_prompt(tok, e["sistema"], e["usuario"])))
for q in teste:
    dg, pg = gold(q); pg &= existentes
    for c in ("dentro", "sem_doc", "sem_art"):
        tr = recuperar(idx, q["question_text"], c, dg, pg)
        g = "teste: " + c
        if c == "dentro": g += " com artigo" if any((t.doc, t.artigo) in pg for t in tr) else " sem artigo"
        casos.append((g, q["question_number"], montar_prompt(tok, SISTEMA, f"Trechos:\n\n{montar_contexto(tr, CORTE)}\n\nPergunta: {q['question_text']}")))

m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).cuda()
m = PeftModel.from_pretrained(m, pasta("rag", 0)).eval()


def medir(prompt):
    ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"]]).cuda()
    with torch.no_grad():
        lg = m(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    p = torch.softmax(lg, -1)
    top = int(p.argmax())
    outro = p.clone(); outro[ids_rec[0]] = 0
    return {"p": float(p[ids_rec[0]]), "greedy_recusa": top == ids_rec[0], "segundo_token": tok.decode([int(outro.argmax())]), "p_segundo": float(outro.max())}


linhas = []
t0 = time.time()
for i, (g, n, prompt) in enumerate(casos):
    com = medir(prompt)
    linhas.append({"grupo": g, "numero": n, "lora": com})
    if i % 25 == 24: print(i + 1, "de", len(casos), round(time.time() - t0), "s", flush=True)


def auc(pos, neg):
    """P(contexto sem evidencia recebe P(recusa) maior que contexto com evidencia)."""
    a, b = np.array(neg)[:, None], np.array(pos)[None, :]
    return round(float((a > b).mean() + 0.5 * (a == b).mean()), 3) if len(pos) and len(neg) else None


grupos = {}
for g in sorted({l["grupo"] for l in linhas}):
    S = [l for l in linhas if l["grupo"] == g]
    grupos[g] = {"n": len(S)}
    for k in ("lora",):
        v = np.array([l[k]["p"] for l in S])
        grupos[g][k] = {"p_mediana": float(np.median(v)), "p_q10": float(np.quantile(v, .1)), "p_q90": float(np.quantile(v, .9)), "greedy_recusa": sum(l[k]["greedy_recusa"] for l in S)}


def pega(prefixos, k):
    return [l[k]["p"] for l in linhas if l["grupo"].startswith(prefixos)]


aucs = {}
for k in ("lora",):
    aucs[k] = {"treino": auc(pega("treino: positivo", k), pega("treino: negativo", k)), "val": auc(pega("val: positivo", k), pega("val: negativo", k)),
               "teste: com artigo x sem_doc": auc(pega("teste: dentro com artigo", k), pega("teste: sem_doc", k)),
               "teste: com artigo x sem_art": auc(pega("teste: dentro com artigo", k), pega("teste: sem_art", k))}
json.dump({"exploratorio": True, "token_medido": tok.decode([ids_rec[0]]), "grupos": grupos, "auc": aucs, "casos": linhas},
          open(REL / "E51_diag_recusa.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)

ordem = list(grupos)
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([[l["lora"]["p"] for l in linhas if l["grupo"] == g] for g in ordem], vert=False)
ax.set_yticks(range(1, len(ordem) + 1), [f"{g} (n={grupos[g]['n']})" for g in ordem], fontsize=8)
ax.set_xlabel("P(primeiro token da recusa), sistema D"); ax.set_xlim(-0.02, 1.02)
fig.suptitle("E51 (exploratório) – quanto o modelo aposta na recusa antes de escrever"); fig.tight_layout()
fig.savefig(ROOT / "reports" / "figs" / "F32_E51_prob_recusa.png", dpi=150)
print(json.dumps({"grupos": grupos, "auc": aucs}, indent=1, ensure_ascii=False))
