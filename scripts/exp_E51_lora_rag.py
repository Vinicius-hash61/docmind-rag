"""E51: LoRA x RAG no BR-TaxQA-R (protocolo em docs/15_E51_PROTOCOLO.md).
Uso: python scripts/exp_E51_lora_rag.py dados
     python scripts/exp_E51_lora_rag.py treinar --tipo fechado|rag [--seed 0] [--epocas: rag=2, fechado=3] [--limite N]
     python scripts/exp_E51_lora_rag.py gerar --sistema base_fechado|lora_fechado|base_rag|lora_rag [--seed 0] [--limite N]
Retomavel: o treino salva o estado a cada 50 passos; a geracao grava uma linha por resposta.
"""
import argparse, json, pathlib, random, re, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import parse_gold
from docmind.generate import RECUSA, SISTEMA, montar_contexto

BASE = "Qwen/Qwen3-0.6B"
DADOS = ROOT / "data" / "lora_e51"
REL = ROOT / "reports" / "E51"
K = 5
CORTE = 1000  # caracteres por trecho (1500 nao cabia nos 6 GB da GPU); igual no treino e no teste
SIS_FECHADO = "Você responde perguntas sobre imposto de renda de pessoa física no Brasil. Seja objetivo."


def perguntas():
    return json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8"))


def gold(q):
    dg, pg = set(), set()
    for lista in (q["all_formatted_references"] or {}).values():
        for r in lista:
            dg.add(r["file"]); pg |= {(r["file"], n) for x in r["artigos"] for n in parse_gold(x["artigo"])}
    return dg, pg


def texto_resposta(q):
    a = q["answer_cleaned"]
    return " ".join(x.strip() for x in a if x.strip()) if isinstance(a, list) else str(a).strip()


def cortar(tok, texto, maximo):
    """Corta em fim de frase para caber em `maximo` tokens."""
    ids = tok(texto, add_special_tokens=False)["input_ids"]
    if len(ids) <= maximo: return texto
    t = tok.decode(ids[:maximo]); p = max(t.rfind(". "), t.rfind("; "))
    return t[:p + 1] if p > len(t) // 3 else t


def recuperar(idx, pergunta, condicao, dg, pg):
    if condicao == "dentro": return idx.buscar(pergunta, k=K)
    if condicao == "sem_doc": return idx.buscar(pergunta, k=K, excluir_docs=dg)
    return [t for t in idx.buscar(pergunta, k=80) if (t.doc, t.artigo) not in pg][:K]  # sem_art


def separar():
    """Mesma amostra de teste do E16 (seed 0); tira do treino as perguntas ligadas ou de resumo igual."""
    from docmind.search import Indice
    idx = Indice()
    existentes = {(c["doc"], c["artigo"]) for c in idx.chunks if c["artigo"] is not None}
    todas = perguntas()
    com_ref = [q for q in todas if q["all_formatted_references"]]
    com_art = [q for q in com_ref if gold(q)[1] & existentes]
    random.seed(0); teste = random.sample(com_art, 100)
    nt = {q["question_number"] for q in teste}
    ligadas = {n for q in teste for n in (q["linked_questions"] or [])} | {q["question_number"] for q in todas if set(q["linked_questions"] or []) & nt}
    resumos = {q["question_summary"].strip().lower() for q in teste}
    resto = [q for q in com_art if q["question_number"] not in nt | ligadas and q["question_summary"].strip().lower() not in resumos]
    info = {"total": len(todas), "com_referencia": len(com_ref), "com_artigo_presente": len(com_art), "teste": len(teste),
            "excluidas_por_ligacao_ou_resumo": len(com_art) - len(teste) - len(resto), "disponiveis_treino": len(resto)}
    return idx, existentes, teste, resto, info


def dados():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    idx, existentes, teste, resto, info = separar()
    rng = random.Random(0); rng.shuffle(resto)
    val, treino = resto[:30], resto[30:]
    DADOS.mkdir(parents=True, exist_ok=True)

    def exemplos(lista, nome):
        fech, rag = [], []
        for i, q in enumerate(lista):
            p, n = q["question_text"], q["question_number"]; dg, pg = gold(q); pg &= existentes
            resp = cortar(tok, texto_resposta(q), 300)
            fech.append({"numero": n, "tipo": "fechado", "sistema": SIS_FECHADO, "usuario": p, "resposta": resp})
            # positivo: se a busca nao trouxe o artigo certo, o melhor trecho do gabarito entra numa posicao sorteada
            tr = idx.buscar(p, k=K); pos = [j + 1 for j, t in enumerate(tr) if (t.doc, t.artigo) in pg]
            inserido = False
            if not pos:
                cand = [t for t in idx.buscar(p, k=len(idx.chunks)) if (t.doc, t.artigo) in pg]
                j = rng.randrange(K); tr[j] = cand[0]; pos = [j + 1]; inserido = True
            cit = " ".join(f"[{j}]" for j in pos)
            rag.append({"numero": n, "tipo": "positivo", "inserido": inserido, "sistema": SISTEMA,
                        "usuario": f"Trechos:\n\n{montar_contexto(tr, CORTE)}\n\nPergunta: {p}", "resposta": f"{resp} {cit}"})
            # negativo: metade sem o documento, metade sem so o artigo (evita o atalho "documento ausente")
            cond = "sem_doc" if i % 2 == 0 else "sem_art"
            tr = recuperar(idx, p, cond, dg, pg)
            assert not any((t.doc, t.artigo) in pg for t in tr)
            rag.append({"numero": n, "tipo": "negativo_" + cond, "sistema": SISTEMA,
                        "usuario": f"Trechos:\n\n{montar_contexto(tr, CORTE)}\n\nPergunta: {p}", "resposta": RECUSA})
        for tipo, ex in (("fechado", fech), ("rag", rag)):
            with open(DADOS / f"{tipo}_{nome}.jsonl", "w", encoding="utf8") as f:
                for e in ex: f.write(json.dumps(e, ensure_ascii=False) + "\n")
            tam = sorted(len(tok(montar_prompt(tok, e["sistema"], e["usuario"]) + e["resposta"], add_special_tokens=False)["input_ids"]) for e in ex)
            info[f"{tipo}_{nome}"] = {"n": len(ex), "tokens_mediana": tam[len(tam) // 2], "tokens_max": tam[-1]}
        if nome == "treino": info["positivos_com_trecho_inserido"] = sum(e.get("inserido", False) for e in rag)

    exemplos(treino, "treino"); exemplos(val, "val")
    # maior similaridade entre cada pergunta de teste e o treino (indicio de quase-duplicata)
    import numpy as np
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("intfloat/multilingual-e5-small")
    emb = lambda L: m.encode(["query: " + q["question_text"] for q in L], normalize_embeddings=True)
    s = (emb(teste) @ emb(treino).T).max(1)
    info["similaridade_max_teste_treino"] = {"mediana": round(float(np.median(s)), 3), "max": round(float(s.max()), 3), "acima_de_0.97": int((s > 0.97).sum())}
    info["numeros_teste"] = sorted(q["question_number"] for q in teste)
    assert not {q["question_number"] for q in teste} & {q["question_number"] for q in treino + val}
    REL.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(REL / "E51_dados.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != "numeros_teste"}, indent=1, ensure_ascii=False))


def montar_prompt(tok, sistema, usuario):
    return tok.apply_chat_template([{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def pasta(tipo, seed):
    return DADOS / f"adaptador_{tipo}_s{seed}"


def treinar(tipo, seed, epocas, limite):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(0.85)  # falha em vez de transbordar para a RAM (Windows fica travado)
    tok = AutoTokenizer.from_pretrained(BASE)
    ler = lambda n: [json.loads(l) for l in open(DADOS / f"{tipo}_{n}.jsonl", encoding="utf8")]
    treino, val = ler("treino"), ler("val")
    if limite: treino, val = sorted(treino, key=lambda e: -len(e["usuario"]))[:limite], val[:4]  # teste de memoria com os maiores
    saida = pasta(tipo, seed) if not limite else DADOS / "teste_fumaca"; estado = saida / "estado.json"
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    m.gradient_checkpointing_enable(); m.enable_input_require_grads(); m.config.use_cache = False
    acum = 8; total = epocas * len(treino) // acum; passo = 0; log = []; seg_ant = 0
    if estado.exists() and not limite:
        e = json.load(open(estado)); passo, log, seg_ant = e["passo"], e["log"], e["segundos"]
        if e.get("fim"): print("ja treinado:", saida); return
        m = PeftModel.from_pretrained(m, saida, is_trainable=True); print("RETOMANDO do passo", passo, flush=True)
    else:
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in m.parameters() if p.requires_grad]

    def tensor(ex):
        p = tok(montar_prompt(tok, ex["sistema"], ex["usuario"]), add_special_tokens=False)["input_ids"]
        a = tok(ex["resposta"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        return torch.tensor([p + a]).cuda(), torch.tensor([[-100] * len(p) + a]).cuda()

    def perda(x, y):
        """Mesma entropia cruzada do modelo, mas so calcula os logits da resposta (poupa ~2 GB com contexto longo)."""
        n = int((y != -100).sum())
        logits = m(input_ids=x, logits_to_keep=n + 1, use_cache=False).logits
        return torch.nn.functional.cross_entropy(logits[0, :-1].float(), y[0, -n:])

    def perda_val():
        m.eval(); soma = {}
        with torch.no_grad():
            for ex in val:
                x, y = tensor(ex)
                v = perda(x, y).item()
                soma.setdefault(ex["tipo"].split("_")[0], []).append(v)
        m.train(); return {k: round(sum(v) / len(v), 4) for k, v in soma.items()}

    # o otimizador recomeca do zero apos uma retomada (limitacao registrada no relatorio)
    passo0 = passo
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + passo0 + 1) / 20) * max(0.0, 1 - (s + passo0) / max(1, total)))
    i_global = 0; soma = 0.0; k = 0; t0 = time.time(); val_epoca = []
    m.train()
    for ep in range(epocas):
        ordem = torch.randperm(len(treino), generator=torch.Generator().manual_seed(ep + 1000 * seed)).tolist()
        for ix in ordem:
            i_global += 1
            if i_global <= passo0 * acum: continue
            x, y = tensor(treino[ix])
            loss = perda(x, y)
            if not torch.isfinite(loss): raise RuntimeError(f"perda nao finita no passo {passo}")
            (loss / acum).backward(); soma += loss.item(); k += 1
            if i_global % acum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); passo += 1
                if passo % 5 == 0:
                    log.append({"epoca": ep + 1, "passo": passo, "de": total, "loss": round(soma / k, 4), "s": round(seg_ant + time.time() - t0)})
                    print(log[-1], flush=True); soma = 0.0; k = 0
                if passo % 50 == 0 and not limite:
                    m.save_pretrained(saida); json.dump({"passo": passo, "log": log, "segundos": seg_ant + time.time() - t0}, open(estado, "w"))
        val_epoca.append(perda_val()); print("validacao epoca", ep + 1, val_epoca[-1], flush=True)
    saida.mkdir(parents=True, exist_ok=True); m.save_pretrained(saida)
    seg = round(seg_ant + time.time() - t0)
    json.dump({"passo": passo, "log": log, "segundos": seg, "fim": True}, open(estado, "w"))
    rel = {"tipo": tipo, "seed": seed, "base": BASE, "epocas": epocas, "lr": 2e-4, "r": 16, "n_treino": len(treino), "n_val": len(val),
           "passos": passo, "segundos": seg, "retomado_do_passo": passo0, "perda_val_por_epoca": val_epoca, "curva": log,
           "parametros_treinaveis": sum(p.numel() for p in params), "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "vram_reservada_pico_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2), "gpu": torch.cuda.get_device_name(0)}
    REL.mkdir(parents=True, exist_ok=True)
    nome = f"E51_treino_{tipo}_s{seed}" if not limite else "E51_teste_fumaca"
    json.dump(rel, open(REL / f"{nome}.json", "w"), indent=1); print({k_: v for k_, v in rel.items() if k_ != "curva"})


def gerar(sistema, seed, limite):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    peso, modo = sistema.split("_")
    torch.cuda.set_per_process_memory_fraction(0.85)
    idx, existentes, teste, _, _ = separar()
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).cuda()
    if peso == "lora": m = PeftModel.from_pretrained(m, pasta(modo, seed)).merge_and_unload()
    m.eval()
    nome = sistema + (f"_s{seed}" if peso == "lora" else "")
    arq = REL / "raw" / f"{nome}.jsonl"; arq.parent.mkdir(parents=True, exist_ok=True)
    if limite: arq = REL / "raw" / f"fumaca_{nome}.jsonl"
    feitos = {(r["numero"], r["condicao"]) for r in map(json.loads, open(arq, encoding="utf8"))} if arq.exists() else set()
    condicoes = ["dentro", "sem_doc", "sem_art"] if modo == "rag" else ["fechado"]
    t0 = time.time(); novos = 0
    with open(arq, "a", encoding="utf8") as out:
        for q in teste[:limite or None]:
            dg, pg = gold(q); pg &= existentes; p = q["question_text"]
            for c in condicoes:
                if (q["question_number"], c) in feitos: continue
                rec = {"numero": q["question_number"], "condicao": c, "sistema": nome, "pergunta": p, "referencia": texto_resposta(q),
                       "gold": sorted([d, a] for d, a in pg)}
                if modo == "rag":
                    tr = recuperar(idx, p, c, dg, pg)
                    texto_in = montar_prompt(tok, SISTEMA, f"Trechos:\n\n{montar_contexto(tr, CORTE)}\n\nPergunta: {p}")
                else:
                    texto_in = montar_prompt(tok, SIS_FECHADO, p)
                ids = tok(texto_in, return_tensors="pt", add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    o = m.generate(**ids, max_new_tokens=400, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
                novo = o[0, ids["input_ids"].shape[1]:]
                txt = tok.decode(novo, skip_special_tokens=True).strip()
                rec.update(texto=txt, tokens_entrada=int(ids["input_ids"].shape[1]), tokens_saida=int(len(novo)), cortada=bool(len(novo) >= 400),
                           recusou="NÃO HÁ EVIDÊNCIA" in txt.upper().replace("NAO HA EVIDENCIA", "NÃO HÁ EVIDÊNCIA"))
                if modo == "rag":
                    cit = [int(x) for x in re.findall(r"\[(\d+)\]", txt)]
                    val_ = sorted({x for x in cit if 1 <= x <= len(tr)})
                    rec.update(citacoes=val_, citacoes_invalidas=sorted({x for x in cit if not 1 <= x <= len(tr)}), fontes=[[t.doc, t.artigo] for t in tr],
                               gold_no_contexto_artigo=any((t.doc, t.artigo) in pg for t in tr),
                               citou_gold_artigo=any((tr[x - 1].doc, tr[x - 1].artigo) in pg for x in val_),
                               citou_gold_doc=any(tr[x - 1].doc in dg for x in val_))
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); novos += 1
                if novos % 10 == 0: print(f"{nome}: {novos} novas em {time.time() - t0:.0f}s", flush=True)
    print(f"{nome} ok: {novos} respostas novas em {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dados", "treinar", "gerar"])
    ap.add_argument("--tipo", choices=["fechado", "rag"]); ap.add_argument("--sistema"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=0); ap.add_argument("--limite", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "dados": dados()
    elif a.cmd == "treinar": treinar(a.tipo, a.seed, a.epocas or (2 if a.tipo == "rag" else 3), a.limite)
    else: gerar(a.sistema, a.seed, a.limite)
