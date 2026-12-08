"""E46: auditoria do BR-TaxQA-R (so os 2 arquivos que baixamos: perguntas e documentos legais; o arquivo de acordaos do CARF NAO foi baixado).
Responde, com contagens sobre os arquivos reais, as perguntas de estrutura, metadados, relacionamentos e qualidade (lista 201-300, partes aplicaveis).
Saida: reports/E46_auditoria_dataset.json"""
import collections, hashlib, json, pathlib, statistics
ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
fq, fd = RAW / "questions_QA_2024_v1.1.json", RAW / "referred_legal_documents_QA_2024_v1.1.json"
q = json.load(open(fq, encoding="utf8")); d = json.load(open(fd, encoding="utf8"))
R = {"arquivos": {fq.name: {"bytes": fq.stat().st_size, "registros": len(q), "tipo": "lista de objetos"},
                  fd.name: {"bytes": fd.stat().st_size, "registros": len(d), "tipo": "lista de objetos"}}}


def vazio(v): return v is None or v == [] or v == {} or v == ""


def quantis(xs):
    xs = sorted(xs); n = len(xs)
    return {"min": xs[0], "p25": xs[n // 4], "mediana": xs[n // 2], "p75": xs[3 * n // 4], "p95": xs[int(n * .95)], "max": xs[-1], "media": round(statistics.mean(xs), 1)}


# ---- perguntas: campos, tipos, vazios ----
campos = collections.OrderedDict()
for r in q:
    for k, v in r.items(): campos.setdefault(k, collections.Counter())[type(v).__name__] += 1
R["perguntas_campos"] = {k: {"tipos": dict(c), "vazios": sum(vazio(r.get(k)) for r in q)} for k, c in campos.items()}
R["perguntas_campos_iguais_em_todos"] = all(set(r) == set(q[0]) for r in q)
nums = [r["question_number"] for r in q]
R["perguntas_ids"] = {"unicos": len(set(nums)) == len(nums), "n_unicos": len(set(nums)), "primeiro": min(nums), "ultimo": max(nums)}
txt = lambda r: " ".join(r["answer"]) if isinstance(r["answer"], list) else str(r["answer"])
R["perguntas_duplicadas"] = {"texto_da_pergunta": len(q) - len({r["question_text"].strip().lower() for r in q}),
                             "resposta": len(q) - len({txt(r).strip().lower() for r in q}),
                             "resumo_repetido": len(q) - len({r["question_summary"] for r in q})}
R["perguntas_answer_igual_answer_cleaned"] = sum(r["answer"] == r["answer_cleaned"] for r in q)
# ---- tamanhos (palavras) ----
pq = {r["question_number"]: len(r["question_text"].split()) for r in q}; pa = {r["question_number"]: len(txt(r).split()) for r in q}
R["tamanho_pergunta_palavras"] = quantis(list(pq.values())); R["tamanho_resposta_palavras"] = quantis(list(pa.values()))
R["respostas_mais_longas"] = [(n, pa[n]) for n in sorted(pa, key=pa.get, reverse=True)[:5]]; R["respostas_mais_curtas"] = [(n, pa[n]) for n in sorted(pa, key=pa.get)[:5]]
R["respostas_em_lista"] = {"1_item": sum(len(r["answer"]) == 1 for r in q), "mais_de_1_item": sum(len(r["answer"]) > 1 for r in q), "max_itens": max(len(r["answer"]) for r in q)}
R["respostas_com_marcas_html_ou_tabela"] = sum(any(s in txt(r) for s in ("<p", "<td", "<br", "</")) for r in q)
# ---- perguntas relacionadas ----
byn = {r["question_number"]: r for r in q}
lk = {r["question_number"]: r["linked_questions"] for r in q}
com = {n: v for n, v in lk.items() if v}
pares = {(a, b) for a, v in com.items() for b in v}
R["linked_questions"] = {"preenchidas": len(com), "maior_quantidade": max(len(v) for v in com.values()), "numero_com_mais": sorted(com, key=lambda n: -len(com[n]))[:5],
                         "relacoes_total": len(pares), "apontam_para_numero_inexistente": sum(b not in byn for _, b in pares),
                         "auto_referencia": sum(a == b for a, b in pares), "pares_reciprocos": sum((b, a) in pares and a < b for a, b in pares)}
R["linked_mais_citadas"] = collections.Counter(b for _, b in pares).most_common(5)
# ---- referencias ----
R["referencias"] = {"com_references": sum(not vazio(r["references"]) for r in q), "sem_references": sum(vazio(r["references"]) for r in q),
                    "com_formatted_references": sum(not vazio(r["formatted_references"]) for r in q), "com_embedded_references": sum(not vazio(r["embedded_references"]) for r in q),
                    "formatted_embedded_None": sum(r["formatted_embedded_references"] is None for r in q),
                    "com_all_formatted_references": sum(not vazio(r["all_formatted_references"]) for r in q),
                    "max_references_por_pergunta": max(len(r["references"]) for r in q)}
dif = 0
for r in q:
    t1 = {x.get("título") for x in r["formatted_references"] or []}; t2 = set((r["all_formatted_references"] or {}).keys())
    dif += t1 != t2
R["referencias"]["formatted_x_all_formatted_titulos_diferentes"] = dif
R["referencias"]["chaves_de_formatted_references"] = sorted({k for r in q for x in r["formatted_references"] or [] for k in x})
# ---- documentos legais ----
dn = [x["filename"] for x in d]; dl = {x["filename"]: len(x["filedata"].split()) for x in d}
hs = collections.Counter(hashlib.sha1(x["filedata"].encode("utf8")).hexdigest() for x in d)
tipo = collections.Counter(next((p for p in ("Lei Complementar", "Lei", "Decreto-Lei", "Decreto", "Instrução Normativa", "Portaria", "Medida Provisória", "Ato Declaratório", "ADI", "Parecer", "Resolução", "Solução", "Súmula", "Código", "Constituição") if n.startswith(p)), "outro") for n in dn)
R["documentos"] = {"campos": sorted(d[0].keys()), "filenames_unicos": len(set(dn)) == len(dn), "textos_vazios": sum(not x["filedata"].strip() for x in d),
                   "textos_duplicados_exatos": sum(c - 1 for c in hs.values() if c > 1), "tamanho_palavras": quantis(list(dl.values())),
                   "mais_longos": [(n, dl[n]) for n in sorted(dl, key=dl.get, reverse=True)[:5]], "mais_curtos": [(n, dl[n]) for n in sorted(dl, key=dl.get)[:5]],
                   "tipos_pelo_nome_do_arquivo": dict(tipo.most_common())}
# ---- relacionamento pergunta <-> documento (campo "file" de formatted_references) ----
rel = set(); falt = collections.Counter()
for r in q:
    for x in r["formatted_references"] or []:
        f = x.get("file")
        if f is None: falt["sem_campo_file"] += 1; continue
        rel.add((r["question_number"], f))
dset = set(dn)
rel_ok = {(n, f) for n, f in rel if f in dset}
cnt = collections.Counter(f for _, f in rel_ok)
R["relacao_pergunta_documento"] = {"relacoes_distintas": len(rel), "relacoes_com_documento_presente": len(rel_ok), "relacoes_com_documento_ausente": len(rel) - len(rel_ok),
                                   "documentos_distintos_ausentes": len({f for _, f in rel} - dset), "perguntas_com_alguma_relacao": len({n for n, _ in rel}),
                                   "documentos_referenciados": len(cnt), "documentos_nunca_referenciados": len(dset - set(cnt)), "falhas": dict(falt),
                                   "documentos_com_mais_perguntas": cnt.most_common(8)}
conj = collections.defaultdict(set)
for n, f in rel_ok: conj[n].add(f)
iguais = collections.Counter(frozenset(v) for v in conj.values() if v)
R["relacao_pergunta_documento"]["perguntas_com_conjunto_de_documentos_identico_a_outra"] = sum(c for c in iguais.values() if c > 1)
R["relacao_pergunta_documento"]["perguntas_por_documento_mediana"] = statistics.median(cnt.values())
# componentes conexos de perguntas ligadas por documento em comum
pai = {n: n for n in conj}
def achar(x):
    while pai[x] != x: pai[x] = pai[pai[x]]; x = pai[x]
    return x
por_doc = collections.defaultdict(list)
for n, v in conj.items():
    for f in v: por_doc[f].append(n)
for f, ns in por_doc.items():
    for n in ns[1:]: pai[achar(n)] = achar(ns[0])
comp = collections.Counter(achar(n) for n in pai)
R["relacao_pergunta_documento"]["grupos_conexos_de_perguntas"] = {"n_grupos": len(comp), "maior_grupo": max(comp.values()), "grupos_de_1": sum(c == 1 for c in comp.values())}
# ---- codificacao / caracteres ----
R["qualidade"] = {"respostas_com_caractere_de_substituicao_U+FFFD": sum("�" in txt(r) for r in q), "documentos_com_U+FFFD": sum("�" in x["filedata"] for x in d),
                  "documentos_com_caracteres_privados_da_fonte_de_icones": sum(any("" <= c <= "" for c in x["filedata"]) for x in d),
                  "perguntas_sem_nenhuma_referencia_e_sem_documento": sum(vazio(r["references"]) and r["question_number"] not in conj for r in q)}
json.dump(R, open(ROOT / "reports" / "E46_auditoria_dataset.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
