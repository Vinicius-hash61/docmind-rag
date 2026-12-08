"""Material do artigo para os dados do P1 (BR-TaxQA-R): tabelas CSV + markdown e figuras F24-F26. So dados reais.
Fontes: data/raw/questions_QA_2024_v1.1.json, referred_legal_documents_QA_2024_v1.1.json e reports/E46_auditoria_dataset.json.
Saidas: reports/tabelas/P1_*.csv e P1_*.md, reports/figs/F24..F26"""
import collections, csv, json, pathlib, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
T = ROOT / "reports" / "tabelas"; T.mkdir(exist_ok=True); FG = ROOT / "reports" / "figs"; FG.mkdir(exist_ok=True)
Q = json.load(open(ROOT / "data/raw/questions_QA_2024_v1.1.json", encoding="utf8")); D = json.load(open(ROOT / "data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
E = json.load(open(ROOT / "reports/E46_auditoria_dataset.json", encoding="utf8"))
n_ = lambda x: f"{x:,.0f}".replace(",", ".")


def tabela(nome, titulo, cab, linhas, nota=""):
    linhas = [[re.sub(r"(\d)\.(\d+)%", lambda m: m.group(1) + "," + m.group(2) + "%", str(c)) for c in l] for l in linhas]
    with open(T / f"{nome}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";"); w.writerow(cab); w.writerows(linhas)
    md = [f"**{titulo}**", "", "| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)] + ["| " + " | ".join(c.replace("|", "/") for c in l) + " |" for l in linhas]
    if nota: md += ["", f"*{nota}*"]
    (T / f"{nome}.md").write_text("\n".join(md) + "\n", encoding="utf8")


txt = lambda r: " ".join(r["answer"])
rel = E["relacao_pergunta_documento"]; ref = E["referencias"]
tabela("P1_01_resumo", "Tabela P1-1 – BR-TaxQA-R: o que foi usado no P1", ["Medida", "Valor"],
       [["Perguntas e respostas da Receita Federal (IRPF 2024)", n_(len(Q))], ["Documentos legais referenciados", n_(len(D))], ["Perguntas com referência legal (`references`)", f"{ref['com_references']} ({ref['com_references']/len(Q)*100:.1f}%)"],
        ["Perguntas sem referência legal", f"{ref['sem_references']} ({ref['sem_references']/len(Q)*100:.1f}%)"], ["Relações pergunta–documento distintas", n_(rel["relacoes_distintas"])],
        ["Documentos citados por alguma pergunta", f"{rel['documentos_referenciados']} de {len(D)}"], ["Documentos nunca citados", rel["documentos_nunca_referenciados"]], ["Textos de documentos duplicados exatos", E["documentos"]["textos_duplicados_exatos"]],
        ["Perguntas com `linked_questions`", E["linked_questions"]["preenchidas"]], ["Arquivo de acórdãos do CARF", "não baixado, não usado"]], "Licença CC BY 4.0; dataset em huggingface.co/datasets/unicamp-dl/BR-TaxQA-R (versão v1.1).")
tabela("P1_02_campos", "Tabela P1-2 – Campos do registro de pergunta e preenchimento", ["Campo", "Tipo", "Registros vazios ou nulos", "% vazio"],
       [[k, "/".join(v["tipos"]), v["vazios"], f"{v['vazios']/len(Q)*100:.1f}%"] for k, v in E["perguntas_campos"].items()])
def qt(a): return [n_(float(np.percentile(a, p))) for p in (0, 25, 50, 75, 95, 100)] + [n_(float(np.mean(a)))]
pq = [len(r["question_text"].split()) for r in Q]; pa = [len(txt(r).split()) for r in Q]; dl = [len(d["filedata"].split()) for d in D]
tabela("P1_03_tamanhos", "Tabela P1-3 – Tamanho dos textos (palavras)", ["Texto", "mín", "p25", "mediana", "p75", "p95", "máx", "média"], [["Pergunta"] + qt(pq), ["Resposta oficial"] + qt(pa), ["Documento legal"] + qt(dl)],
       "Documentos legais têm cauda longa: o Decreto 9.580 tem mais de 200 mil palavras.")
nref = collections.Counter(min(len(r["references"]), 6) for r in Q)
tabela("P1_04_referencias_por_pergunta", "Tabela P1-4 – Referências legais por pergunta", ["Nº de referências", "Perguntas", "%"], [[("6 ou mais" if k == 6 else k), nref[k], f"{nref[k]/len(Q)*100:.1f}%"] for k in sorted(nref)])
tabela("P1_05_tipos_documento", "Tabela P1-5 – Documentos legais por tipo (pelo nome do arquivo)", ["Tipo", "Documentos", "%"], [[k, v, f"{v/len(D)*100:.1f}%"] for k, v in E["documentos"]["tipos_pelo_nome_do_arquivo"].items()], "Tipo inferido do início do nome do arquivo; 'outro' reúne nomes sem prefixo reconhecido.")
tabela("P1_06_documentos_mais_citados", "Tabela P1-6 – Documentos citados por mais perguntas", ["Documento", "Perguntas"], [[n.replace(".txt", ""), c] for n, c in rel["documentos_com_mais_perguntas"]],
       f"Mediana de {rel['perguntas_por_documento_mediana']:.0f} pergunta por documento; 42 grupos conexos de perguntas, o maior com {rel['grupos_conexos_de_perguntas']['maior_grupo']}.")
lk = E["linked_questions"]
tabela("P1_07_perguntas_relacionadas", "Tabela P1-7 – Perguntas relacionadas (`linked_questions`)", ["Medida", "Valor"],
       [["Perguntas com o campo preenchido", lk["preenchidas"]], ["Relações no total", lk["relacoes_total"]], ["Maior quantidade em uma pergunta", lk["maior_quantidade"]], ["Pares recíprocos", lk["pares_reciprocos"]],
        ["Apontam para número inexistente", lk["apontam_para_numero_inexistente"]], ["Mais citadas", ", ".join(f"#{n} ({c})" for n, c in E["linked_mais_citadas"][:3])]])
am = [Q[i] for i in sorted({(j * 7919) % len(Q) for j in range(1, 6)})]
tabela("P1_08_amostra", "Tabela P1-8 – Amostra de 5 perguntas reais (índice determinístico, não escolhidas à mão)", ["Nº", "Pergunta", "Início da resposta oficial", "Referência"],
       [[r["question_number"], r["question_text"], " ".join(r["answer"])[:140] + "…", (r["references"][0] if r["references"] else "(sem referência)")[:90]] for r in am])
# figuras
fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(np.log10(pa), bins=40, color="#4c78a8", alpha=.8, label="respostas oficiais"); ax.hist(np.log10(pq), bins=40, color="#e45756", alpha=.7, label="perguntas")
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["10", "100", "1 mil"]); ax.set_xlabel("palavras (escala log)"); ax.set_ylabel("nº de textos"); ax.legend(fontsize=8)
ax.set_title(f"F24 – Tamanho das perguntas (mediana {int(np.median(pq))}) e respostas (mediana {int(np.median(pa))}) | BR-TaxQA-R", fontsize=9.5); fig.tight_layout(); fig.savefig(FG / "F24_tamanho_textos.png", dpi=140); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ks = sorted(nref)
ax[0].bar([("6+" if k == 6 else str(k)) for k in ks], [nref[k] for k in ks], color=["#e45756" if k == 0 else "#4c78a8" for k in ks])
for i, k in enumerate(ks): ax[0].text(i, nref[k] + 4, str(nref[k]), ha="center", fontsize=8)
ax[0].set_xlabel("nº de referências legais na pergunta"); ax[0].set_ylabel("perguntas"); ax[0].set_title("20% das perguntas não têm referência", fontsize=9.5)
top = rel["documentos_com_mais_perguntas"][:8][::-1]; ax[1].barh([n.replace(".txt", "")[:34] for n, _ in top], [c for _, c in top], color="#4c78a8")
ax[1].set_xlabel("perguntas que citam o documento"); ax[1].set_title("Poucos documentos sustentam muitas perguntas", fontsize=9.5); ax[1].tick_params(axis="y", labelsize=7)
fig.suptitle("F25 – Referências legais no BR-TaxQA-R (n=715 perguntas, 478 documentos)", fontsize=10); fig.tight_layout(); fig.savefig(FG / "F25_referencias.png", dpi=140); plt.close(fig)
tp = E["documentos"]["tipos_pelo_nome_do_arquivo"]; fig, ax = plt.subplots(figsize=(7, 3.8)); ks = list(tp)[::-1]
ax.barh(ks, [tp[k] for k in ks], color="#4c78a8")
for i, k in enumerate(ks): ax.text(tp[k] + 1, i, str(tp[k]), va="center", fontsize=8)
ax.set_xlabel("documentos"); ax.set_title("F26 – Documentos legais por tipo (n=478)", fontsize=10); fig.tight_layout(); fig.savefig(FG / "F26_tipos_documento.png", dpi=140); plt.close(fig)
print("ok")
