"""Gera TODAS as figuras do P1 a partir de reports/*.json (reprodutivel). Saida: reports/figs/"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = pathlib.Path(__file__).resolve().parent.parent; R = ROOT/"reports"; F = R/"figs"; F.mkdir(exist_ok=True)
AZ, LA, VD, CZ = "#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3})
J = lambda n: json.load(open(R/n, encoding="utf8"))
FONTE = "BR-TaxQA-R v1.1 (CC BY 4.0)"

# F01 - E10: efeito dos prefixos
e = J("E10_E14_recall.json"); KS = (1, 5, 10, 20, 50)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
for ax, nivel in zip(axs, ("documento", "artigo")):
    for cfg, cor, lab in (("com_prefixo", AZ, "com prefixos query:/passage:"), ("sem_prefixo", CZ, "sem prefixos")):
        ax.plot(KS, [e[cfg][nivel][f"hit@{k}"] for k in KS], "o-", color=cor, label=lab)
    ax.set_xscale("log"); ax.set_xticks(KS, KS); ax.set_xlabel("k (chunks recuperados)"); ax.set_title(f"Nível {nivel} (n={e['com_prefixo'][nivel]['n_perguntas']})")
axs[0].set_ylabel("hit@k"); axs[0].legend()
fig.suptitle(f"F01 – Efeito dos prefixos do E5-small na busca | {FONTE}, {e['n_chunks']:,} chunks".replace(",", ".")); fig.tight_layout(); fig.savefig(F/"F01_prefixos.png", dpi=140); plt.close(fig)

# F02 - E04: cobertura do gabarito
c = J("E04_cobertura_gabarito.json"); partes = [("Artigo presente nos chunks", c["pares_presentes"], VD), ("Doc. sem estrutura 'Art.'", c["ausente_doc_sem_artigos"], LA), ("Artigo não detectado", c["ausente_artigo_nao_detectado"], CZ)]
fig, ax = plt.subplots(figsize=(8.5, 3.0)); x = 0
for lab, v, cor in partes:
    ax.barh(0, v, left=x, color=cor, label=f"{lab}: {v} ({100*v/c['pares_doc_artigo']:.1f}%)"); x += v
ax.set_yticks([]); ax.set_xlim(0, c["pares_doc_artigo"]); ax.set_xlabel("pares (documento, artigo) do gabarito"); ax.grid(False)
ax.set_title(f"F02 – Quanto do gabarito é alcançável pelos chunks (n={c['pares_doc_artigo']} pares) | {FONTE}", fontsize=10)
fig.subplots_adjust(top=.85, bottom=.5, left=.04, right=.98); fig.legend(*ax.get_legend_handles_labels(), loc="lower center", frameon=False, ncol=1); fig.savefig(F/"F02_cobertura_gabarito.png", dpi=140); plt.close(fig)

# F03 - E06: velocidade
s = J("E06_velocidade_embeddings.json")["configs"]; nomes = list(s)
fig, ax = plt.subplots(figsize=(7, 3.8)); v = [s[n]["chunks_por_s"] for n in nomes]
bars = ax.bar(nomes, v, color=[CZ, AZ, LA]); ax.set_yscale("log"); ax.set_ylabel("chunks por segundo (escala log)")
for b_, n in zip(bars, nomes): ax.text(b_.get_x() + b_.get_width()/2, b_.get_height()*1.1, f"{s[n]['chunks_por_s']}/s\n≈{s[n]['min_para_20216']} min p/ 20.216", ha="center", fontsize=8.5)
ax.set_ylim(1, 600); ax.grid(axis="x", alpha=0); ax.set_title("F03 – Velocidade dos embeddings (E5-small, GTX 1660 SUPER, 200 chunks)", fontsize=10); fig.tight_layout(); fig.savefig(F/"F03_velocidade_embeddings.png", dpi=140); plt.close(fig)

# F04 - arquitetura de agentes (diagrama, nao e resultado)
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
def caixa(x, y, w, h, t, cor, tam=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=cor, ec="#333", lw=1.2)); ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=tam)
def seta(a, b, t=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#333")); 
    if t: ax.text((a[0]+b[0])/2 + (.25 if b[0] > a[0] else -.25), (a[1]+b[1])/2, t, fontsize=8, color="#444", ha="left" if b[0] > a[0] else "right")
caixa(3.5, 5.2, 3, .6, "Usuário", "#eeeeee")
caixa(1.5, 3.1, 7, 1.6, "P3 · ORQUESTRADOR\nPlanejador → Executor → Auditor (log)\nAprovação humana para ações sensíveis", "#fde2c8")
caixa(.4, .5, 4.2, 1.8, "P1 · DocMind (RAG)\nBM25 + E5 (híbrido) → Qwen3\nresposta com [doc, artigo/página]\nou \"não sei\"", "#cfe3f5", 9.5)
caixa(5.4, .5, 4.2, 1.8, "P2 · BusinessMind\nQwen3: pergunta → JSON\ncódigo: JSON → SQL parametrizado\nSQLite somente leitura", "#d3ecd0", 9.5)
seta((5, 5.2), (5, 4.75)); seta((3.2, 3.1), (2.5, 2.35), "perguntas sobre\ndocumentos"); seta((6.8, 3.1), (7.5, 2.35), "perguntas sobre\ndados")
ax.set_title("F04 – Arquitetura multiagente (cada projeto = um repositório)", fontsize=11); fig.tight_layout(); fig.savefig(F/"F04_arquitetura_agentes.png", dpi=140); plt.close(fig)
# F11 - E50: LangChain x implementacao propria
l = J("E50_langchain.json")["configs"]; e12 = J("E12_bm25_hibrido.json"); tn = J("E50b_tempo_numpy.json")
itens = [("Nosso denso", e12["denso"]["artigo"]["hit@10"], AZ), ("Nosso BM25", e12["bm25"]["artigo"]["hit@10"], AZ), ("Nosso híbrido", e12["hibrido_rrf"]["artigo"]["hit@10"], AZ),
         ("LC-B1 denso\n(nossos chunks)", l["LC-B1_denso_prefixos"]["artigo"]["hit@10"], LA), ("LC-B2 BM25\n(padrão)", l["LC-B2_bm25_padrao"]["artigo"]["hit@10"], LA),
         ("LC-B3 Ensemble", l["LC-B3_ensemble"]["artigo"]["hit@10"], LA)]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]; ax.bar(range(len(itens)), [v for _, v, _ in itens], color=[c for *_, c in itens]); ax.set_xticks(range(len(itens)), [n for n, *_ in itens], fontsize=8)
for k, (_, v, _) in enumerate(itens): ax.text(k, v + .01, f"{100*v:.1f}%", ha="center", fontsize=9)
ax.set_ylim(0, .8); ax.set_ylabel("artigo hit@10 (n=533)"); ax.set_title("Qualidade: nossa implementação (azul) × LangChain (laranja)", fontsize=10); ax.grid(axis="x", alpha=0)
ax = axs[1]; tt = [("Nosso denso\n(NumPy)", tn["total_s"], AZ), ("LC denso\n(vector store)", l["LC-B1_denso_prefixos"]["tempo_consultas_s"], LA), ("LC BM25", l["LC-B2_bm25_padrao"]["tempo_consultas_s"], LA), ("LC Ensemble", l["LC-B3_ensemble"]["tempo_consultas_s"], LA)]
ax.bar(range(len(tt)), [v for _, v, _ in tt], color=[c for *_, c in tt]); ax.set_yscale("log"); ax.set_xticks(range(len(tt)), [n for n, *_ in tt], fontsize=8)
for k, (_, v, _) in enumerate(tt): ax.text(k, v * 1.15, f"{v:.1f} s", ha="center", fontsize=9)
ax.set_ylim(1, 2000); ax.set_ylabel("tempo para 598 consultas (s, log)"); ax.set_title("Tempo (nosso BM25/híbrido: não medido)", fontsize=10); ax.grid(axis="x", alpha=0)
fig.suptitle("F11 – E50: mesmo RAG com LangChain × implementação própria | BR-TaxQA-R v1.1, 20.216 chunks", fontsize=11); fig.tight_layout(); fig.savefig(F/"F11_langchain_vs_proprio.png", dpi=140); plt.close(fig)
# F06 - E19: Qdrant local x NumPy
e19 = J("E19_qdrant.json"); fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]; nomes = ["NumPy", "Qdrant local"]; v = [e19["numpy"]["ms_por_consulta_mediana"], e19["qdrant_local"]["ms_por_consulta_mediana"]]
ax.bar(nomes, v, color=[AZ, LA]); ax.set_yscale("log"); ax.set_ylabel("ms por consulta (mediana, log)"); ax.set_ylim(1, 300); ax.grid(axis="x", alpha=0)
for k, x in enumerate(v): ax.text(k, x * 1.15, f"{x:.1f} ms", ha="center")
ax.set_title(f"Latência (598 consultas) | indexação: 0 s × {e19['qdrant_local']['tempo_indexacao_s']:.0f} s", fontsize=10)
ax = axs[1]; KS = (1, 5, 10, 20, 50)
for nome, chave, cor, mk in (("NumPy", "metricas_numpy", AZ, "o-"), ("Qdrant local", "metricas_qdrant", LA, "s--")):
    ax.plot(KS, [e19[chave]["artigo"][f"hit@{k}"] for k in KS], mk, color=cor, label=nome)
ax.set_xscale("log"); ax.set_xticks(KS, KS); ax.set_xlabel("k"); ax.set_ylabel("artigo hit@k"); ax.legend(); ax.set_title("Qualidade idêntica (nível artigo, n=533)", fontsize=10)
fig.suptitle("F06 – E19: Qdrant (modo local) × NumPy | 20.216 vetores de 384 dim, E5-small", fontsize=11); fig.tight_layout(); fig.savefig(F/"F06_qdrant_vs_numpy.png", dpi=140); plt.close(fig)
# F05 - E11/E13: tamanho do chunk e modelo de embedding
e11 = J("E11_E13_chunk_modelo.json")["configs"]; tams = (500, 1000, 1500, 2500); se = 0.021
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for chave, nome, cor, mk in (("hibrido", "híbrido (RRF)", VD, "o-"), ("bm25", "BM25", LA, "s--"), ("denso", "denso E5-small", AZ, "^--")):
    ax.errorbar(tams, [e11[f"e5-small_tam{t}"][chave]["artigo"]["hit@10"] for t in tams], yerr=se, fmt=mk, color=cor, capsize=3, label=nome)
b = e11["e5-base_tam1500"]
for chave, cor in (("hibrido", VD), ("denso", AZ)):
    ax.scatter([1500], [b[chave]["artigo"]["hit@10"]], marker="*", s=220, color=cor, edgecolors="k", zorder=5)
ax.scatter([], [], marker="*", s=160, color="w", edgecolors="k", label="E5-base (1500 car.)")
ax.set_xscale("log"); ax.set_xticks(tams, tams); ax.minorticks_off(); ax.set_xlabel("tamanho da janela do chunk (caracteres)"); ax.set_ylabel("artigo hit@10 (n=533)"); ax.legend(fontsize=8)
ax.set_title("F05 – Tamanho do chunk e modelo (barras = ±1 erro padrão ≈ 2,1 pts) | BR-TaxQA-R v1.1", fontsize=10); fig.tight_layout(); fig.savefig(F/"F05_chunk_e_modelo.png", dpi=140); plt.close(fig)
# F07 - E18: recusa e citacao por tamanho de modelo (E16/E17)
mods = (("0.6b", "06b"), ("1.7b", "17b"), ("4b", "4b")); R = {m: J(f"E16_E17_qwen3_{t}.json") for m, t in mods}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2)); xs = range(len(mods)); w = .38
axs[0].bar([x - w/2 for x in xs], [R[m]["rag"]["taxa_recusa"] * 100 for m, _ in mods], w, color=AZ, label="com evidência no índice")
axs[0].bar([x + w/2 for x in xs], [R[m]["fora_do_corpus"]["taxa_recusa"] * 100 for m, _ in mods], w, color=LA, label="fora do corpus (docs do gabarito removidos)")
axs[0].set_xticks(list(xs), [m for m, _ in mods]); axs[0].set_ylabel("% de perguntas recusadas (n=100)"); axs[0].set_ylim(0, 100); axs[0].legend(fontsize=7, loc="upper right"); axs[0].set_title("Recusa: 0,6b/1,7b ignoram a evidência; 4b quase nunca recusa", fontsize=9)
axs[1].bar([x - w/2 for x in xs], [R[m]["rag"]["citou_gold_artigo"] * 100 for m, _ in mods], w, color=VD, label="respostas que citam o artigo do gabarito (das respondidas)")
axs[1].bar([x + w/2 for x in xs], [R[m]["fora_do_corpus"]["respondeu_com_citacao"] * 100 for m, _ in mods], w, color=LA, label="respostas COM citação fora do corpus (% das perguntas)")
axs[1].set_xticks(list(xs), [m for m, _ in mods]); axs[1].set_ylim(0, 110); axs[1].legend(fontsize=7, loc="upper left"); axs[1].set_title("Citação: acerto do artigo × citação sem fonte", fontsize=9)
fig.suptitle("F07 – E18: Qwen3 0,6b / 1,7b / 4b, k=5, 100 perguntas reais do BR-TaxQA-R", fontsize=11); fig.tight_layout(); fig.savefig(F/"F07_modelos_recusa.png", dpi=140); plt.close(fig)
print("figuras:", sorted(p.name for p in F.glob("*.png")))
