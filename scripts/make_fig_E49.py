"""F19: recusa por pontuacao da busca (E49), a partir de reports/E49_recusa_por_pontuacao.json."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent; F = ROOT / "reports" / "figs"; F.mkdir(exist_ok=True)
e = json.load(open(ROOT / "reports" / "E49_recusa_por_pontuacao.json", encoding="utf8"))
din = [l["dentro_top1"] for l in e["linhas"]]; fo = [l["fora_top1"] for l in e["linhas"]]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
bins = [0.85 + i * 0.005 for i in range(16)]
ax[0].hist(din, bins=bins, alpha=.65, color="#1f77b4", label="gabarito no índice (dentro)"); ax[0].hist(fo, bins=bins, alpha=.65, color="#d62728", label="documentos do gabarito removidos (fora)")
ax[0].set_xlabel("similaridade (cosseno) do melhor trecho"); ax[0].set_ylabel("nº de perguntas (de 100)"); ax[0].legend(fontsize=8, loc="upper left")
ax[0].set_title("As duas distribuições quase se sobrepõem", fontsize=10)
c = e["curva"]; x = [p["recusa_dentro_indevida"] * 100 for p in c]; y = [p["recusa_fora_correta"] * 100 for p in c]
ax[1].plot(x, y, color="#444", label=f"recusar se similaridade < limiar (AUC {e['auc_dentro_vs_fora']}; IC95 {e['auc_ic95_bootstrap'][0]}–{e['auc_ic95_bootstrap'][1]})")
ax[1].plot([0, 100], [0, 100], "--", color="#999", label="acaso")
ax[1].scatter([51, 52], [51, 52], color="#2ca02c", zorder=5, label="LLM 1,7B (E17): recusa dentro 51% × fora 52%")
ax[1].set_xlabel("recusa indevida: % das perguntas com evidência"); ax[1].set_ylabel("recusa correta: % das perguntas sem evidência"); ax[1].legend(fontsize=7, loc="lower right")
ax[1].set_title("Curva do limiar: quase na diagonal", fontsize=10)
fig.suptitle("F19 – E49: a pontuação da busca não distingue 'tem evidência' de 'não tem' (n=100, BR-TaxQA-R)", fontsize=10)
fig.tight_layout(); fig.savefig(F / "F19_recusa_por_pontuacao.png", dpi=140); plt.close(fig); print("ok")
