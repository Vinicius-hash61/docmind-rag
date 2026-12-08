# DocMind — RAG com citação sobre legislação tributária (P1)

Perguntas em português sobre legislação do imposto de renda, respondidas **apenas com trechos recuperados**, com citação `[documento, artigo]` e recusa explícita quando não há evidência. Tudo roda local (Ollama + Qwen3) e **sem frameworks de RAG**: chunking, embeddings, BM25, fusão e geração são código nosso (~300 linhas).

**Dados reais:** [BR-TaxQA-R](https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R) (CC BY 4.0): 715 perguntas da Receita Federal sobre IRPF 2024, com gabarito `(documento legal, artigo)`, e 478 documentos legais em texto. Nenhum dado foi inventado.

## Usar

```bash
pip install -r requirements.txt            # torch com CUDA: ver o comentario no arquivo
python scripts/download_data.py            # baixa dados e imprime SHA-256
python scripts/exp_E10_E14_recall_numpy.py # gera os vetores (data/index/); ~3 min em GPU
ollama pull qwen3:1.7b
python -m docmind ask "Quem está obrigado a apresentar a Declaração de Ajuste Anual?"
python -m docmind ask "..." --so-busca     # mostra só os trechos recuperados
```

## O que foi medido (598 perguntas com gabarito; detalhes e limitações em `../docs/07_EVIDENCIAS.md`)

| Estudo | Resultado |
|---|---|
| Cobertura do gabarito (E04) | 90,3% dos pares (doc, artigo) existem nos chunks; o resto é defeito do dataset (acórdãos, páginas web copiadas) |
| Prefixos `query:`/`passage:` (E10) | artigo hit@10 **58,3% com × 52,2% sem** |
| BM25 × denso × híbrido (E12) | artigo hit@10 **58,5% / 58,3% / 65,7%**: BM25 empata com o embedding, juntos ganham 7 pontos |
| Tamanho do chunk (E11) | híbrido varia só ~3 pts entre 500 e 2500 caracteres; 1500 é o padrão |
| E5-base × E5-small (E13) | sem ganho claro no artigo, 3,6× mais lento |
| Qdrant local × NumPy (E19) | qualidade igual; **~25× mais lento** e 764 s de indexação (modo local = busca exata em Python) |
| LangChain × código próprio (E50) | reproduz o denso exatamente com os mesmos chunks/prefixos; padrões de tutorial perdem 10+ pts; consulta ~190× mais lenta |
| Tamanho do modelo (E18) | recusa com × sem evidência: 0,6b 52% × 55%; 1,7b 51% × 52%; **4b 4% × 2%** (98% das respostas fora do corpus vêm com citação): crescer o modelo trocou "recusar tudo" por "responder tudo" |
| Geração, Qwen3 1,7B (E16/E17) | o artigo certo está no contexto em 53%; **recusa 51% dentro × 52% fora do corpus: a recusa não depende da evidência**; 47% das respostas fora do corpus saem com citação |

## Limitações (leia antes de confiar)

- Sem avaliação humana das respostas: `reports/E16_qwen3_17b_avaliacao_manual.csv` (50 respostas) aguarda notas.
- Métricas automáticas de resposta (similaridade de embedding, F1) são proxies fracos.
- `hit@k` conta acerto se **qualquer** artigo do gabarito aparece. Erro padrão ≈ 2,1 pontos (n=533).
- 1 execução por experimento. A LGPD não foi indexada (site do Planalto inacessível nesta máquina).

## Estrutura

`docmind/` biblioteca (`chunking`, `search`, `generate`, CLI) · `scripts/exp_E*.py` experimentos (cada um grava `reports/E*.json`) · `scripts/make_figures.py` figuras em `reports/figs/` · `reports/raw/` respostas brutas (não versionadas).
