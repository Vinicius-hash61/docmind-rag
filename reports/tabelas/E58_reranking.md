**Tabela E58 – Reordenar os 50 primeiros da busca híbrida (artigo, 533 perguntas).**

| Sistema | Acerto@1 | Acerto@5 | Acerto@10 | MRR@10 | nDCG@10 | Tempo total (s) |
|---|---|---|---|---|---|---|
| A2_bge_reranker_v2_m3 | 31.3% | 62.5% | 71.1% | 0.443 | 0.289 | 11019.2 |
| A2b_mmarco_minilm | 29.6% | 58.7% | 69.6% | 0.418 | 0.277 | 242.3 |
| A1_hibrido | 21.9% | 56.1% | 65.7% | 0.367 | 0.251 | – |

| Comparação com A1 | Medida | Só reordenado acerta | Só A1 acerta | p |
|---|---|---|---|---|
| A2_bge_reranker_v2_m3 | hit@1 | 87 | 37 | 8.3e-06 |
| A2_bge_reranker_v2_m3 | hit@5 | 71 | 37 | 0.0014 |
| A2_bge_reranker_v2_m3 | hit@10 | 50 | 21 | 0.00077 |
| A2_bge_reranker_v2_m3 | nDCG@10 (dif. média, IC95) | +0.038 | +0.020 a +0.056 | – |
| A2b_mmarco_minilm | hit@1 | 81 | 40 | 0.00024 |
| A2b_mmarco_minilm | hit@5 | 61 | 47 | 0.21 |
| A2b_mmarco_minilm | hit@10 | 45 | 24 | 0.015 |
| A2b_mmarco_minilm | nDCG@10 (dif. média, IC95) | +0.026 | +0.009 a +0.043 | – |

*Protocolo em reports/E58_protocolo.md; limite 0,025 para o acerto@5. Teto do reordenamento = acerto@50 do A1.*
