# E58 – Reordenar os trechos depois da busca (reranking) — protocolo gravado antes dos resultados (08/12/2026)

**Pergunta.** Reordenar com um modelo de pares pergunta–trecho (cross-encoder) os 50 primeiros trechos da busca híbrida (E12) coloca o artigo citado pela Receita mais acima?

**Dados.** BR-TaxQA-R v1.1, as mesmas 533 perguntas com o artigo presente nos textos; trechos de 1.500 caracteres (20.216), os mesmos do E12/E55. Nenhum parâmetro será ajustado nas perguntas.

**Sistemas.**
- A1 (referência): híbrido BM25 + E5-small com RRF (k = 60), como no E12.
- A2 (principal): A1 → os 50 primeiros reordenados por `BAAI/bge-reranker-v2-m3` (multilíngue, licença Apache-2.0), entrada pergunta + texto do trecho, até 512 pedaços.
- A2b (secundária): o mesmo com `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (menor).

**Medidas (nível de artigo).** Acerto em 1, 5 e 10; MRR@10; nDCG@10 com relevância binária por trecho (trecho relevante = documento e artigo do gabarito; ideal calculado com min(10, nº de trechos relevantes no índice)).

**Medida principal e teste.** Acerto em 5 (é o que o sistema entrega ao modelo). McNemar exato A1 × A2. Limite 0,05 ÷ 2 = 0,025 (duas reordenações). nDCG@10: diferença média com intervalo de 95% por reamostragem (5.000).

**Leitura definida antes.** A2 melhor com p < 0,025: apoia H2 ("reordenar melhora a posição"). Sem diferença: não se afirma ganho. Pior: registrar como resultado.

**Limitação declarada antes.** Reordenar só altera a ordem dentro dos 50 primeiros: o teto é o acerto do A1 em 50 (81,4%). Tempo medido numa única máquina (GTX 1660 SUPER).
