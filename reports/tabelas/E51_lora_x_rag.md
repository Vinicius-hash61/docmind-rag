**Tabela E51 – LoRA × RAG no BR-TaxQA-R (Qwen3-0,6B, 100 perguntas, 1 semente).** O sistema D recusou tudo; no C, a maioria das respondidas é só lista de fontes.

| Sistema | Condição | Recusa [IC95] | Recusa com artigo no contexto | Recusa sem artigo no contexto | Citou artigo do gabarito (respondidas) | F1 palavras (respondidas) | Cortadas |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base_fechado | fechado | 0% (0/100) [0–0] | – | – | – | 0.250 (n=100) | 15% (15/100) [8–23] |
| base_rag | dentro | 69% (69/100) [60–78] | 57% (30/53) [43–70] | 83% (39/47) [72–94] | 58% (18/31) [42–74] | 0.105 (n=31) | 0% (0/100) [0–0] |
| base_rag | sem_art | 73% (73/100) [64–81] | – | 73% (73/100) [64–81] | 0% (0/27) [0–0] | 0.080 (n=27) | 0% (0/100) [0–0] |
| base_rag | sem_doc | 82% (82/100) [74–89] | – | 82% (82/100) [74–89] | 0% (0/18) [0–0] | 0.080 (n=18) | 0% (0/100) [0–0] |
| lora_fechado_s0 | fechado | 0% (0/100) [0–0] | – | – | – | 0.209 (n=100) | 16% (16/100) [9–23] |
| lora_rag_s0 | dentro | 100% (100/100) [100–100] | 100% (53/53) [100–100] | 100% (47/47) [100–100] | – | – | 0% (0/100) [0–0] |
| lora_rag_s0 | sem_art | 100% (100/100) [100–100] | – | 100% (100/100) [100–100] | – | – | 0% (0/100) [0–0] |
| lora_rag_s0 | sem_doc | 100% (100/100) [100–100] | – | 100% (100/100) [100–100] | – | – | 0% (0/100) [0–0] |
