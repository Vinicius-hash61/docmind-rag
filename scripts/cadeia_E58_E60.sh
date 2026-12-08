#!/bin/bash
# Espera o E58 terminar e roda E60 (injecao), E59 (posicao) e a analise. Pasta docmind-rag.
PY="../.venv/Scripts/python -X utf8"
while [ ! -f reports/E58_reranking.json ] && pgrep -f exp_E58 >/dev/null 2>&1; do sleep 60; done
while [ ! -f reports/E58_reranking.json ]; do if grep -q Traceback reports/E58.log; then echo "E58 falhou"; break; fi; sleep 60; done
$PY scripts/exp_E59_E60.py e60 && echo "== E60_PRONTO"
$PY scripts/exp_E59_E60.py e59 && echo "== E59_PRONTO"
$PY scripts/exp_E59_E60.py analisar
echo "== E59_E60_FIM"
