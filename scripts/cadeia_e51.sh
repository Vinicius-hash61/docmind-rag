#!/usr/bin/env bash
# E51: treina e avalia em sequencia. Retomavel; cada etapa tenta ate 3 vezes. Rodar da pasta docmind-rag.
export PYTHONIOENCODING=utf-8
PY=../.venv/Scripts/python
OLLAMA="$LOCALAPPDATA/Programs/Ollama/ollama.exe"
LOG=reports/E51/cadeia.log; mkdir -p reports/E51
etapa() {
  for t in 1 2 3; do
    for m in $("$OLLAMA" ps 2>/dev/null | tail -n +2 | awk '{print $1}'); do echo "descarregando $m do Ollama" >>$LOG; "$OLLAMA" stop "$m" >>$LOG 2>&1; done
    echo "== $(date '+%F %T') inicio tentativa $t: $*  | GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >>$LOG
    timeout 14400 $PY -X utf8 -u scripts/exp_E51_lora_rag.py "$@" 2>&1 | grep -v --line-buffered "Loading\|Warning\|warnings.warn\|torch_dtype" >>$LOG
    if [ ${PIPESTATUS[0]} -eq 0 ]; then echo "== $(date '+%F %T') OK: $*" >>$LOG; return 0; fi
    echo "== $(date '+%F %T') FALHOU: $*" >>$LOG; sleep 60
  done
  return 1
}
etapa treinar --tipo fechado --seed 0
etapa treinar --tipo rag --seed 0
for s in base_rag lora_rag base_fechado lora_fechado; do etapa gerar --sistema $s --seed 0; done
echo "CADEIA_PRINCIPAL_FIM $(date '+%F %T')" >>$LOG
# sementes 1 e 2 retiradas da fila em 2026-11-29 (usuario pediu desligar ao terminar). Para rodar depois:
#   for sem in 1 2; do etapa treinar --tipo rag --seed $sem && etapa gerar --sistema lora_rag --seed $sem; done
echo "CADEIA_FIM $(date '+%F %T')" >>$LOG
