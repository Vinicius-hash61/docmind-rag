# Vigia do E51: espera a cadeia terminar (ou cair), roda a analise e desliga a maquina.
# O assistente grava reports/E51/TRABALHO_FIM quando acabar o texto; sem isso, o vigia desliga apos 60 min.
# Cancelar o desligamento: shutdown /a   |   Parar o vigia: Stop-Process no PID gravado em reports/E51/vigia.pid
Set-Location (Split-Path $PSScriptRoot -Parent)
$rel = "reports/E51"; $log = "$rel/vigia.log"; $PID | Set-Content "$rel/vigia.pid"
function Write-Registro($t) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $t" | Add-Content $log }
Write-Registro "vigia iniciado"
$semPython = 0
while ($true) {
  Start-Sleep 60
  if (Select-String -Path "$rel/cadeia.log" -Pattern '^CADEIA_FIM' -Quiet) { Write-Registro "cadeia terminou"; break }
  if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'exp_E51') { $semPython = 0 } else { $semPython++ }
  if ($semPython -ge 15) { Write-Registro "15 min sem processo do E51: cadeia caiu"; break }
}
$env:PYTHONIOENCODING = 'utf-8'
& ../.venv/Scripts/python.exe -X utf8 scripts/analisar_E51.py *> "$rel/analise.log"
Write-Registro "analise terminou com codigo $LASTEXITCODE"
for ($i = 0; $i -lt 60 -and -not (Test-Path "$rel/TRABALHO_FIM"); $i++) { Start-Sleep 60 }
Write-Registro "agendando desligamento em 5 min (marcador presente: $(Test-Path "$rel/TRABALHO_FIM"))"
shutdown.exe /s /t 300 /c "E51 concluido. Cancelar: shutdown /a"
Write-Registro "shutdown retornou $LASTEXITCODE"
