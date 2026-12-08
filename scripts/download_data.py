"""Baixa dados reais do P1 e imprime tamanho + SHA-256 (proveniencia)."""
import hashlib, pathlib, sys, urllib.request

RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"
HF = "https://huggingface.co/datasets/unicamp-dl/BR-TaxQA-R/resolve/main/"
FONTES = {
    "questions_QA_2024_v1.1.json": HF + "questions_QA_2024_v1.1.json",
    "referred_legal_documents_QA_2024_v1.1.json": HF + "referred_legal_documents_QA_2024_v1.1.json",
    "pr-irpf-2024.pdf": "https://www.gov.br/receitafederal/pt-br/centrais-de-conteudo/publicacoes/perguntas-e-respostas/dirpf/pr-irpf-2024.pdf",
    "lgpd_L13709.html": "https://www.planalto.gov.br/ccivil_03/_Ato2015-2018/2018/Lei/L13709.htm",
}

RAW.mkdir(parents=True, exist_ok=True)
for nome, url in FONTES.items():
    dest = RAW / nome
    if not dest.exists():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        except Exception as e:
            print(f"FALHOU {nome}: {e}"); continue
    b = dest.read_bytes()
    print(f"{nome}\n  {len(b)/1e6:.2f} MB  sha256={hashlib.sha256(b).hexdigest()}\n  fonte={url}")
