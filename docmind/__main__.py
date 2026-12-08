"""CLI: python -m docmind ask "pergunta" [--k 5] [--modo hibrido|denso|bm25] [--modelo qwen3:1.7b] [--so-busca]"""
import argparse
import sys

from .generate import responder
from .search import Indice


def main() -> int:
    ap = argparse.ArgumentParser(prog="docmind", description="Perguntas e respostas com citacao sobre legislacao tributaria (BR-TaxQA-R).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="faz uma pergunta")
    a.add_argument("pergunta")
    a.add_argument("--k", type=int, default=5)
    a.add_argument("--modo", default="hibrido", choices=["hibrido", "denso", "bm25"])
    a.add_argument("--modelo", default="qwen3:1.7b")
    a.add_argument("--so-busca", action="store_true", help="mostra so os trechos recuperados, sem chamar o LLM")
    args = ap.parse_args()

    idx = Indice()
    trechos = idx.buscar(args.pergunta, k=args.k, modo=args.modo)
    if args.so_busca:
        for n, t in enumerate(trechos, 1):
            print(f"[{n}] {t.doc} | art. {t.artigo} | score {t.score:.4f}\n    {t.texto[:200]}...")
        return 0
    r = responder(args.pergunta, trechos, modelo=args.modelo)
    print(r.texto)
    print("\nFontes:")
    for n in r.citacoes:
        t = r.trechos[n - 1]
        print(f"  [{n}] {t.doc.removesuffix('.txt')}, art. {t.artigo}")
    if r.recusou:
        print("  (o modelo recusou: sem evidencia suficiente nos trechos recuperados)")
    if r.citacoes_invalidas:
        print(f"  AVISO: citacoes inexistentes {r.citacoes_invalidas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
