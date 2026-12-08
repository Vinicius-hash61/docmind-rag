"""Geracao com citacao: o LLM so pode usar os trechos numerados; sem evidencia -> recusa explicita."""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field

from .search import Trecho

OLLAMA = "http://localhost:11434/api/chat"
RECUSA = "NÃO HÁ EVIDÊNCIA SUFICIENTE NOS DOCUMENTOS."
SISTEMA = (
    "Você responde perguntas sobre legislação tributária brasileira usando SOMENTE os trechos numerados fornecidos. "
    "Regras: (1) cite a fonte de cada afirmação com o número do trecho entre colchetes, por exemplo [1] ou [2]; "
    "(2) não use conhecimento externo; (3) se os trechos não contêm informação suficiente para responder, "
    f"responda exatamente: {RECUSA}"
)


@dataclass
class Resposta:
    pergunta: str
    texto: str
    recusou: bool
    citacoes: list[int]            # numeros de trechos (1-based) citados e validos
    citacoes_invalidas: list[int]  # numeros citados que nao existem
    trechos: list[Trecho]
    modelo: str
    bruto: dict = field(default_factory=dict)


def montar_contexto(trechos: list[Trecho], limite: int = 1500) -> str:
    partes = []
    for n, t in enumerate(trechos, 1):
        rotulo = f"{t.doc.removesuffix('.txt')}" + (f", art. {t.artigo}" if t.artigo is not None else ", preâmbulo")
        partes.append(f"[{n}] ({rotulo})\n{t.texto[:limite]}")
    return "\n\n".join(partes)


def responder(pergunta: str, trechos: list[Trecho], modelo: str = "qwen3:1.7b", num_ctx: int = 4096, timeout: int = 300) -> Resposta:
    corpo = {
        "model": modelo, "stream": False, "think": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": 400},
        "messages": [
            {"role": "system", "content": SISTEMA},
            {"role": "user", "content": f"Trechos:\n\n{montar_contexto(trechos)}\n\nPergunta: {pergunta}"},
        ],
    }
    req = urllib.request.Request(OLLAMA, json.dumps(corpo).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    texto = r["message"]["content"].strip()
    citados = [int(x) for x in re.findall(r"\[(\d+)\]", texto)]
    validos = sorted({c for c in citados if 1 <= c <= len(trechos)})
    invalidos = sorted({c for c in citados if not 1 <= c <= len(trechos)})
    recusou = "NÃO HÁ EVIDÊNCIA" in texto.upper().replace("NAO HA EVIDENCIA", "NÃO HÁ EVIDÊNCIA")
    return Resposta(pergunta, texto, recusou, validos, invalidos, trechos, modelo,
                    {k: r.get(k) for k in ("total_duration", "eval_count", "prompt_eval_count")})
