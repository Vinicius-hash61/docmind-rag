"""Divide textos legais por artigo, com janelas para artigos longos."""
import re

_ART = re.compile(r"(?=\bArt\. ?\d+)")
_NUM = re.compile(r"Art\. ?(\d+)")

def parse_gold(artigo: str) -> set[int]:
    """'1º' -> {1}; '10 a 13' -> {10..13}; '5, 7' -> {5, 7}."""
    nums = [int(n) for n in re.findall(r"\d+", artigo)]
    if re.search(r"\d+\D*\ba\b\D*\d+", artigo) and len(nums) == 2 and nums[0] < nums[1] <= nums[0] + 200:
        return set(range(nums[0], nums[1] + 1))
    return set(nums)

def _janelas(texto: str, tam: int = 1500, sobre: int = 200):
    if len(texto) <= tam:
        yield texto; return
    i = 0
    while i < len(texto):
        yield texto[i:i + tam]
        if i + tam >= len(texto): break
        i += tam - sobre

def chunk_documento(nome: str, texto: str, tam: int = 1500, sobre: int = 200):
    """Gera dicts {doc, artigo (int|None), texto}. artigo None = preambulo. tam/sobre: janela dos artigos longos (padrao do baseline: 1500/200)."""
    for parte in _ART.split(texto):
        parte = parte.strip()
        if not parte: continue
        m = _NUM.match(parte)
        artigo = int(m.group(1)) if m else None
        for j in _janelas(parte, tam, sobre):
            yield {"doc": nome, "artigo": artigo, "texto": j}
