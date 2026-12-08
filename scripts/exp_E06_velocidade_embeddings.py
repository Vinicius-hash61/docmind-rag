"""E06: velocidade de embeddings E5-small: CPU x GPU fp32 x GPU fp16. Amostra fixa (seed=0, 200 chunks)."""
import json, pathlib, random, sys, time, torch
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from docmind.chunking import chunk_documento
from sentence_transformers import SentenceTransformer
D = json.load(open(ROOT/"data/raw/referred_legal_documents_QA_2024_v1.1.json", encoding="utf8"))
C = [c for d in D[:60] for c in chunk_documento(d["filename"], d["filedata"])]; random.seed(0); C = random.sample(C, 200)
textos = ["passage: " + c["texto"] for c in C]; N = 20216
res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "chunks_amostra": len(C), "configs": {}}
for nome, dev, half, bs in [("CPU fp32", "cpu", False, 32), ("GPU fp32", "cuda", False, 32), ("GPU fp16", "cuda", True, 64)]:
    m = SentenceTransformer("intfloat/multilingual-e5-small", device=dev)
    if half: m.half()
    m.encode(textos[:8])
    t = time.time(); m.encode(textos, batch_size=bs, normalize_embeddings=True); dt = time.time() - t
    res["configs"][nome] = {"batch": bs, "chunks_por_s": round(len(C)/dt, 1), "min_para_20216": round(N/(len(C)/dt)/60, 1)}
    print(nome, res["configs"][nome]); del m; torch.cuda.empty_cache()
json.dump(res, open(ROOT/"reports/E06_velocidade_embeddings.json", "w"), indent=2)
