"""E50b: tempo da nossa busca densa em NumPy para as mesmas 598 perguntas (vetores ja salvos)."""
import json, pathlib, time, numpy as np
from sentence_transformers import SentenceTransformer
ROOT = pathlib.Path(__file__).resolve().parent.parent
Q = [q["question_text"] for q in json.load(open(ROOT/"data/raw/questions_QA_2024_v1.1.json", encoding="utf8")) if q["all_formatted_references"]]
P = np.load(ROOT/"data/index/chunks_com_prefixo.npy"); m = SentenceTransformer("intfloat/multilingual-e5-small"); m.encode(["query: x"])
t = time.time(); E = m.encode(["query: " + q for q in Q], batch_size=32, normalize_embeddings=True); t_enc = time.time() - t
t = time.time(); top = np.argsort(-(E @ P.T), axis=1)[:, :50]; t_busca = time.time() - t
res = {"perguntas": len(Q), "tempo_codificar_perguntas_s": round(t_enc, 2), "tempo_busca_numpy_s": round(t_busca, 2), "total_s": round(t_enc + t_busca, 2)}
json.dump(res, open(ROOT/"reports/E50b_tempo_numpy.json", "w"), indent=2); print(res)
