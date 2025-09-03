# get_embedding_function.py
from sentence_transformers import SentenceTransformer
import numpy as np
import torch

MODEL_ID = "NeuML/pubmedbert-base-embeddings"
_device = "cuda" if torch.cuda.is_available() else "cpu"
_st = SentenceTransformer(MODEL_ID, device=_device)
_st.max_seq_length = 512

def get_embeddings(texts, batch_size=32):
    """
    Retourne une list[list[float]] (float32, normalisée) compatible Chroma.
    """
    embs = _st.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,  # utile pour cosinus
        show_progress_bar=False,
    )
    return embs.astype(np.float32).tolist()