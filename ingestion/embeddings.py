from functools import lru_cache
from typing import List
from sentence_transformers import SentenceTransformer
from ingestion.chunker import Chunk


@lru_cache(maxsize=4)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_chunks(chunks: List[Chunk], model: SentenceTransformer) -> List[List[float]]:
    texts = [chunk.content for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return [emb.tolist() for emb in embeddings]