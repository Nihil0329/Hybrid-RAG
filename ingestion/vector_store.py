from typing import List
import chromadb
from ingestion.chunker import Chunk


def get_or_create_collection(chroma_path: str, collection_name: str, reset: bool = False) -> chromadb.Collection:
    print(f"ChromaDB collection at: ./{chroma_path}")
    client = chromadb.PersistentClient(path=chroma_path)
    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(collection: chromadb.Collection, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
    ids = [
        f"{chunk.metadata['doc_title']}_{chunk.metadata['chunk_index']}"
        for chunk in chunks
    ]
    documents = [chunk.content for chunk in chunks]
    metadatas = [_serialize_metadata(chunk.metadata) for chunk in chunks]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def _serialize_metadata(metadata: dict) -> dict:
    return {k: (str(v) if v is None else v) for k, v in metadata.items()}
