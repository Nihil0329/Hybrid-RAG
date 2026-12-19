import re
from dataclasses import dataclass
from typing import List
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "will", "with",
})


def _tokenize(text: str) -> List[str]:
    """Tokenize text into normalized alphanumeric terms, removing common stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized: List[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        normalized.append(tok)
    return normalized


@dataclass
class RetrievedChunk:
    content: str
    metadata: dict
    score: float
    rank: int


def hybrid_search(
    query: str,
    collection: chromadb.Collection,
    model: SentenceTransformer,
    top_k: int,
) -> List[RetrievedChunk]:

    # Fetch all documents to build the BM25 corpus
    all_docs = collection.get(include=["documents", "metadatas"])
    documents: List[str] = all_docs["documents"]
    metadatas: List[dict] = all_docs["metadatas"]
    ids: List[str] = all_docs["ids"]

    if not documents:
        return []

    # BM25 keyword search (using normalized tokens)
    tokenized_corpus = [_tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = _tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens) if query_tokens else [0.0] * len(documents)
    bm25_ranked = [
        i for i in sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        if bm25_scores[i] > 0
    ]

    print(f"BM25 TOP {top_k} (keyword match)")
    for i, corpus_idx in enumerate(bm25_ranked[:top_k]):
        meta = metadatas[corpus_idx]
        section = meta.get("section_title", meta.get("strategy", "?"))
        score = round(bm25_scores[corpus_idx], 4)
        print(f"  #{i+1}  score={score:<8} section={section}")
        print(f"{'-' * 50}")

    # Fetch a generous candidate pool from vector search before reranking
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    n_results = min(max(top_k * 3, 10), len(documents))
    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    vector_ids: List[str] = vector_results["ids"][0]
    vector_distances: List[float] = vector_results["distances"][0]

    # Build lookup maps
    id_to_index = {doc_id: i for i, doc_id in enumerate(ids)}

    print(f"\n{'-' * 50}")
    print(f"VECTOR TOP {top_k} (semantic similarity)")
    for i, (vid, dist) in enumerate(zip(vector_ids[:top_k], vector_distances[:top_k])):
        idx = id_to_index.get(vid, -1)
        meta = metadatas[idx] if idx >= 0 else {}
        section = meta.get("section_title", meta.get("strategy", "?"))
        print(f"  #{i+1}  dist={round(dist, 4):<8} section={section}")
        print(f"{'-' * 50}")

    # Reciprocal Rank Fusion (only positive BM25 matches + retrieved vector candidates)
    rrf_scores: dict[str, float] = {}
    for rank, corpus_idx in enumerate(bm25_ranked[:n_results]):
        doc_id = ids[corpus_idx]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rank + 60)

    vector_dist_map = {vid: dist for vid, dist in zip(vector_ids, vector_distances)}
    for rank, vid in enumerate(vector_ids):
        rrf_scores[vid] = rrf_scores.get(vid, 0.0) + 1.25 / (rank + 60)

    # Rerank candidates combining RRF, semantic similarity, query-term coverage, and section-title match
    query_token_set = set(query_tokens)
    max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
    reranked_scores: dict[str, float] = {}

    for doc_id, rrf in rrf_scores.items():
        idx = id_to_index[doc_id]
        doc_tokens = set(tokenized_corpus[idx])
        meta = metadatas[idx]
        title_text = f"{meta.get('section_title', '')} {meta.get('subsection_title', '')}"
        title_tokens = set(_tokenize(title_text))

        norm_rrf = rrf / max_rrf if max_rrf > 0 else 0.0
        cosine_sim = max(0.0, 1.0 - vector_dist_map.get(doc_id, 1.0))
        term_coverage = (
            len(query_token_set & doc_tokens) / len(query_token_set)
            if query_token_set else 0.0
        )
        title_coverage = (
            len(query_token_set & title_tokens) / len(query_token_set)
            if query_token_set else 0.0
        )

        reranked_scores[doc_id] = (
            0.45 * norm_rrf
            + 0.30 * cosine_sim
            + 0.15 * term_coverage
            + 0.10 * title_coverage
        )

    # Sort candidates by reranked score and apply relevance gating beyond min_k
    candidate_ids = sorted(reranked_scores, key=lambda d: reranked_scores[d], reverse=True)
    min_k = min(3, top_k)
    best_score = reranked_scores[candidate_ids[0]] if candidate_ids else 0.0

    selected_ids: List[str] = []
    for rank, doc_id in enumerate(candidate_ids[:top_k]):
        score = reranked_scores[doc_id]
        dist = vector_dist_map.get(doc_id, 1.0)
        # Always keep top min_k; include extra slots up to top_k only if genuinely relevant
        if rank < min_k or (score >= best_score * 0.65 and dist <= 0.78):
            selected_ids.append(doc_id)

    print(f"{'-' * 50}")
    print(f"AFTER RERANK — {len(selected_ids)} chunks sent to LLM (top_k={top_k})")
    chunks: List[RetrievedChunk] = []
    for rank, doc_id in enumerate(selected_ids):
        idx = id_to_index[doc_id]
        meta = metadatas[idx]
        section = meta.get("section_title", meta.get("strategy", "?"))
        rerank_score = round(reranked_scores[doc_id], 6)
        print(f"  #{rank+1}  score={rerank_score:<10} section={section}")
        print(f"{'-' * 50}")

        chunks.append(RetrievedChunk(
            content=documents[idx],
            metadata=meta,
            score=reranked_scores[doc_id],
            rank=rank + 1,
        ))
    return chunks


def semantic_search(
    query: str,
    collection: chromadb.Collection,
    model: SentenceTransformer,
    top_k: int,
) -> List[RetrievedChunk]:
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks: List[RetrievedChunk] = []
    for rank, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        chunks.append(RetrievedChunk(
            content=doc,
            metadata=meta,
            score=dist,
            rank=rank + 1,
        ))

    return chunks


# Export search as hybrid_search by default
search = hybrid_search
