from functools import lru_cache
from typing import List, Optional
from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph
from retrieval.generator import Answer, PromptMessages, generate, build_prompt
from retrieval.retriever import RetrievedChunk, search
from ingestion.embeddings import load_embedding_model
from ingestion.vector_store import get_or_create_collection as load_collection

class RAGState(TypedDict):
    query: str
    retrieved_chunks: List[RetrievedChunk]
    prompt: Optional[PromptMessages]
    answer: Optional[Answer]
    error: str
    
def _route_after_retrieve(state: RAGState) -> str:
    if state.get("error"):
        return END
    return "build_prompt_node"


@lru_cache(maxsize=1)
def build_rag_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve_node", retrieve_node)
    graph.add_node("build_prompt_node", build_prompt_node)
    graph.add_node("generate_node", generate_node)

    graph.add_edge(START, "retrieve_node")
    graph.add_conditional_edges("retrieve_node", _route_after_retrieve)
    graph.add_edge("build_prompt_node", "generate_node")
    graph.add_edge("generate_node", END)

    return graph.compile()

def process_query_with_context(query: str) -> tuple[Answer, List[RetrievedChunk]]:
    rag_graph = build_rag_graph()
    initial_state: dict = {
        "query": query,
        "retrieved_chunks": [],
        "prompt": None,
        "answer": None,
        "error": "",
    }
    final_state = rag_graph.invoke(initial_state)

    if final_state.get("error"):
        raise RuntimeError(final_state["error"])

    answer = final_state["answer"]
    if answer is None:
        raise RuntimeError("RAG pipeline completed without generating an answer.")

    return answer, final_state["retrieved_chunks"]


def process_query(query: str) -> Answer:
    answer, _ = process_query_with_context(query)
    return answer

@lru_cache(maxsize=4)
def _get_cached_collection(chroma_path: str, collection_name: str):
    return load_collection(chroma_path, collection_name)


def retrieve_node(state: RAGState) -> dict:
    try:
        collection = _get_cached_collection("chroma_data", "rag_docs")
        model = load_embedding_model("all-MiniLM-L6-v2")
        chunks = search(state["query"], collection, model, 5)
        return {"retrieved_chunks": chunks}
    except Exception as exc:
        return {"error": f"Retrieval failed: {exc}"}


def build_prompt_node(state: RAGState) -> dict:
    try:
        prompt = build_prompt(state["query"], state["retrieved_chunks"])
        return {"prompt": prompt}
    except Exception as exc:
        return {"error": f"Prompt build failed: {exc}"}


def generate_node(state: RAGState) -> dict:
    try:
        answer = generate(state["prompt"], state["query"], len(state["retrieved_chunks"]))
        return {"answer": answer}
    except Exception as exc:
        return {"error": f"Generation failed: {exc}"}
