from ingestion.chunker import split_by_headers
from ingestion.embeddings import embed_chunks, load_embedding_model
from ingestion.loader import get_dataset
from ingestion.vector_store import get_or_create_collection, upsert_chunks
from retrieval.user_query import run_query

def main():
    max_words = 400
    embedding_model = "all-MiniLM-L6-v2"
    
    # ---- Ingestion ---- #
    #Read the document(loader.py)
    dataset = get_dataset()
    
    #Chunk the file(chunker.py)
    chunks = split_by_headers(dataset, max_words, doc_title="payflow-api.txt")
    
    #Load embedding model(embeddings.py)
    model = load_embedding_model(embedding_model)
    #Embed all chunks in one batch(embeddings.py)
    embeddings = embed_chunks(chunks, model)
    
    #Reset and recreate ChromaDB collection to avoid stale chunks(vector_store.py)
    collection = get_or_create_collection("chroma_data", "rag_docs", reset=True)
    #Upsert all chunks with their embeddings(vector_store.py)
    upsert_chunks(collection, chunks, embeddings)
    
    # ---- Retrieval ---- #
    query = input("Enter the question: ")
    run_query(query)

if __name__ == "__main__":
    main()
    