# Hybrid RAG with BM25, Vector Search & Reciprocal Rank Fusion

A Hybrid Retrieval-Augmented Generation project for answering questions about the PayFlow API documentation.

## Features

- Markdown header-based document chunking
- Sentence-Transformer embeddings
- Persistent ChromaDB vector storage
- Hybrid BM25 keyword and vector retrieval
- Reciprocal Rank Fusion reranking
- Gemini answer generation with source citations
- RAGAS evaluation for retrieval and answer quality

## Prerequisites

- Python 3.10 or newer
- A Google Gemini API key

## Installation

Open PowerShell in the project directory and run:

```powershell
cd D:\hybrid-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_gemini_model
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

## Run the Application

```powershell
python main.py
```

Enter a question at the prompt. The application loads the documentation, rebuilds the ChromaDB collection, retrieves relevant chunks, and generates a cited answer.

Example:

```text
Enter the question: How does authentication work in Payflow API?
```

## Run Evaluation

```powershell
python evaluation\eval_rag.py
```

The evaluator loads questions and ground-truth answers from `evaluation/questions.json`, runs the RAG pipeline, and reports:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall

## Source Overview

- `main.py`: Application entry point; loads, chunks, embeds, and indexes the documentation.
- `dataset/payflow-api.txt`: PayFlow API source documentation.
- `ingestion/loader.py`: Reads the source dataset.
- `ingestion/chunker.py`: Splits Markdown by headers and limits chunk size.
- `ingestion/embeddings.py`: Generates normalized embeddings with `all-MiniLM-L6-v2`.
- `ingestion/vector_store.py`: Creates, resets, and updates the ChromaDB collection.
- `retrieval/retriever.py`: Performs BM25 search, vector search, reranking, and relevance gating.
- `retrieval/pipeline.py`: LangGraph pipeline for retrieval, prompt construction, and answer generation.
- `retrieval/generator.py`: Builds prompts, calls Gemini, handles retries, and extracts citations.
- `retrieval/user_query.py`: Formats and prints query results.
- `evaluation/eval_rag.py`: Runs RAGAS evaluation over the configured questions.
- `evaluation/evaluator.py`: Creates the Gemini LLM and RAGAS metric evaluators.
