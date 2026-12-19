from retrieval.pipeline import process_query

def run_query(query: str):
    """Run the full RAG pipeline for a given query and print formatted output."""
    answer = process_query(query)

    width = 50
    print(f"{'-' * width}")
    print("ANSWER")
    print(answer.text)
    print(f"{'-' * width}")

    print(f"\n{'-' * width}")
    print("CITATIONS")
    if answer.citations:
        for citation in answer.citations:
            print(f"  {citation}")
    else:
        print("  No citations found.")
    print(f"\n{'-' * width}")

    print(f"\n{'-' * width}")
    print("CHUNKS USED")
    print(f"  {answer.chunks_used} chunks retrieved")
    print(f"{'-' * width}\n")