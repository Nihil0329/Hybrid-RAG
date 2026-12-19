
import asyncio
from collections import deque
import os
from dotenv import load_dotenv
from google import genai

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

load_dotenv()


def _attach_rpm_limiter(llm, max_calls: int = 8, period: float = 62.0) -> None:
    """Pace async LLM judge calls within a sliding time window to avoid free-tier 429s."""
    orig_agenerate = llm.agenerate
    lock = asyncio.Lock()
    timestamps: deque[float] = deque()

    async def paced_agenerate(prompt, response_model):
        loop = asyncio.get_running_loop()
        while True:
            async with lock:
                now = loop.time()
                while timestamps and now - timestamps[0] >= period:
                    timestamps.popleft()
                if len(timestamps) < max_calls:
                    timestamps.append(now)
                    break
                wait_for = period - (now - timestamps[0]) + 0.1
            await asyncio.sleep(wait_for)
        return await orig_agenerate(prompt, response_model)

    llm.agenerate = paced_agenerate


def create_evaluators():

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")
    embedding_model = os.getenv(
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-001"
    )

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    if not model:
        raise RuntimeError("GEMINI_MODEL is missing in .env")

    # Initialize Gemini client
    client = genai.Client(api_key=api_key)

    # Gemini LLM as evaluation judge
    judge_llm = llm_factory(
        model,
        provider="google",
        client=client
    )
    _attach_rpm_limiter(judge_llm)

    # Gemini embeddings
    judge_embeddings = GoogleEmbeddings(
        client=client,
        model=embedding_model
    )

    # Initialize evaluation metrics
    metrics = {
        "faithfulness": Faithfulness(
            llm=judge_llm
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=judge_llm,
            embeddings=judge_embeddings
        ),

        "context_precision": ContextPrecision(
            llm=judge_llm
        ),

        "context_recall": ContextRecall(
            llm=judge_llm
        )
    }

    return metrics
