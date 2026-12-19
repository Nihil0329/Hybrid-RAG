from functools import lru_cache
import os
import re
import time
from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types

from retrieval.retriever import RetrievedChunk

load_dotenv()


@dataclass
class Answer:
    text: str
    citations: List[str]
    query: str
    chunks_used: int


@dataclass
class PromptMessages:
    system: str
    user: str


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc)
    if "GenerateRequestsPerDay" in msg:
        return False
    return any(code in msg for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


@lru_cache(maxsize=2)
def _get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def generate(prompt: PromptMessages, query: str, chunks_used: int) -> Answer:
    # Initialize Google GenAI client
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    client = _get_genai_client(api_key)

    last_exc: Exception | None = None
    response = None
    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL"),
                contents=prompt.user,
                config=types.GenerateContentConfig(
                    system_instruction=prompt.system,
                    temperature=0.0,
                    max_output_tokens=2048,
                ),
            )
            break
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_error(exc) or attempt == 4:
                raise
            delay = min(5 * (2 ** attempt), 60)
            time.sleep(delay)

    if response is None and last_exc is not None:
        raise last_exc

    # response.text is the simple text content returned by the client
    text = getattr(response, "text", None) or ""
    citations = re.findall(r'\[Source: .+?, Section: .+?\]', text)

    return Answer(
        text=text,
        citations=citations,
        query=query,
        chunks_used=chunks_used,
    )


def build_prompt(query: str, chunks: List[RetrievedChunk]) -> PromptMessages:
    system = (
        "You are a precise technical documentation assistant.\n\n"
        "Answer the user's question directly and completely using ONLY the facts "
        "explicitly stated in the provided document chunks.\n\n"
        "Guidelines for high relevance and faithfulness:\n"
        "1. Answer the exact question asked in the first sentence. Do not include "
        "introductory filler such as 'Based on the provided documentation...'.\n"
        "2. Include ONLY facts that directly answer the question; omit unrelated "
        "details from the chunks.\n"
        "3. Do not infer, extrapolate, or use external knowledge.\n"
        "4. If the answer is not present in the chunks, respond solely with:\n"
        "'I could not find an answer to this question in the provided documentation.'\n"
        "5. Place the citation at the end of each factual sentence or bullet using "
        "this exact format: [Source: <doc_title>, Section: <section_title>]"
    )

    user_parts = ["--- Retrieved Documentation ---\n"]
    for chunk in chunks:
        doc_title = chunk.metadata.get("doc_title", "Unknown")
        section_title = chunk.metadata.get("section_title", "Unknown")
        user_parts.append(f"[Chunk {chunk.rank} - {doc_title} | {section_title}]")
        user_parts.append(chunk.content)
        user_parts.append("")

    user_parts.append("---")
    user_parts.append(f"Question: {query}")

    return PromptMessages(
        system=system,
        user="\n".join(user_parts),
    )
