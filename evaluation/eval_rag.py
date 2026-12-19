import json
import asyncio
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from evaluation.evaluator import create_evaluators


def load_questions():

    path = Path(__file__).resolve().with_name("questions.json")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def run_rag(question):

    from retrieval.pipeline import process_query_with_context

    answer, documents = process_query_with_context(question)

    return answer.text, documents


def extract_contexts(documents):

    contexts = []

    for doc in documents:

        if hasattr(doc, "content"):
            contexts.append(doc.content)

        elif hasattr(doc, "page_content"):
            contexts.append(doc.page_content)

        else:
            contexts.append(str(doc))

    return contexts


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(code in msg for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


async def score_with_retry(metric, metric_sample: dict, max_attempts: int = 5):
    for attempt in range(max_attempts):
        try:
            return await metric.ascore(**metric_sample)
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt == max_attempts - 1:
                raise
            delay = min(15 * (attempt + 1), 60)
            print(f"Rate-limited/transient error ({type(exc).__name__}), retrying in {delay}s...")
            await asyncio.sleep(delay)


async def evaluate():

    questions = load_questions()

    if not questions:
        raise ValueError("No evaluation questions found.")

    metrics = create_evaluators()

    scores = {name: [] for name in metrics}

    for index, item in enumerate(questions, start=1):

        question = item["question"]
        reference = item["ground_truth"]

        print(f"\nEvaluating question {index}/{len(questions)}")
        print(f"Question: {question}")

        answer, documents = run_rag(question)

        contexts = extract_contexts(documents)

        if not contexts:
            print("Warning: No documents retrieved.")

        sample = {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": reference
        }

        metric_fields = {
            "faithfulness": ("user_input", "response", "retrieved_contexts"),
            "answer_relevancy": ("user_input", "response"),
            "context_precision": ("user_input", "reference", "retrieved_contexts"),
            "context_recall": ("user_input", "retrieved_contexts", "reference"),
        }

        semaphore = asyncio.Semaphore(2)

        async def _eval_metric(name, metric):
            async with semaphore:
                try:
                    metric_sample = {
                        field: sample[field]
                        for field in metric_fields[name]
                    }
                    result = await score_with_retry(metric, metric_sample)
                    return name, result.value, None
                except Exception as error:
                    return name, None, error

        results = await asyncio.gather(
            *(_eval_metric(name, metric) for name, metric in metrics.items())
        )

        for name, score, error in results:
            if error is not None:
                print(f"{name} failed: {error}")
            else:
                scores[name].append(score)
                print(f"{name}: {score:.4f}")

    print("\n========== FINAL RAGAS RESULTS ==========")

    for name, values in scores.items():

        if values:
            average = sum(values) / len(values)
            print(f"{name}: {average:.4f}")
        else:
            print(f"{name}: No successful evaluations")

    print("=========================================")


if __name__ == "__main__":
    asyncio.run(evaluate())
