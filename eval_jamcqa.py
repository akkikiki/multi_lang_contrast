"""
Simple JamC-QA evaluation using our FastAPI server with concurrent requests
"""

import asyncio
import aiohttp
import json
from datasets import load_dataset
from tqdm import tqdm

SERVER_URL = "http://localhost:8080/v1/chat/completions"
MAX_CONCURRENT = 1
MAX_RETRIES = 3


async def query_server_with_retry(
    session, prompt, contrastive_enabled=True, temperature=0.0, max_tokens=50
):
    """Query our FastAPI server with retry logic"""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "contrastive_enabled": contrastive_enabled,
    }

    for attempt in range(MAX_RETRIES):
        try:
            async with session.post(
                SERVER_URL, json=payload, timeout=aiohttp.ClientTimeout(total=300)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return data["choices"][0]["message"]["content"]
                elif response.status == 500:
                    await asyncio.sleep(2)
                    continue
                else:
                    await asyncio.sleep(1)
                    continue
        except Exception as e:
            await asyncio.sleep(2)
            continue

    return ""


def extract_answer(response, correct_idx):
    """Extract predicted answer from response"""
    predicted_idx = None
    response_clean = response.replace(" ", "").replace("\n", "").upper()

    for j, letter in enumerate(["A", "B", "C", "D"]):
        patterns = [f"{letter})", f"{letter}.", f" {letter}", f"\n{letter}"]
        for pattern in patterns:
            idx = response_clean.find(pattern)
            if idx >= 0:
                if predicted_idx is None or idx < predicted_idx[0]:
                    predicted_idx = (idx, j)

    if predicted_idx:
        predicted_idx = predicted_idx[1]
    else:
        predicted_idx = None

    return predicted_idx == correct_idx


async def evaluate_jamcqa_async(n_samples=10, contrastive=True):
    """Evaluate on JamC-QA dataset with concurrent requests"""
    print(f"Loading JamC-QA dataset...")
    dataset = load_dataset("sbintuitions/JamC-QA")
    test_data = dataset["test"]

    total = min(n_samples, len(test_data))
    correct = 0

    prompts = []
    correct_indices = []

    for i in range(total):
        item = test_data[i]
        question = item["question"]
        options = [item["choice0"], item["choice1"], item["choice2"], item["choice3"]]
        correct_idx = item["answer_index"]

        prompt = f"""Q: {question}

Choices:
A) {options[0]}
B) {options[1]}
C) {options[2]}
D) {options[3]}

Answer: """

        prompts.append(prompt)
        correct_indices.append(correct_idx)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async def bounded_query(session, prompt, correct_idx):
        async with semaphore:
            response = await query_server_with_retry(
                session, prompt, contrastive_enabled=contrastive
            )
            is_correct = extract_answer(response, correct_idx)
            return is_correct

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            bounded_query(session, prompt, correct_idx)
            for prompt, correct_idx in zip(prompts, correct_indices)
        ]

        results = []
        for f in tqdm(asyncio.as_completed(tasks), total=total, desc="Evaluating"):
            result = await f
            results.append(result)

    correct = sum(results)
    accuracy = correct / total if total > 0 else 0
    print(f"\n=== Results ===")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    return accuracy


def evaluate_jamcqa(n_samples=10, contrastive=True):
    """Sync wrapper"""
    return asyncio.run(evaluate_jamcqa_async(n_samples, contrastive))


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "contrastive"
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    contrastive = mode == "contrastive"
    print(
        f"Running evaluation: mode={mode}, n_samples={n_samples}, max_concurrent={MAX_CONCURRENT}"
    )

    evaluate_jamcqa(n_samples=n_samples, contrastive=contrastive)
