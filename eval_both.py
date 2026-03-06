"""
Evaluate both baseline and contrastive in a single run using return_both
"""

import asyncio
import aiohttp
import json
from datasets import load_dataset
from tqdm import tqdm

SERVER_URL = "http://localhost:8080/v1/chat/completions"
MAX_CONCURRENT = 1
MAX_RETRIES = 3


async def query_server_with_retry(session, prompt, temperature=0.0, max_tokens=50):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "return_both": True,
    }

    for attempt in range(MAX_RETRIES):
        try:
            async with session.post(
                SERVER_URL, json=payload, timeout=aiohttp.ClientTimeout(total=300)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    content = data["choices"][0]["message"]["content"]
                    return content["baseline"], content["contrastive"]
                elif response.status == 500:
                    await asyncio.sleep(2)
                    continue
        except Exception as e:
            await asyncio.sleep(2)
            continue

    return "", ""


def extract_answer(response, correct_idx):
    # First try to find answer in the response
    response_upper = response.upper()

    # Look for patterns like "A:", "A)", "A.", "answer: A", etc.
    import re

    patterns = [
        r"[:：]\s*([ABCD])",
        r"([ABCD])[\s\)\.\:]",
        r"answer[:：]\s*([ABCD])",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, response_upper)
        if matches:
            # Get the first match
            letter = matches[0]
            predicted_idx = ord(letter) - ord("A")
            print(
                f"    Matched pattern '{pattern}': letter={letter}, predicted_idx={predicted_idx}, correct={correct_idx}"
            )
            return predicted_idx == correct_idx

    # Fallback: look for just A/B/C/D
    for letter in ["A", "B", "C", "D"]:
        if letter in response_upper:
            idx = response_upper.find(letter)
            # Check it's near the start (first 50 chars)
            if idx >= 0 and idx < 50:
                predicted_idx = ord(letter) - ord("A")
                print(
                    f"    Fallback: letter={letter}, predicted_idx={predicted_idx}, correct={correct_idx}"
                )
                return predicted_idx == correct_idx

    print(f"    No answer found! Response: {response[:100]}")

    return False


async def evaluate_jamcqa_async(n_samples=10):
    dataset = load_dataset("sbintuitions/JamC-QA")
    test_data = dataset["test"]

    total = min(n_samples, len(test_data))

    prompts = []
    correct_indices = []
    questions = []
    options_list = []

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
        questions.append(question)
        options_list.append(options)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async def bounded_query(session, prompt, correct_idx):
        async with semaphore:
            baseline, contrastive = await query_server_with_retry(session, prompt)
            baseline_correct = extract_answer(baseline, correct_idx)
            contrastive_correct = extract_answer(contrastive, correct_idx)
            return baseline_correct, contrastive_correct, baseline, contrastive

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
            print(f"  Baseline: {result[2][:100]}...")
            print(f"  Contrastive: {result[3][:100]}...")

    baseline_correct = sum(r[0] for r in results)
    contrastive_correct = sum(r[1] for r in results)

    baseline_acc = baseline_correct / total
    contrastive_acc = contrastive_correct / total

    print(f"\n=== Results ===")
    print(f"Baseline: {baseline_acc:.4f} ({baseline_correct}/{total})")
    print(f"Contrastive: {contrastive_acc:.4f} ({contrastive_correct}/{total})")

    baseline_correct_set = set(i for i, r in enumerate(results) if r[0])
    contrastive_correct_set = set(i for i, r in enumerate(results) if r[1])

    both = baseline_correct_set & contrastive_correct_set
    baseline_only = baseline_correct_set - contrastive_correct_set
    contrastive_only = contrastive_correct_set - baseline_correct_set
    neither = set(range(total)) - baseline_correct_set - contrastive_correct_set

    print(f"\nBoth correct ({len(both)}): {sorted(both)}")
    print(f"Baseline only ({len(baseline_only)}): {sorted(baseline_only)}")
    print(f"Contrastive only ({len(contrastive_only)}): {sorted(contrastive_only)}")
    print(f"Neither correct ({len(neither)}): {sorted(neither)}")


def evaluate_jamcqa(n_samples=10):
    return asyncio.run(evaluate_jamcqa_async(n_samples))


if __name__ == "__main__":
    import sys

    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"Running evaluation: n_samples={n_samples}")
    evaluate_jamcqa(n_samples=n_samples)
