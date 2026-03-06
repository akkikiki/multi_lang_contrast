"""
Compare baseline vs contrastive on JamC-QA - show which examples each approach gets right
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
        except Exception as e:
            await asyncio.sleep(2)
            continue
    return ""


def extract_answer(response, correct_idx):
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

    return predicted_idx == correct_idx, predicted_idx


async def evaluate_jamcqa_async(n_samples=10, contrastive=True):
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
            response = await query_server_with_retry(
                session, prompt, contrastive_enabled=contrastive
            )
            is_correct, predicted = extract_answer(response, correct_idx)
            return is_correct, response, predicted

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            bounded_query(session, prompt, correct_idx)
            for prompt, correct_idx in zip(prompts, correct_indices)
        ]

        results = []
        for f in tqdm(
            asyncio.as_completed(tasks),
            total=total,
            desc=f"{'Contrastive' if contrastive else 'Baseline'}",
        ):
            result = await f
            results.append(result)

    correct = sum(r[0] for r in results)
    accuracy = correct / total if total > 0 else 0

    return {
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "results": [
            {
                "question": questions[i],
                "options": options_list[i],
                "correct_idx": correct_indices[i],
                "predicted": results[i][2],
                "response": results[i][1][:200],
                "is_correct": results[i][0],
            }
            for i in range(total)
        ],
    }


def run_evaluation(n_samples=20):
    print(f"Running baseline evaluation...")
    baseline_results = asyncio.run(
        evaluate_jamcqa_async(n_samples=n_samples, contrastive=False)
    )

    print(f"\nRunning contrastive evaluation...")
    contrastive_results = asyncio.run(
        evaluate_jamcqa_async(n_samples=n_samples, contrastive=True)
    )

    print("\n" + "=" * 80)
    print("BASELINE RESULTS (JA-only)")
    print("=" * 80)
    for i, r in enumerate(baseline_results["results"]):
        status = "✓" if r["is_correct"] else "✗"
        print(f"{status} [{i}] Q: {r['question'][:60]}...")
        print(f"    Correct: {r['correct_idx']}, Predicted: {r['predicted']}")

    print(
        f"\nAccuracy: {baseline_results['accuracy']:.4f} ({baseline_results['correct']}/{baseline_results['total']})"
    )

    print("\n" + "=" * 80)
    print("CONTRASTIVE RESULTS (JA-EN)")
    print("=" * 80)
    for i, r in enumerate(contrastive_results["results"]):
        status = "✓" if r["is_correct"] else "✗"
        print(f"{status} [{i}] Q: {r['question'][:60]}...")
        print(f"    Correct: {r['correct_idx']}, Predicted: {r['predicted']}")

    print(
        f"\nAccuracy: {contrastive_results['accuracy']:.4f} ({contrastive_results['correct']}/{contrastive_results['total']})"
    )

    print("\n" + "=" * 80)
    print("COMPARISON")
    print("=" * 80)

    baseline_correct = set(
        i for i, r in enumerate(baseline_results["results"]) if r["is_correct"]
    )
    contrastive_correct = set(
        i for i, r in enumerate(contrastive_results["results"]) if r["is_correct"]
    )

    both = baseline_correct & contrastive_correct
    baseline_only = baseline_correct - contrastive_correct
    contrastive_only = contrastive_correct - baseline_correct
    neither = set(range(n_samples)) - baseline_correct - contrastive_correct

    print(f"\nBoth correct ({len(both)}): {sorted(both)}")
    print(f"Baseline only ({len(baseline_only)}): {sorted(baseline_only)}")
    print(f"Contrastive only ({len(contrastive_only)}): {sorted(contrastive_only)}")
    print(f"Neither correct ({len(neither)}): {sorted(neither)}")

    print("\n" + "=" * 80)
    print("DETAILED BREAKDOWN")
    print("=" * 80)

    for i in range(n_samples):
        b_ok = "✓" if i in baseline_correct else "✗"
        c_ok = "✓" if i in contrastive_correct else "✗"
        q = baseline_results["results"][i]["question"][:50]
        print(f"[{i}] B:{b_ok} C:{c_ok} | {q}...")


if __name__ == "__main__":
    import sys

    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    run_evaluation(n_samples)
