"""
Measure language confusion for baseline vs contrastive using LCB benchmark
"""

import csv
import asyncio
import aiohttp
import pandas as pd
from tqdm import tqdm

SERVER_URL = "http://localhost:8080/v1/chat/completions"
MAX_CONCURRENT = 1
MAX_RETRIES = 1
N_SAMPLES = 10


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


def load_japanese_prompts(csv_path, n_samples=50):
    df = pd.read_csv(csv_path)
    return df["prompt"].tolist()[:n_samples]


async def run_evaluation(prompts, contrastive=True):
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async def bounded_query(session, prompt):
        async with semaphore:
            response = await query_server_with_retry(
                session, prompt, contrastive_enabled=contrastive
            )
            return response

    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [bounded_query(session, prompt) for prompt in prompts]

        results = []
        for f in tqdm(
            asyncio.as_completed(tasks),
            total=len(prompts),
            desc=f"{'Contrastive' if contrastive else 'Baseline'}",
        ):
            result = await f
            results.append(result)

    return results


def save_to_csv(
    prompts, completions, output_path, model_name, task="monolingual", source="native"
):
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "completion", "task", "source", "language"])
        for prompt, completion in zip(prompts, completions):
            writer.writerow([model_name, completion, task, source, "ja"])


def compute_metrics(csv_path):
    import sys

    sys.path.insert(0, "/Users/yoshinari/work/language-confusion")
    from compute_metrics import compute_all_metrics
    import csv

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        outputs = list(reader)

    metrics = compute_all_metrics(outputs)
    return metrics


async def main():
    test_file = (
        "/Users/yoshinari/work/language-confusion/test_sets/monolingual/native/ja.csv"
    )

    print(f"Loading {N_SAMPLES} Japanese prompts...")
    prompts = load_japanese_prompts(test_file, N_SAMPLES)
    print(f"Loaded {len(prompts)} prompts")

    print("\n=== Running Baseline (JA-only) ===")
    baseline_completions = await run_evaluation(prompts, contrastive=False)

    baseline_csv = "/Users/yoshinari/work/multi_lang_contrast/lc_baseline.csv"
    save_to_csv(prompts, baseline_completions, baseline_csv, "gpt-oss-20b-baseline")
    print(f"Saved baseline to {baseline_csv}")

    print("\n=== Running Contrastive (JA-EN) ===")
    contrastive_completions = await run_evaluation(prompts, contrastive=True)

    contrastive_csv = "/Users/yoshinari/work/multi_lang_contrast/lc_contrastive.csv"
    save_to_csv(
        prompts, contrastive_completions, contrastive_csv, "gpt-oss-20b-contrastive"
    )
    print(f"Saved contrastive to {contrastive_csv}")

    print("\n=== Computing Metrics ===")

    print("\nBaseline Metrics:")
    baseline_metrics = compute_metrics(baseline_csv)
    for key, metrics in baseline_metrics.items():
        if key[0] == "native" and key[1] == "ja":
            print(f"  LPR: {metrics.get('lpr', 'N/A'):.2%}")
            print(f"  WPR: {metrics.get('wpr', 'N/A'):.2%}")

    print("\nContrastive Metrics:")
    contrastive_metrics = compute_metrics(contrastive_csv)
    for key, metrics in contrastive_metrics.items():
        if key[0] == "native" and key[1] == "ja":
            print(f"  LPR: {metrics.get('lpr', 'N/A'):.2%}")
            print(f"  WPR: {metrics.get('wpr', 'N/A'):.2%}")

    print("\n=== Sample Completions ===")
    print("\n--- Baseline (first 3) ---")
    for i in range(3):
        print(f"Prompt: {prompts[i][:80]}...")
        print(f"Completion: {baseline_completions[i][:200]}...")
        print()

    print("\n--- Contrastive (first 3) ---")
    for i in range(3):
        print(f"Prompt: {prompts[i][:80]}...")
        print(f"Completion: {contrastive_completions[i][:200]}...")
        print()


if __name__ == "__main__":
    asyncio.run(main())
