"""
Compare contrastive vs non-contrastive (baseline) generation
"""

from mlx_lm import load, generate
import mlx.core as mx
import numpy as np
import json

MODEL_PATH = "mlx-community/gpt-oss-20b-MXFP4-Q8"


def sample_from_contrastive_diff(probs_ja, probs_en, temperature=0.7, threshold=0.01):
    diff = probs_ja - probs_en
    diff = np.where(diff > threshold, diff, 0)
    if diff.sum() == 0:
        diff = probs_ja
    if temperature != 1.0:
        diff = diff ** (1.0 / temperature)
    diff = diff / diff.sum()
    return int(np.random.choice(len(diff), p=diff))


def contrastive_generate(
    prompt_ja,
    prompt_en,
    model,
    tokenizer,
    max_tokens=100,
    temperature=0.7,
    threshold=0.01,
):
    tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
    tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

    generated = []

    for step in range(max_tokens):
        input_ja = mx.array([list(tokens_ja)])
        logits_ja = model(input_ja)
        probs_ja = np.array(mx.softmax(logits_ja[0, -1, :].astype(mx.float32)))

        input_en = mx.array([list(tokens_en)])
        logits_en = model(input_en)
        probs_en = np.array(mx.softmax(logits_en[0, -1, :].astype(mx.float32)))

        next_token = sample_from_contrastive_diff(
            probs_ja, probs_en, temperature, threshold
        )

        if next_token == tokenizer.eos_token_id:
            break

        generated.append(next_token)
        tokens_ja.append(next_token)
        tokens_en.append(next_token)

    return tokenizer.decode(generated)


def main():
    model, tokenizer = load(MODEL_PATH)

    prompt_ja = "System: Generate in Japanese\n\nWrite a short story."
    prompt_en = "System: Generate in English\n\nWrite a short story."

    print("=" * 60)
    print("NON-CONTRASTIVE (Baseline) - Japanese prompt")
    print("=" * 60)
    baseline_ja = generate(model, tokenizer, prompt=prompt_ja, max_tokens=100)
    print(baseline_ja[:300])

    print("\n" + "=" * 60)
    print("NON-CONTRASTIVE (Baseline) - English prompt")
    print("=" * 60)
    baseline_en = generate(model, tokenizer, prompt=prompt_en, max_tokens=100)
    print(baseline_en[:300])

    print("\n" + "=" * 60)
    print("CONTRASTIVE DECODING (Japanese - English)")
    print("=" * 60)
    contrastive = contrastive_generate(
        prompt_ja, prompt_en, model, tokenizer, max_tokens=100
    )
    print(contrastive[:300])

    results = {
        "baseline_japanese": baseline_ja,
        "baseline_english": baseline_en,
        "contrastive": contrastive,
    }

    with open("comparison_output.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n\nSaved to comparison_output.json")


if __name__ == "__main__":
    main()
