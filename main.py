"""
Contrastive Decoding Implementation
===================================
Generates text by favoring tokens that are more likely under one model vs another.
In this case: Japanese prompt vs English prompt.

The key insight from our debugging:
- At each step, compute P(token | Japanese prompt) - P(token | English prompt)
- Only sample from tokens where diff > threshold (favoring Japanese)
- This forces the model to generate in the target language
"""

from mlx_lm import load
import mlx.core as mx
import numpy as np
import json

MODEL_PATH = "mlx-community/gpt-oss-20b-MXFP4-Q8"


def sample_from_contrastive_diff(probs_ja, probs_en, temperature=0.7, threshold=0.01):
    """
    Sample from tokens where P(ja) > P(en) by at least `threshold`.

    Args:
        probs_ja: Probability distribution from Japanese prompt
        probs_en: Probability distribution from English prompt
        temperature: Sampling temperature (lower = more deterministic)
        threshold: Only sample tokens where diff > threshold

    Returns:
        Sampled token ID
    """
    diff = probs_ja - probs_en

    # Only keep tokens where Japanese > English by threshold
    diff = np.where(diff > threshold, diff, 0)

    # Fallback if nothing passes threshold
    if diff.sum() == 0:
        diff = probs_ja

    # Apply temperature and normalize
    if temperature != 1.0:
        diff = diff ** (1.0 / temperature)
    diff = diff / diff.sum()

    return int(np.random.choice(len(diff), p=diff))


def contrastive_generate(
    prompt_ja: str,
    prompt_en: str,
    model,
    tokenizer,
    max_tokens: int = 100,
    temperature: float = 0.7,
    threshold: float = 0.01,
    verbose: bool = False,
) -> str:
    """
    Generate text using contrastive decoding between two prompts.

    Args:
        prompt_ja: Japanese system prompt
        prompt_en: English system prompt
        model: The language model
        tokenizer: The tokenizer
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        threshold: Contrastive threshold (higher = more strictly Japanese)
        verbose: Print generation steps

    Returns:
        Generated text
    """
    tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
    tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

    generated = []

    for step in range(max_tokens):
        # Get probabilities for both prompts
        input_ja = mx.array([list(tokens_ja)])
        logits_ja = model(input_ja)
        probs_ja = np.array(mx.softmax(logits_ja[0, -1, :].astype(mx.float32)))

        input_en = mx.array([list(tokens_en)])
        logits_en = model(input_en)
        probs_en = np.array(mx.softmax(logits_en[0, -1, :].astype(mx.float32)))

        # Sample using contrastive difference
        next_token = sample_from_contrastive_diff(
            probs_ja, probs_en, temperature=temperature, threshold=threshold
        )

        if verbose:
            print(f"Step {step}: {next_token} = '{tokenizer.decode([next_token])}'")

        if next_token == tokenizer.eos_token_id:
            break

        generated.append(next_token)
        tokens_ja.append(next_token)
        tokens_en.append(next_token)

    return tokenizer.decode(generated)


def main():
    model, tokenizer = load(MODEL_PATH)

    # Prompts - could be anything, here we use language instructions
    prompt_ja = "System: Generate in Japanese\n\nWrite a short story."
    prompt_en = "System: Generate in English\n\nWrite a short story."

    # Generate with contrastive decoding
    result = contrastive_generate(
        prompt_ja=prompt_ja,
        prompt_en=prompt_en,
        model=model,
        tokenizer=tokenizer,
        max_tokens=100,
        temperature=0.7,
        threshold=0.01,
        verbose=True,
    )

    print("\n=== RESULT ===")
    print(result)

    # Save to JSON
    with open("cd_output.json", "w") as f:
        json.dump({"output": result}, f, indent=2, ensure_ascii=False)

    print("\nSaved to cd_output.json")


if __name__ == "__main__":
    main()
