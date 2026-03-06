"""
Test if MLX model supports batched inference
"""

from mlx_lm import load
import mlx.core as mx
import numpy as np

MODEL_PATH = "mlx-community/gpt-oss-20b-MXFP4-Q8"

model, tokenizer = load(MODEL_PATH)

# Encode two prompts
prompt_ja = "System: Generate in Japanese\n\nWrite a story."
prompt_en = "System: Generate in English\n\nWrite a story."

tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

print(f"JA tokens: {len(tokens_ja)}")
print(f"EN tokens: {len(tokens_en)}")

# Try batching - stack both prompts
# Need same length for batching
max_len = max(len(tokens_ja), len(tokens_en))
tokens_ja_padded = tokens_ja + [tokenizer.pad_token_id] * (max_len - len(tokens_ja))
tokens_en_padded = tokens_en + [tokenizer.pad_token_id] * (max_len - len(tokens_en))

batched_input = [tokens_ja_padded, tokens_en_padded]
print(f"Batched shape: ({len(batched_input)}, {len(batched_input[0])})")

# Forward pass with batch
import time

t0 = time.time()
input_ids = mx.array(batched_input)
logits = model(input_ids)
print(f"Logits shape: {logits.shape}")
print(f"Batched forward pass time: {time.time() - t0:.3f}s")

# Compare with sequential
t0 = time.time()
logits_ja_seq = model(mx.array([tokens_ja]))
logits_en_seq = model(mx.array([tokens_en]))
print(f"Sequential forward pass time: {time.time() - t0:.3f}s")

# Extract last token logits for each
probs_ja = np.array(mx.softmax(logits[0, -1, :].astype(mx.float32)))
probs_en = np.array(mx.softmax(logits[1, -1, :].astype(mx.float32)))

print(f"\nTop 5 JA (batched):")
for idx in np.argsort(probs_ja)[-5:][::-1]:
    print(f"  {tokenizer.decode([idx])}: {probs_ja[idx]:.4f}")

print(f"\nTop 5 EN (batched):")
for idx in np.argsort(probs_en)[-5:][::-1]:
    print(f"  {tokenizer.decode([idx])}: {probs_en[idx]:.4f}")
