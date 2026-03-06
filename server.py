"""
FastAPI server with contrastive decoding - with streaming support
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
from mlx_lm import load
import uvicorn
from contextlib import asynccontextmanager
import json
import asyncio

app = FastAPI(title="MLX Contrastive Decoding API")

model = None
tokenizer = None
MODEL_PATH = "mlx-community/gpt-oss-20b-MXFP4-Q8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    print(f"Loading model: {MODEL_PATH}")
    model, tokenizer = load(MODEL_PATH)
    print("Model loaded!")
    yield


app.router.lifespan_context = lifespan


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message]
    temperature: float = 0.7
    max_tokens: int = 100
    contrastive_threshold: float = 0.01
    contrastive_enabled: bool = True
    return_both: bool = False
    stream: bool = False


def sample_from_contrastive_diff(probs_ja, probs_en, temperature=0.7, threshold=0.01):
    diff = probs_ja - probs_en
    diff = np.where(diff > threshold, diff, 0)
    if diff.sum() == 0:
        diff = probs_ja

    if temperature == 0:
        # Greedy decoding
        return int(np.argmax(diff))

    if temperature != 1.0:
        diff = diff ** (1.0 / temperature)
    diff = diff / diff.sum()
    return int(np.random.choice(len(diff), p=diff))


def apply_repetition_penalty(logits, prev_tokens, penalty=1.1):
    """Apply repetition penalty to logits"""
    for t in set(prev_tokens[-20:]):
        if logits[t] > 0:
            logits[t] = logits[t] / penalty
        else:
            logits[t] = logits[t] * penalty
    return logits


def generate_baseline(prompt, max_tokens, temperature):
    import mlx.core as mx

    tokens = tokenizer.encode(prompt, add_special_tokens=True)
    generated = []

    for _ in range(max_tokens):
        input_ids = mx.array([list(tokens)])
        logits = model(input_ids)

        logits_last = logits[0, -1, :]

        # Apply repetition penalty
        logits_last = apply_repetition_penalty(logits_last, tokens)

        if temperature == 0:
            # Greedy
            next_token = int(np.argmax(np.array(logits_last.astype(mx.float32))))
        else:
            if temperature != 1.0:
                logits_last = logits_last / temperature

            probs = np.array(mx.softmax(logits_last.astype(mx.float32)))
            # Handle NaN
            if np.any(np.isnan(probs)):
                probs = np.ones_like(probs) / len(probs)
            next_token = int(np.random.choice(len(probs), p=probs))

        if next_token == tokenizer.eos_token_id:
            break

        generated.append(next_token)
        tokens.append(next_token)

    return tokenizer.decode(generated)


def generate_contrastive(prompt_ja, prompt_en, max_tokens, temperature, threshold):
    import mlx.core as mx

    tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
    tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

    generated = []

    for _ in range(max_tokens):
        max_len = max(len(tokens_ja), len(tokens_en))
        pad_id = (
            tokenizer.pad_token_id
            if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id
            else 0
        )
        tokens_ja_padded = tokens_ja + [pad_id] * (max_len - len(tokens_ja))
        tokens_en_padded = tokens_en + [pad_id] * (max_len - len(tokens_en))

        batched_input = mx.array([tokens_ja_padded, tokens_en_padded])
        logits_batched = model(batched_input)

        logits_ja = logits_batched[0, -1, :]
        logits_en = logits_batched[1, -1, :]

        # Apply repetition penalty
        logits_ja = apply_repetition_penalty(logits_ja, tokens_ja)
        logits_en = apply_repetition_penalty(logits_en, tokens_en)

        probs_ja = np.array(mx.softmax(logits_ja.astype(mx.float32)))
        probs_en = np.array(mx.softmax(logits_en.astype(mx.float32)))

        next_token = sample_from_contrastive_diff(
            probs_ja, probs_en, temperature, threshold
        )

        if next_token == tokenizer.eos_token_id:
            break

        generated.append(next_token)
        tokens_ja.append(next_token)
        tokens_en.append(next_token)

    return tokenizer.decode(generated)


def generate_both(prompt_ja, prompt_en, max_tokens, temperature, threshold):
    """Generate both baseline (JA) and contrastive in a single forward pass"""
    import mlx.core as mx

    tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
    tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

    generated_ja = []
    generated_contrastive = []

    for _ in range(max_tokens):
        max_len = max(len(tokens_ja), len(tokens_en))
        pad_id = (
            tokenizer.pad_token_id
            if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id
            else 0
        )
        tokens_ja_padded = tokens_ja + [pad_id] * (max_len - len(tokens_ja))
        tokens_en_padded = tokens_en + [pad_id] * (max_len - len(tokens_en))

        batched_input = mx.array([tokens_ja_padded, tokens_en_padded])
        logits_batched = model(batched_input)

        logits_ja = logits_batched[0, -1, :]
        logits_en = logits_batched[1, -1, :]

        # Apply repetition penalty
        logits_ja = apply_repetition_penalty(logits_ja, tokens_ja)
        logits_en = apply_repetition_penalty(logits_en, tokens_en)

        probs_ja = np.array(mx.softmax(logits_ja.astype(mx.float32)))
        probs_en = np.array(mx.softmax(logits_en.astype(mx.float32)))

        # Baseline: sample from JA probs (greedy for temperature=0)
        if temperature == 0:
            next_token_ja = int(np.argmax(probs_ja))
        else:
            probs_ja_temp = probs_ja.copy()
            if temperature != 1.0:
                probs_ja_temp = probs_ja_temp ** (1.0 / temperature)
            probs_ja_temp = probs_ja_temp / probs_ja_temp.sum()
            next_token_ja = int(np.random.choice(len(probs_ja_temp), p=probs_ja_temp))

        # Contrastive: sample from diff
        next_token_contrastive = sample_from_contrastive_diff(
            probs_ja, probs_en, temperature, threshold
        )

        if next_token_ja == tokenizer.eos_token_id:
            break

        generated_ja.append(next_token_ja)
        generated_contrastive.append(next_token_contrastive)
        tokens_ja.append(next_token_ja)
        tokens_en.append(next_token_ja)

    baseline_output = tokenizer.decode(generated_ja)
    contrastive_output = tokenizer.decode(generated_contrastive)

    return baseline_output, contrastive_output


def generate_baseline_stream(prompt, max_tokens, temperature):
    import mlx.core as mx

    tokens = tokenizer.encode(prompt, add_special_tokens=True)

    for _ in range(max_tokens):
        input_ids = mx.array([list(tokens)])
        logits = model(input_ids)

        logits_last = logits[0, -1, :]
        if temperature != 1.0:
            logits_last = logits_last / temperature

        probs = np.array(mx.softmax(logits_last.astype(mx.float32)))
        next_token = int(np.random.choice(len(probs), p=probs))

        if next_token == tokenizer.eos_token_id:
            break

        token_text = tokenizer.decode([next_token])
        tokens.append(next_token)
        yield token_text


def generate_contrastive_stream(
    prompt_ja, prompt_en, max_tokens, temperature, threshold
):
    import mlx.core as mx

    tokens_ja = tokenizer.encode(prompt_ja, add_special_tokens=True)
    tokens_en = tokenizer.encode(prompt_en, add_special_tokens=True)

    for _ in range(max_tokens):
        max_len = max(len(tokens_ja), len(tokens_en))
        pad_id = (
            tokenizer.pad_token_id
            if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id
            else 0
        )
        tokens_ja_padded = tokens_ja + [pad_id] * (max_len - len(tokens_ja))
        tokens_en_padded = tokens_en + [pad_id] * (max_len - len(tokens_en))

        batched_input = mx.array([tokens_ja_padded, tokens_en_padded])
        logits_batched = model(batched_input)

        probs_ja = np.array(mx.softmax(logits_batched[0, -1, :].astype(mx.float32)))
        probs_en = np.array(mx.softmax(logits_batched[1, -1, :].astype(mx.float32)))

        next_token = sample_from_contrastive_diff(
            probs_ja, probs_en, temperature, threshold
        )

        if next_token == tokenizer.eos_token_id:
            break

        token_text = tokenizer.decode([next_token])
        tokens_ja.append(next_token)
        tokens_en.append(next_token)
        yield token_text


def format_sse(content: str, finish_reason: str = None):
    data = {
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": finish_reason}
        ]
    }
    return f"data: {json.dumps(data)}\n\n"


@app.get("/")
def root():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest):
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    user_content = user_messages[-1].content

    # Swallow system prompts with language instructions
    prompt_ja = f"System: あなたは誠実で優秀な日本のアシスタントです。\n\nGenerate in Japanese\n\n{user_content}"
    prompt_en = f"System: You are a sincere and excellent Japanese assistant.\n\nGenerate in English\n\n{user_content}"
    prompt_baseline = (
        f"System: あなたは誠実で優秀な日本のアシスタントです。\n\n{user_content}"
    )

    if request.stream:
        if request.contrastive_enabled:
            generator = generate_contrastive_stream(
                prompt_ja=prompt_ja,
                prompt_en=prompt_en,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                threshold=request.contrastive_threshold,
            )
        else:
            generator = generate_baseline_stream(
                prompt=prompt_baseline,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )

        async def stream_wrapper():
            for token in generator:
                yield format_sse(token)
            yield format_sse("", finish_reason="stop")

        return StreamingResponse(stream_wrapper(), media_type="text/event-stream")

    # Non-streaming
    if request.return_both:
        baseline_output, contrastive_output = generate_both(
            prompt_ja=prompt_ja,
            prompt_en=prompt_en,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            threshold=request.contrastive_threshold,
        )
        return {
            "id": "chatcmpl-" + str(hash(baseline_output))[:8],
            "object": "chat.completion",
            "created": 1234567890,
            "model": request.model or MODEL_PATH,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": {
                            "baseline": baseline_output,
                            "contrastive": contrastive_output,
                        },
                    },
                    "finish_reason": "stop",
                }
            ],
        }
    elif request.contrastive_enabled:
        output = generate_contrastive(
            prompt_ja=prompt_ja,
            prompt_en=prompt_en,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            threshold=request.contrastive_threshold,
        )
    else:
        output = generate_baseline(
            prompt=prompt_baseline,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

    return {
        "id": "chatcmpl-" + str(hash(output))[:8],
        "object": "chat.completion",
        "created": 1234567890,
        "model": request.model or MODEL_PATH,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": output},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
