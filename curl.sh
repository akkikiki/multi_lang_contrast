curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "ローイングエクササイズの効果についてを1,000文字以内で書いてください。\n\n"}],
    "max_tokens": 200,
    "temperature": 1.0,
    "stream": false,
    "contrastive_enabled": true
  }'
