# deepseek2api — Render deploy

Converts DeepSeek web chat (chat.deepseek.com) into an OpenAI-compatible API.
Source base: masterzerno-commits/deepseek-2api (lightweight Go, zero dependencies, built-in PoW solver).

## Endpoints
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming + non-streaming, reasoning_content for R1)

Models: deepseek-chat, deepseek-v3, deepseek-reasoner, deepseek-r1, plus `-search` variants.

## Render env vars (set by owner only, never commit)
- `DEEPSEEK_TOKEN` — DeepSeek web userToken. Get it: log in to chat.deepseek.com, DevTools (F12) -> Console -> `JSON.parse(localStorage.userToken).value`
- `API_KEY` — your own strong key clients use as `Authorization: Bearer <API_KEY>`

## Test
```bash
curl https://deepseek2api.onrender.com/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-chat","messages":[{"role":"user","content":"Hello"}]}'
```

Render free: sleeps after ~15 min idle, first call ~50s to wake.
