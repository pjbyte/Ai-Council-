# AI Council

AI Council is a lightweight web application where three AI models (GPT, Claude, and Gemini) collaborate through a structured two-round debate:

Round 1 — Independent Thinking: All three models are queried asynchronously in parallel to give their initial recommendation without seeing each other's answers.

Round 2 — Peer Review & Voting: Each model reviews every Round 1 response, weighs tradeoffs, and casts a structured VOTE and WHY.
Live Streaming & Consensus: Results stream in real time over Server-Sent Events (SSE) (POST /api/debate) into a dark-mode interface with per-round response tabs, live provider health status (GET /api/health), and a tallied final verdict card.

Tech Stack: Python · FastAPI · Uvicorn · Server-Sent Events (SSE) · Official openai, anthropic, and google-genai Async SDKs · Vanilla HTML/CSS/JS


## Requirements

- Python 3.10 or newer
- API keys for OpenAI, Anthropic, and/or Google Gemini

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env`, then start the server:

```bash
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Optional model names can be overridden in `.env` with `OPENAI_MODEL`, `ANTHROPIC_MODEL`, and `GEMINI_MODEL`.

## Security Notes

- API keys stay on the server in `.env` (git-ignored) and are never exposed to the browser.
- Provider calls enforce timeouts, explicit async client cleanup, and sanitized error messages.
- Responses include `Content-Security-Policy`, `X-Frame-Options`, `X-Content-Type-Options`, and `Referrer-Policy` headers.
