# Rafiq-ArXiv-Bot

**A multilingual RAG assistant for AI research monitoring, delivered as a Telegram bot.**

Rafiq-ArXiv-Bot answers questions about recent AI research in **Arabic, French and English**. It retrieves relevant arXiv abstracts from a Qdrant vector database and generates answers that **always cite their sources** (paper titles and links). When nothing relevant is found, it says so instead of inventing an answer.

> This project reuses and adapts the RAG architecture of my earlier project Rafiq-AI (Qdrant + multilingual embeddings + LLM), which won 3rd place in an international AI competition. Here it is applied to a concrete use case: a research assistant available on Telegram.

<!-- Add a screenshot of a real conversation here, e.g. docs/demo.png -->

---

## Key features

- **Multilingual retrieval** (Arabic / French / English) with `jina-embeddings-v3`, using separate query and passage encodings (`retrieval.query` / `retrieval.passage`)
- **Semantic search** over arXiv abstracts in Qdrant (cosine similarity, top-k = 4 by default)
- **Relevance threshold against hallucinations**: retrieved chunks with a cosine score below **0.35** are discarded, so weakly related text is never sent to the LLM as misleading context
- **Grounded, sourced answers**: the system prompt restricts the LLM to the retrieved context, requires citing paper titles, and asks it to say "I don't know" when the context is insufficient
- **Switchable LLM provider** through one environment variable: OpenRouter (Qwen 2.5 72B Instruct, default) or Anthropic Claude
- **Per-user conversation memory** (last 4 exchanges by default)
- **Robust error handling**: automatic retries with exponential backoff on embedding and LLM calls, no unhandled exceptions reaching the user
- **Idempotent ingestion**: deterministic point IDs (UUID5 from arXiv ID + chunk index) prevent duplicates when a paper matches several queries; batched upserts avoid timeouts
- **Webhook deployment** with FastAPI, running within the 512 MB RAM limit of Render's free tier

## Architecture

```
                    ┌──────────────────┐
     User ────────▶ │   Telegram API   │
                    └────────┬─────────┘
                             │ webhook (HTTPS POST)
                             ▼
                    ┌──────────────────┐
                    │ FastAPI (main.py)│
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────────┐
                    │   telegram_bot.py    │  (RAG orchestration)
                    └──────┬────────┬──────┘
                           │        │
              1. retrieval │        │ 3. generation
                           ▼        ▼
              ┌─────────────┐   ┌───────────────────┐
              │   Qdrant    │   │ OpenRouter / Qwen │
              │  (vectors)  │   │  or Anthropic API │
              └──────▲──────┘   └───────────────────┘
                     │ 2. query embedding (Jina API)
                     │
        ┌────────────┴──────────────┐
        │   scripts/ingest.py       │
        │   (offline ingestion)     │
        │ arXiv API ─▶ chunks       │
        │ ─▶ embeddings ─▶ Qdrant   │
        └───────────────────────────┘
```

**RAG pipeline, for each user message:**
1. **Retrieval**: the question is embedded and compared with the indexed vectors in Qdrant. Chunks scoring below the 0.35 threshold are discarded.
2. **Augmentation**: the remaining chunks (with title, authors, date and link) and the recent conversation history are injected into the prompt.
3. **Generation**: the LLM answers from this context only, citing the papers used, in the language of the question.

## Design choice: fitting in 512 MB of RAM

The embedding layer went through three iterations, documented in the commit history:

1. **sentence-transformers** (PyTorch, local model): too heavy, crashed at startup on Render's free tier (512 MB).
2. **fastembed** (ONNX, local model): lighter, but still unstable next to FastAPI and python-telegram-bot, with the process repeatedly killed and restarted.
3. **Jina AI embeddings API** (current): no model is loaded in the web process, so memory use for this part of the pipeline is close to zero. The trade-off is one more network dependency and API key, consistent with the already-hosted LLM and Qdrant Cloud.

`jina-embeddings-v3` supports Matryoshka representations, so the output is truncated to **512 dimensions** (default 1024) to reduce storage with little loss in quality.

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Backend | FastAPI | Lightweight, async, standard for webhooks |
| Bot | python-telegram-bot v21 | Reference library, well maintained |
| Vector DB | Qdrant Cloud (free tier) | Simple API, cosine similarity, payload metadata |
| Embeddings | Jina AI `jina-embeddings-v3` (API, 512-d) | Multilingual (89 languages), task-specific adapters, no local model in RAM |
| LLM | OpenRouter (Qwen 2.5 72B Instruct), switchable to Anthropic Claude | Controlled cost, easy model comparison |
| Retries | tenacity | Exponential backoff on network errors |
| Data source | arXiv API (`arxiv` package) | Free, structured, sorted by relevance |
| Deployment | Render / Railway (free tier) | Free, automatic HTTPS |

## Project structure

```
rafiq-arxiv-bot/
├── app/
│   ├── main.py              # FastAPI app: /webhook/{secret_path} + /health
│   ├── telegram_bot.py      # Telegram handlers + RAG orchestration
│   ├── config.py            # Centralized configuration, fails fast on missing variables
│   ├── rag/
│   │   ├── embeddings.py    # Jina embeddings API wrapper (with retries)
│   │   ├── ingestion.py     # arXiv -> chunks -> embeddings -> Qdrant
│   │   ├── retrieval.py     # Vector search + relevance threshold
│   │   └── generation.py    # Prompt building + LLM calls (OpenRouter / Anthropic)
│   └── utils/
│       ├── memory.py        # Per-user conversation memory
│       └── logger.py        # Centralized logging
├── scripts/
│   ├── ingest.py            # Standalone script to populate Qdrant
│   └── debug_retrieval.py   # Inspect retrieval scores to tune the threshold
├── data/
│   └── arxiv_queries.txt    # Monitoring topics (one arXiv query per line)
├── requirements.txt
├── runtime.txt
├── .env.example
└── README.md
```

## Getting started

### 1. Requirements
- Python 3.11
- A [Qdrant Cloud](https://cloud.qdrant.io) cluster (free tier)
- A [Jina AI](https://jina.ai/embeddings) API key
- An [OpenRouter](https://openrouter.ai) key, or an [Anthropic API](https://console.anthropic.com) key
- A Telegram bot token from [@BotFather](https://t.me/BotFather)

### 2. Install

```bash
git clone https://github.com/farahtoumi/rafiq-arxiv-bot.git
cd rafiq-arxiv-bot
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
```

Fill in `.env` with your own keys. **Never commit `.env`**: it is listed in `.gitignore`.

### 4. Build the knowledge base

```bash
python -m scripts.ingest
```

This fetches up to 15 arXiv papers (sorted by relevance) for each query in `data/arxiv_queries.txt`, splits title + abstract into chunks of 800 characters with a 100-character overlap, embeds them and indexes them in Qdrant. Failed queries are logged and can be re-run without creating duplicates.

To inspect the top-10 retrieval scores for a question and tune the threshold:

```bash
python -m scripts.debug_retrieval "What are the main challenges of retrieval-augmented generation?"
```

### 5. Run locally

```bash
uvicorn app.main:app --reload --port 8000
```

To test the webhook locally, expose the server with [ngrok](https://ngrok.com) (`ngrok http 8000`) and set the Telegram webhook to the ngrok URL.

## Deployment (Render)

1. Create a **Web Service** on [render.com](https://render.com) connected to this repository.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Add the variables from `.env` in the **Environment** tab, including `PUBLIC_BASE_URL` (your Render URL), then redeploy.
5. Register the webhook:

```bash
curl -F "url=https://YOUR-APP.onrender.com/webhook/<WEBHOOK_SECRET_PATH>" \
     "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook"
```

> On Render's free tier, the service sleeps after 15 minutes of inactivity and takes 30 to 60 seconds to wake up on the first message.

## Usage

- `/start` or `/help`: welcome message
- `/reset`: clear the conversation history
- Any text message: the bot searches its arXiv knowledge base and answers with sources

<!-- Add a real example exchange here, copied from Telegram. -->

## Limitations

- Only arXiv **titles and abstracts** are indexed, not full papers.
- The knowledge base is updated manually by running the ingestion script.
- Conversation memory is kept in memory and is lost on redeployment.
- The 0.35 relevance threshold was set empirically and has not been tuned on a labeled set.
- No systematic evaluation of retrieval or answer quality yet.

## Roadmap

- Retrieval and answer-quality evaluation (e.g., hit rate, faithfulness) on a labeled question set
- Threshold tuning based on that evaluation
- Full-text parsing of paper PDFs for richer context
- Scheduled ingestion (cron job) to keep the base up to date
- Persistent memory with Redis
- Unit tests (pytest) for `retrieval` and `generation`

## License

MIT

---

**Author:** Farah Toumi, Research Master's student in Artificial Intelligence, ISITCOM (University of Sousse), Tunisia
[LinkedIn](https://www.linkedin.com/in/farah-toumi-ia) · toumi.farah@isitc.u-sousse.tn
