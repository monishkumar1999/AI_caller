# AI Telecaller Prototype

For the FastAPI phone application, see [Plivo setup, Twilio fallback and offline tests](ai-telecaller/TELEPHONY.md). The instructions below run the separate WebRTC prototype.

Minimal low-latency AI telecaller using Pipecat WebRTC, Deepgram STT, OpenAI GPT-4o-mini, Cartesia TTS, and pgvector.

## Quick Start

1. Start PostgreSQL with pgvector:
   ```bash
   docker compose up -d
   ```

2. Add your API keys (`DEEPGRAM_API_KEY`, `OPENAI_API_KEY`, `CARTESIA_API_KEY`) to `.env`.

3. Ingest the sample knowledge base:
   ```bash
   uv run ingest.py
   ```

4. Start the bot and open `http://localhost:7860/client` in your browser:
   ```bash
   uv run bot.py
   ```
