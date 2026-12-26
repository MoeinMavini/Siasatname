---
title: Siasatname Backend
emoji: 📖
colorFrom: purple
colorTo: indigo
sdk: gradio
app_file: app.py
app_port: 7860
---

# Siasat-name Assistant Backend

FastAPI backend serving the RAG assistant for *The Book of Government*
(Siyasat-name) by Nizam al-Mulk, mounted together with a minimal Gradio
landing page (Gradio-SDK Space, no Docker required).

## Endpoints

- `GET /health` — health check
- `POST /api/chat/stream` — streaming chat endpoint used by the frontend

## Notes

- The Chroma vector database is restored from the committed
  `Resource/VDB` seed into the writable `Resource/VDB_runtime` directory
  at startup, so it survives restarts on the ephemeral filesystem.
- The embedding model (`BAAI/bge-small-en-v1.5`) is downloaded to
  `Resource/Embedding` on first use and re-downloaded after a restart.
- Secrets: set `API_KEY` and `BASE_URL` in **Settings → Variables and
  secrets** of this Space. Never commit them.