import os

import gradio as gr
import uvicorn

# Importing main also initializes the RAG pipeline (vectorstore recovery,
# embeddings, LangGraph) via rag.py/db.py.
from Backend.main import app


def build_demo() -> gr.Blocks:
    """Minimal Gradio UI so the Space has a landing page. All real
    functionality stays on the existing FastAPI routes."""
    with gr.Blocks(title="Siyasatnama Assistant API") as demo:
        gr.Markdown(
            """
            # Siyasatnama Assistant API

            Backend for the assistant on *The Book of Government*
            (siyasatnama) by Nizam al-Mulk.

            - `GET /health` — health check
            - `POST /api/chat/stream` — streaming chat endpoint
              used by the frontend
            """
        )
    return demo


# Serve the existing FastAPI routes together with a small Gradio page.
demo = build_demo()
app = gr.mount_gradio_app(app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
    )