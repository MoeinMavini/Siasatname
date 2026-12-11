import logging

import json
from fastapi.responses import StreamingResponse

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.messages import HumanMessage

# Import your compiled LangGraph application
from rag import graph


class ChatRequest(BaseModel):
    message: str
    thread_id: str
    mode: str = "Default"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        #"https://moeinmavini-siasatname.static.hf.space"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):

    def generate():
        try:
            for chunk in graph.stream(
                {
                    "messages": [
                        HumanMessage(content=request.message)
                    ],
                    "mode": request.mode
                },
                config={
                    "configurable": {
                        "thread_id": request.thread_id,
                        "mode": request.mode
                    }
                },
                stream_mode="custom"
            ):
                data = json.dumps(
                    {"token": chunk},
                    ensure_ascii=False
                )
                yield f"data: {data}\n\n"

            yield "data: [DONE]\n\n"

        except Exception:
            logging.exception("Streaming request failed")

            error = json.dumps(
                {"error": "The assistant encountered an error."}
            )
            yield f"data: {error}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

