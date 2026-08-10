"""OpenAI 兼容 HTTP API：外部工具可直接调用本书问答。

- ``GET  /v1/models``            → 模型列表
- ``GET  /v1/books``             → 书库列表
- ``POST /v1/chat/completions``  → 书籍问答
  body: ``{model, messages, temperature, book_id, stream}``
  （book_id 缺省 = 书库第一本；stream 暂不支持）
  返回 OpenAI 格式，并附顶层扩展字段：``book_id``、``latency_ms``、``citations``。

启动：python scripts/serve_api.py（默认 127.0.0.1:8000）
"""
from __future__ import annotations

import threading
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .answer import answer_question
from .parse import load_book, load_library
from .retrieve import Retriever
from .settings import Settings

app = FastAPI(title="BookChat API", version="0.1")

_lock = threading.Lock()
_retrievers: dict[str, Retriever] = {}
_llm_cfg: tuple | None = None
_llm = None


def _get_llm(settings: Settings):
    global _llm_cfg, _llm
    cfg = (settings.llm_model, settings.llm_base_url, settings.llm_api_key, settings.temperature)
    with _lock:
        if cfg != _llm_cfg:
            _llm_cfg = cfg
            _llm = settings.llm_client()
        return _llm


def _retriever_for(book_id: str) -> Retriever:
    with _lock:
        if book_id not in _retrievers:
            lines, _ = load_book(book_id)
            _retrievers[book_id] = Retriever(lines, book_id=book_id)
        return _retrievers[book_id]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float | None = None
    book_id: str | None = None
    stream: bool = False


@app.get("/v1/models")
def list_models():
    s = Settings.load()
    return {"object": "list", "data": [{"id": s.effective()["model"], "object": "model",
                                        "owned_by": "bookchat"}]}


@app.get("/v1/books")
def list_books():
    return {"object": "list", "data": [
        {"id": e["book_id"], "title": e["title"], "format": e["fmt"],
         "pages": e["total_pages"], "lines": e["total_lines"]}
        for e in load_library()
    ]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if req.stream:
        raise HTTPException(400, detail="streaming 暂不支持")
    if not req.messages or not (req.messages[-1].content or "").strip():
        raise HTTPException(400, detail="messages 不能为空")

    lib = load_library()
    if not lib:
        raise HTTPException(503, detail="书库为空，先运行 scripts/ingest_book.py")
    book_id = req.book_id or lib[0]["book_id"]
    try:
        lines, meta = load_book(book_id)
    except FileNotFoundError:
        raise HTTPException(404, detail=f"未找到书籍 {book_id}")

    settings = Settings.load()
    if req.temperature is not None:
        settings.temperature = req.temperature
    llm = _get_llm(settings)

    query = req.messages[-1].content
    t0 = time.perf_counter()
    ans = answer_question(_retriever_for(book_id), query, llm=llm, title=meta["title"])
    elapsed_ms = (time.perf_counter() - t0) * 1000

    citations = [
        {"page": c.page, "line_start": c.line_start, "line_end": c.line_end, "valid": c.valid}
        for c in ans.citations
    ]
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or settings.effective()["model"],
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": ans.text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(query),
            "completion_tokens": len(ans.text) // 2,
            "total_tokens": len(query) + len(ans.text) // 2,
        },
        "book_id": book_id,
        "latency_ms": round(elapsed_ms, 1),
        "citations": citations,
    }
