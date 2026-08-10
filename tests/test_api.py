"""OpenAI 兼容 API 测试：模型列表 + 聊天补全（注入 FallbackLLM，离线）。"""
from __future__ import annotations

import pytest

from bookchat.api_server import ChatRequest, chat_completions, list_models
from bookchat.answer import FallbackLLM


@pytest.fixture(autouse=True)
def offline_llm(monkeypatch):
    """API 测试不调真实 LLM。"""
    monkeypatch.setattr("bookchat.api_server._get_llm", lambda s: FallbackLLM())


def test_list_models():
    resp = list_models()
    assert resp["object"] == "list"
    assert resp["data"][0]["object"] == "model"


def test_chat_completions_direct():
    resp = chat_completions(ChatRequest(messages=[{"role": "user", "content": "第 3 页 第 4 行 是什么意思"}]))
    assert resp["object"] == "chat.completion"
    assert resp["choices"][0]["message"]["content"]
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert resp["book_id"]  # 默认书库第一本
    assert resp["citations"]  # 扩展字段


def test_chat_completions_explicit_book():
    resp = chat_completions(ChatRequest(
        messages=[{"role": "user", "content": "第 1 页 讲了什么"}], book_id="test_book",
    ))
    assert resp["book_id"] == "test_book"


def test_chat_completions_empty_messages():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as ei:
        chat_completions(ChatRequest(messages=[{"role": "user", "content": "  "}]))
    assert ei.value.status_code == 400


def test_chat_completions_unknown_book():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as ei:
        chat_completions(ChatRequest(messages=[{"role": "user", "content": "q"}], book_id="不存在的书"))
    assert ei.value.status_code == 404


def test_stream_rejected():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as ei:
        chat_completions(ChatRequest(messages=[{"role": "user", "content": "q"}], stream=True))
    assert ei.value.status_code == 400
