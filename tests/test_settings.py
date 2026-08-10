"""运行时设置测试：持久化回退、生效配置、连接测试。"""
from __future__ import annotations

import os
import pytest

from bookchat.answer import LLMClient
from bookchat.settings import Settings, status_text


def test_roundtrip(tmp_path):
    p = tmp_path / "settings.json"
    s = Settings(llm_model="m1", llm_base_url="http://x", llm_api_key="k1", temperature=0.7)
    s.save(p)
    loaded = Settings.load(p)
    assert loaded.llm_model == "m1"
    assert loaded.temperature == 0.7
    assert loaded.llm_api_key == "k1"


def test_load_missing_file(tmp_path):
    assert Settings.load(tmp_path / "nope.json") == Settings()


def test_load_corrupt_file(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("{broken", encoding="utf-8")
    assert Settings.load(p) == Settings()


def test_effective_falls_back_to_env(monkeypatch):
    s = Settings()  # 全空
    eff = s.effective()
    assert eff["model"] == os.environ.get("BOOKCHAT_LLM_MODEL", "deepseek-chat")


def test_llm_client_uses_setting_key():
    s = Settings(llm_api_key="sk-ui")
    c = s.llm_client()
    assert isinstance(c, LLMClient)
    assert c._api_key == "sk-ui"


def test_llm_client_empty_key_falls_back_to_file(monkeypatch):
    monkeypatch.delenv("BOOKCHAT_LLM_API_KEY", raising=False)
    s = Settings()  # key 留空 → 回退本机 key 文件
    assert s.llm_client()._api_key  # 本机存在 ~/Fu/dpsk_api


def test_status_text_smoke():
    assert "LLM" in status_text() and "Milvus" in status_text()
