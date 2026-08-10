"""M3 查询解析测试：直查/语义分派、上下文窗口、越界提示。"""
from __future__ import annotations

import pytest

from bookchat.parse import Line, parse_pdf
from bookchat.retrieve import Retriever
from bookchat.testing import LINES_PER_PAGE, PAGES, line_text, make_test_pdf


@pytest.fixture()
def retriever(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    return Retriever(lines)


def test_direct_line_query(retriever):
    r = retriever.retrieve("第 3 页 第 4 行 是什么意思")
    assert r.kind == "direct"
    assert r.target == Line(3, 4, line_text(3, 4))
    # 上下文 = 目标行 ±5 → 第 3 页 1-9 行
    assert [l.line for l in r.context] == list(range(1, 10))
    assert r.target in r.context


def test_direct_page_query_returns_whole_page(retriever):
    r = retriever.retrieve("第2页讲了什么")
    assert r.kind == "direct"
    assert [l.line for l in r.context] == list(range(1, LINES_PER_PAGE + 1))


def test_semantic_dispatch(retriever, monkeypatch):
    # 纯路由测试：不碰真实嵌入模型与 Milvus
    import numpy as np

    class FakeEmbedder:
        def embed_query(self, _t):
            return np.zeros(512)

    monkeypatch.setattr("bookchat.embed.get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr("bookchat.retrieve.search_blocks", lambda *a, **k: [])
    r = retriever.retrieve("这本书第三章讲了什么")
    assert r.kind == "semantic"


def test_page_out_of_range(retriever):
    r = retriever.retrieve("第 99 页 第 1 行 是什么")
    assert r.kind == "error"
    assert f"共 {PAGES} 页" in r.note


def test_line_out_of_range(retriever):
    r = retriever.retrieve("第 1 页 第 99 行")
    assert r.kind == "error"
    assert f"仅 {LINES_PER_PAGE} 行" in r.note


def test_unicode_spacing(retriever):
    r = retriever.retrieve("第3页第4行是什么")
    assert r.kind == "direct" and r.target.line == 4
