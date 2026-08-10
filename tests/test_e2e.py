"""M2/M3 端到端冒烟：真实 bge 嵌入 + Milvus 多书检索 + 双路闭环。

前置：Milvus 在 localhost:19530 可达；首次运行下载 bge-small-zh-v1.5（已本地化）。
"""
from __future__ import annotations

import pytest

from bookchat.config import COLLECTION
from bookchat.embed import get_embedder
from bookchat.parse import Line, build_blocks, parse_pdf
from bookchat.retrieve import Retriever
from bookchat.store import ensure_collection, get_client, index_blocks, search_blocks
from bookchat.testing import line_text, make_test_pdf


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    client = get_client()
    try:
        client.list_collections()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"Milvus 不可用：{e}")

    pdf = make_test_pdf(tmp_path_factory.mktemp("book") / "t.pdf")
    lines, _ = parse_pdf(pdf)
    blocks = build_blocks(lines)
    embedder = get_embedder()
    ensure_collection(client, drop=True)
    index_blocks(client, blocks, embedder.embed_passages([b.text for b in blocks]),
                 book_id="book-a", book_no=1)
    # 第二本书：钢琴主题（2 行 → 1 块），验证按书过滤
    other_lines = [Line(1, 1, "钢琴相关的第 1 条表述。"), Line(1, 2, "钢琴相关的第 2 条表述。")]
    other_blocks = build_blocks(other_lines)
    index_blocks(client, other_blocks, embedder.embed_passages([b.text for b in other_blocks]),
                 book_id="book-b", book_no=2)
    return {"lines": lines, "blocks": blocks, "embedder": embedder, "n_other_blocks": len(other_blocks)}


def test_collection_shape(seeded):
    info = get_client().describe_collection(COLLECTION)
    fields = {f["name"] for f in info["fields"]}
    assert {"book_id", "embedding"} <= fields
    assert get_client().get_collection_stats(COLLECTION)["row_count"] == len(seeded["blocks"]) + seeded["n_other_blocks"]


def test_direct_lookup_closed_loop(seeded):
    r = Retriever(seeded["lines"]).retrieve("第 3 页 第 4 行 是什么意思")
    assert r.kind == "direct"
    assert r.target == Line(3, 4, line_text(3, 4))
    assert r.target in r.context


def test_semantic_recall_scoped_to_book(seeded):
    vec = seeded["embedder"].embed_query("什么是量子")
    hits = search_blocks(get_client(), vec, k=5, book_id="book-a")
    assert any(b.page_start == 3 for b in hits)
    # 按书过滤：书 B 检索不到书 A 的内容
    hits_b = search_blocks(get_client(), vec, k=5, book_id="book-b")
    assert all("量子" not in b.text for b in hits_b)

def test_delete_blocks_removes_book(seeded):
    from bookchat.store import delete_blocks

    client = get_client()
    delete_blocks(client, "book-b")
    # 删除后按书过滤检索不到（stats row_count 在 compaction 前不反映删除，故用检索断言）
    assert search_blocks(client, seeded["embedder"].embed_query("钢琴"), k=5, book_id="book-b") == []
    assert search_blocks(client, seeded["embedder"].embed_query("量子"), k=5, book_id="book-a")
