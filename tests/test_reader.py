"""阅读器分页渲染测试：窗口裁剪、页码标记。"""
from __future__ import annotations

from bookchat.parse import parse_pdf
from bookchat.reader import book_page_count, render_pages
from bookchat.testing import PAGES, make_test_pdf


def _ingest_pdf(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, meta = parse_pdf(pdf)
    from bookchat.parse import save_book

    save_book(lines, meta.__dict__, "t", data_dir=tmp_path)
    return "t"
def test_page_count(tmp_path):
    book_id = _ingest_pdf(tmp_path)
    assert book_page_count(book_id, data_dir=tmp_path) == PAGES


def test_render_window_clamps(tmp_path):
    book_id = _ingest_pdf(tmp_path)
    # center=1, window=1 → 第 1、2 页
    html, title = render_pages(book_id, 1, window=1, data_dir=tmp_path)
    assert "第 1 页" in html and "第 2 页" in html
    assert "第 3 页" not in html
    # center 超界（最后一页）→ 不越界
    html2, _ = render_pages(book_id, PAGES + 5, window=1, data_dir=tmp_path)
    assert f"第 {PAGES} 页" in html2
    # 文本层 span 可选中（真实 DOM 文本）
    assert html.count("<span") > 0

