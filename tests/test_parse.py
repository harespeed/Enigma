"""M1 解析管线测试：PDF 行序/页眉过滤、EPUB 虚拟分页约定。"""
from __future__ import annotations

import pytest

from bookchat.parse import parse_epub, parse_pdf
from bookchat.testing import (
    FOOTER, HEADER, LINES_PER_PAGE, PAGES, line_text, make_test_epub, make_test_pdf,
)


def test_pdf_ground_truth(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, meta = parse_pdf(pdf)

    assert meta.fmt == "pdf"
    assert meta.total_pages == PAGES
    assert meta.total_lines == PAGES * LINES_PER_PAGE
    assert meta.page_map == {p: p for p in range(1, PAGES + 1)}

    # 行序与内容逐条核对
    expected = [line_text(p, ln) for p in range(1, PAGES + 1) for ln in range(1, LINES_PER_PAGE + 1)]
    assert [l.text for l in lines] == expected

    # 页眉/页脚被过滤
    texts = {l.text for l in lines}
    assert HEADER not in texts and FOOTER not in texts

    # 页内行号 1 起连续
    for p in range(1, PAGES + 1):
        page_lines = [l for l in lines if l.page == p]
        assert [l.line for l in page_lines] == list(range(1, LINES_PER_PAGE + 1))


def test_epub_virtual_pagination(tmp_path):
    epub = make_test_epub(tmp_path / "t.epub")
    lines, meta = parse_epub(epub)

    assert meta.fmt == "epub"
    assert meta.total_pages == 2
    assert meta.total_lines == 5
    assert meta.title == "合成测试书"
    assert any("虚拟分页" in c for c in meta.conventions)

    assert (lines[0].page, lines[0].line, lines[0].text) == (1, 1, "第一章：苹果与果园")
    assert (lines[2].page, lines[2].line, lines[2].text) == (1, 3, "果园里种满了红苹果。")
    assert (lines[3].page, lines[3].line, lines[3].text) == (2, 1, "第二章：河流与山脉")


def test_parse_dispatch(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    epub = make_test_epub(tmp_path / "t.epub")
    from bookchat.parse import parse_book

    _, meta_pdf = parse_book(pdf)
    _, meta_epub = parse_book(epub)
    assert meta_pdf.fmt == "pdf" and meta_epub.fmt == "epub"
