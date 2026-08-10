"""M1 解析管线测试：PDF 行序/页眉过滤、EPUB 虚拟分页约定。"""
from __future__ import annotations

import re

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


def test_pdf_page_offset_detection(tmp_path):
    """印刷页码偏移：书内页码 = 物理页 + 10，直查走书内页码。"""
    from bookchat.retrieve import Retriever
    from bookchat.testing import PAGE_TOPIC

    pdf = make_test_pdf(tmp_path / "t.pdf", page_offset=10)
    lines, meta = parse_pdf(pdf)

    assert meta.total_pages == PAGES + 10
    assert meta.page_map == {p + 10: p for p in range(1, PAGES + 1)}
    assert not any(re.fullmatch(r"第\s*\d+\s*页", l.text.strip()) for l in lines)  # 无纯页码行
    # 印刷页码行被剔除，页内行号连续
    page12 = [l for l in lines if l.page == 12]
    assert [l.line for l in page12] == list(range(1, LINES_PER_PAGE + 1))
    # 直查「第 12 页 第 3 行」→ 物理页 2 的内容
    r = Retriever(lines).retrieve("第 12 页 第 3 行 是什么意思")
    assert r.kind == "direct" and r.target.page == 12
    assert r.target.text == f"第12页第3行：{PAGE_TOPIC[2]}相关的第 3 条表述。"
