"""分块策略测试：块不跨页、尺寸上限、块间重叠、引用范围正确。"""
from __future__ import annotations

from bookchat.config import BLOCK_OVERLAP, BLOCK_SIZE
from bookchat.parse import build_blocks, parse_pdf
from bookchat.testing import LINES_PER_PAGE, PAGES, line_text, make_test_pdf


def _blocks(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    return build_blocks(lines)


def test_blocks_never_cross_pages(tmp_path):
    for b in _blocks(tmp_path):
        assert b.page_start == b.page_end  # 单页


def test_block_size_and_coverage(tmp_path):
    blocks = _blocks(tmp_path)
    # 页内 12 行，size=8 overlap=2 → 每页 2 块（1-8, 7-12）
    assert len(blocks) == PAGES * 2
    for b in blocks:
        assert b.line_end - b.line_start + 1 <= BLOCK_SIZE
    # 全部 60 行都被覆盖
    covered = {(b.page_start, l) for b in blocks for l in range(b.line_start, b.line_end + 1)}
    expected = {(p, ln) for p in range(1, PAGES + 1) for ln in range(1, LINES_PER_PAGE + 1)}
    assert covered == expected


def test_block_overlap(tmp_path):
    blocks = _blocks(tmp_path)
    p1_blocks = [b for b in blocks if b.page_start == 1]
    first, second = p1_blocks
    assert first.line_start == 1 and first.line_end == BLOCK_SIZE
    assert second.line_start == BLOCK_SIZE - BLOCK_OVERLAP + 1
    assert second.line_end == LINES_PER_PAGE


def test_block_citation_span(tmp_path):
    b = _blocks(tmp_path)[0]
    assert b.text == "\n".join(line_text(1, ln) for ln in range(1, BLOCK_SIZE + 1))
