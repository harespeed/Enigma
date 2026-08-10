"""框选文字 → 页行区间 匹配测试。"""
from __future__ import annotations

from bookchat.parse import parse_pdf
from bookchat.selection import match_selection
from bookchat.testing import line_text, make_test_pdf


def _lines(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    return lines


def test_exact_single_line(tmp_path):
    sel = line_text(3, 4)
    assert match_selection(_lines(tmp_path), sel) == (3, 4, 4)


def test_whitespace_variance(tmp_path):
    sel = "第 3 页 第 4 行： 量子相关"  # 空格/换行差异
    assert match_selection(_lines(tmp_path), sel) == (3, 4, 4)


def test_multi_line_span(tmp_path):
    sel = "\n".join([line_text(3, 7), line_text(3, 8)])
    assert match_selection(_lines(tmp_path), sel) == (3, 7, 8)


def test_partial_selection_stays_on_line(tmp_path):
    sel = "量子相关的第 4 条"  # 行内片段
    assert match_selection(_lines(tmp_path), sel)[0] == 3


def test_no_match_returns_none(tmp_path):
    assert match_selection(_lines(tmp_path), "完全不存在的内容xyz") is None


def test_empty_selection(tmp_path):
    assert match_selection(_lines(tmp_path), "   ") is None
