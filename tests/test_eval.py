"""M6 评测模块测试：关键词提取、grep 基线、指标统计。"""
from __future__ import annotations

import pytest

from bookchat.eval import CaseResult, EvalCase, grep_eval, grep_lookup, keywords, summarize
from bookchat.parse import parse_pdf
from bookchat.testing import make_test_pdf


# ---------------------------------------------------------------- keywords ----

def test_keywords_keeps_digits():
    ks = keywords("第3页第4行是什么意思")
    assert "3" in ks and "4" in ks


def test_keywords_splits_cjk_into_grams():
    ks = keywords("什么是量子")
    assert "量子" in ks          # 主题词保留
    assert "什么" not in ks      # 停用词剔除


def test_keywords_not_empty_for_semantic():
    assert keywords("这本书讲了什么")  # 非空（gram 拆解后仍有内容词）


# ---------------------------------------------------------------- grep ----

def _lines(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    return lines


def test_grep_semantic_hits_topic_page(tmp_path):
    hits, ms = grep_lookup(_lines(tmp_path), "什么是量子")
    assert ms >= 0
    pages = {l.page for l in hits}
    assert 3 in pages  # 「量子」在第 3 页


def test_grep_direct_literal(tmp_path):
    hits, _ = grep_lookup(_lines(tmp_path), "第3页第4行是什么")
    assert any(l.page == 3 and l.line == 4 for l in hits)


def test_grep_eval_direct_and_semantic(tmp_path):
    lines = _lines(tmp_path)
    cases = [
        EvalCase("d", "direct", "第3页第4行是什么", 3, 4),
        EvalCase("s", "semantic", "什么是量子", 3),
    ]
    results = grep_eval(lines, cases)
    assert results[0].hit is True
    assert results[1].hit is True  # grep 对字面关键词语义查询也能侥幸命中


# ---------------------------------------------------------------- 指标 ----

def test_summarize_metrics():
    results = [
        CaseResult("d1", "direct", "q", "direct", True, 3, 4, 1.0, 2.0, 1, 1),
        CaseResult("d2", "direct", "q", "direct", True, 2, None, 1.0, 2.0),
        CaseResult("d3", "direct", "q", "direct", False, 99, None, 1.0, 2.0),
        CaseResult("s1", "semantic", "q", "semantic", True, 3, None, 5.0, 6.0, 2, 1),
        CaseResult("s2", "semantic", "q", "semantic", False, 1, None, 5.0, 6.0),
    ]
    r = summarize(results)
    assert r["n"] == 5
    assert r["direct_accuracy"] == round(2 / 3, 4)
    assert r["semantic_recall_at_5"] == 0.5
    assert r["citation_valid_rate"] == round(2 / 3, 4)
    assert r["latency_e2e_ms"]["semantic"] == {"p50": 6.0, "p95": 6.0, "max": 6.0}
