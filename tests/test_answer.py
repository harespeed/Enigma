"""M4 回答生成测试：引用解析/校验、prompt 构建、演示模式闭环、内容校验。"""
from __future__ import annotations

import numpy as np
import pytest

from bookchat.answer import (
    Citation, FallbackLLM, LLMClient, answer_question, build_prompt, default_llm,
    extract_citations, validate_citations,
)
from bookchat.parse import Line, parse_pdf
from bookchat.retrieve import RetrievalResult, Retriever
from bookchat.testing import make_test_pdf


def _c(cites: list) -> list[tuple]:
    """Citation 列表 → (page, line_start, line_end) 元组，便于与预期比较。"""
    return [(c.page, c.line_start, c.line_end) for c in cites]


# ---------------------------------------------------------------- 引用 ----

def test_extract_citations_variants():
    text = "第3页第4-6行说明……第2页第7行单独出现……第5页整页提及……第 8 页 第 1~2 行"
    cites = extract_citations(text)
    assert _c(cites) == [(3, 4, 6), (2, 7, 7), (5, None, None), (8, 1, 2)]


def test_extract_citations_fullwidth():
    cites = extract_citations("第３页第４－６行说明，第２页第７行单独出现")
    assert _c(cites) == [(3, 4, 6), (2, 7, 7)]


def test_validate_citations_within_span():
    spans = [(3, 1, 8), (7, 10, 15)]
    cites = validate_citations(
        [Citation(3, 4, 6), Citation(3, 1, 8), Citation(7, 12, 13),
         Citation(7, 9, 11), Citation(4, 1, 8), Citation(3, None, None)],
        spans, page_level_allowed=True,
    )
    assert [c.valid for c in cites] == [True, True, True, False, False, True]


def test_validate_direct_anchors_target_line():
    # 直查：引用必须锚定目标行，上下文行引用无效
    cites = validate_citations(
        [Citation(3, 4, 4), Citation(3, 5, 5), Citation(3, 3, 5)], [(3, 4, 4)]
    )
    assert [c.valid for c in cites] == [True, False, False]


def test_validate_rejects_page_level_in_anchored_mode():
    # 直查行锚定：仅「第X页」的引用无法锚定具体行 → 无效
    cites = validate_citations(
        [Citation(3, 4, 4), Citation(3, None, None)], [(3, 4, 4)], page_level_allowed=False
    )
    assert [c.valid for c in cites] == [True, False]


# ---------------------------------------------------------------- 内容校验 ----

def test_content_check_flags_wrong_line(tmp_path):
    """行号对、内容错：引用行与回答前文无实质重叠 → invalid。"""
    from bookchat.answer import validate_citations_with_content

    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    answer = "这句话说的是苹果种植技术（第3页 第4行）"
    out = validate_citations_with_content(
        [Citation(3, 4, 4)], [(3, 4, 4)], False, answer, lines,
    )
    assert out[0].valid is False


def test_content_check_keeps_matching_line(tmp_path):
    from bookchat.answer import validate_citations_with_content

    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    answer = "该句是量子相关的第四条表述（第3页 第4行）"
    out = validate_citations_with_content(
        [Citation(3, 4, 4)], [(3, 4, 4)], False, answer, lines,
    )
    assert out[0].valid is True


def test_content_check_skips_when_no_lines():
    from bookchat.answer import validate_citations_with_content

    out = validate_citations_with_content(
        [Citation(3, 4, 4)], [(3, 4, 4)], False, "任意回答（第3页 第4行）", None,
    )
    assert out[0].valid is True  # 无行数据时仅位置校验


# ---------------------------------------------------------------- prompt ----

def _direct_res():
    lines = [Line(1, i, f"行{i}") for i in range(1, 4)]
    return RetrievalResult("direct", "第1页第2行是什么意思", target=lines[1], context=lines)


def _semantic_res():
    from bookchat.parse import Block

    b = Block(1, 3, 3, 1, 8, "量子相关的第 4 条表述。")
    return RetrievalResult("semantic", "什么是量子", blocks=[b])


def test_build_prompt_direct():
    system, user = build_prompt(_direct_res(), "测试书")
    assert "第X页 第Y行" in system
    assert "目标行原文" in user and "第1页第2行是什么意思" in user


def test_build_prompt_semantic():
    system, user = build_prompt(_semantic_res(), "测试书")
    assert "第X页 第Y-Z行" in system
    assert "禁止引用片段之外的内容" in system
    assert "[第3页 第1-8行]" in user


def test_build_prompt_semantic_extra_context():
    system, user = build_prompt(_semantic_res(), "测试书",
                                extra_lines=[Line(1, 2, "上一轮讨论的行")])
    assert "上一轮讨论" in user and "上一轮讨论的行" in user


# ---------------------------------------------------------------- 闭环 ----

@pytest.fixture()
def retriever(tmp_path):
    pdf = make_test_pdf(tmp_path / "t.pdf")
    lines, _ = parse_pdf(pdf)
    return Retriever(lines)


def test_fallback_direct_answer(retriever):
    ans = answer_question(retriever, "第 3 页 第 4 行 是什么意思", llm=FallbackLLM())
    assert ans.source == "fallback"
    assert "第3页第4行原文" in ans.text
    assert _c(ans.citations) == [(3, 4, 4)]
    assert all(c.valid for c in ans.citations)


def test_fallback_semantic_answer(retriever, monkeypatch):
    from bookchat.parse import Block

    monkeypatch.setattr(
        "bookchat.retrieve.search_blocks",
        lambda *a, **k: [Block(1, 3, 3, 1, 8, "量子相关的第 4 条表述。")],
    )
    ans = answer_question(retriever, "什么是量子", llm=FallbackLLM(), query_vec=np.zeros(512))
    assert ans.source == "fallback"
    assert "第3页 第1-8行" in ans.text
    assert _c(ans.citations) == [(3, 1, 8)]


def test_error_question_short_circuits(retriever):
    ans = answer_question(retriever, "第 99 页 讲了什么", llm=FallbackLLM())
    assert "共 5 页" in ans.text


def test_default_llm_switches_on_key(monkeypatch):
    monkeypatch.delenv("BOOKCHAT_LLM_API_KEY", raising=False)
    monkeypatch.setattr("bookchat.answer._read_key_file", lambda: None)
    assert isinstance(default_llm(), FallbackLLM)
    monkeypatch.setenv("BOOKCHAT_LLM_API_KEY", "sk-test")
    assert isinstance(default_llm(), LLMClient)


def test_llm_client_requires_key(monkeypatch):
    monkeypatch.delenv("BOOKCHAT_LLM_API_KEY", raising=False)
    monkeypatch.setattr("bookchat.answer._read_key_file", lambda: None)
    with pytest.raises(RuntimeError, match="未配置 LLM API key"):
        LLMClient().complete("s", "u")
