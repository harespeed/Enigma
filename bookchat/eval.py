"""M6 评测：评测集执行 + 指标统计 + grep 基线对比（spec §7.4）。

指标口径（与 spec §7.4 一致）：
- 直查准确率 = 命中正确 (page, line) 的直查占比；
- 语义 recall@5 = 标注答案页出现在 top-K 命中块中的占比；
- 引用可核对率 = 回答引用中与检索片段吻合的占比；
- 延迟 p50/p95：端到端（含回答生成）与纯检索分开统计。

基线：grep 关键词子串匹配（线性扫描行索引）——语义问题无语义能力，
对比延迟与"标注页是否命中"，支撑选型叙事。
"""
from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .answer import answer_question
from .parse import Line
from .retrieve import Retriever

# ---------------------------------------------------------------- 评测集 ----

@dataclass
class EvalCase:
    id: str
    type: str  # direct | semantic
    query: str
    answer_page: int
    answer_line: int | None = None  # direct 目标行


def load_eval_set(path: Path) -> list[EvalCase]:
    return [EvalCase(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


# ---------------------------------------------------------------- 结果 ----

@dataclass
class CaseResult:
    case_id: str
    type: str
    query: str
    kind: str | None  # direct | semantic | error | grep
    hit: bool | None  # 直查：页行精确命中；语义：recall@5
    answer_page: int | None
    answer_line: int | None
    retrieve_ms: float
    answer_ms: float
    n_citations: int = 0
    n_valid_citations: int = 0


def run_case(retriever: Retriever, llm, case: EvalCase) -> CaseResult:
    t0 = time.perf_counter()
    res = retriever.retrieve(case.query)
    retrieve_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    ans = answer_question(retriever, case.query, llm=llm)
    answer_ms = (time.perf_counter() - t0) * 1000

    if res.kind == "error":
        return CaseResult(case.id, case.type, case.query, "error", False,
                          case.answer_page, case.answer_line, retrieve_ms, answer_ms)
    if res.kind == "direct" and res.target is not None:
        hit = (res.target.page == case.answer_page
               and (case.answer_line is None or res.target.line == case.answer_line))
        return CaseResult(case.id, case.type, case.query, "direct", hit,
                          res.target.page, res.target.line, retrieve_ms, answer_ms)
    pages = {b.page_start for b in res.blocks}
    hit = case.answer_page in pages
    return CaseResult(
        case.id, case.type, case.query, "semantic", hit, case.answer_page, None,
        retrieve_ms, answer_ms, len(ans.citations), sum(c.valid for c in ans.citations),
    )


# ---------------------------------------------------------------- 指标 ----

def _latency(rs: list[CaseResult], attr: str) -> dict | None:
    if not rs:
        return None
    vals = sorted(getattr(r, attr) for r in rs)
    p50 = statistics.median(vals)
    p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
    return {"p50": round(p50, 1), "p95": round(p95, 1), "max": round(vals[-1], 1)}


def summarize(results: list[CaseResult]) -> dict:
    direct = [r for r in results if r.type == "direct"]
    semantic = [r for r in results if r.type == "semantic"]
    report = {
        "n": len(results),
        "n_direct": len(direct),
        "n_semantic": len(semantic),
        "direct_accuracy": round(len([r for r in direct if r.hit]) / len(direct), 4) if direct else None,
        "semantic_recall_at_5": round(len([r for r in semantic if r.hit]) / len(semantic), 4) if semantic else None,
        "overall_hit_rate": round(len([r for r in results if r.hit]) / len(results), 4) if results else None,
    }
    cited = [r for r in results if r.n_citations > 0]
    report["citation_valid_rate"] = (
        round(sum(r.n_valid_citations for r in cited) / sum(r.n_citations for r in cited), 4)
        if cited else None
    )
    report["latency_e2e_ms"] = {"direct": _latency(direct, "answer_ms"),
                                "semantic": _latency(semantic, "answer_ms")}
    report["latency_retrieve_ms"] = {"direct": _latency(direct, "retrieve_ms"),
                                     "semantic": _latency(semantic, "retrieve_ms")}
    return report


# ---------------------------------------------------------------- grep 基线 ----

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "有", "这", "那", "什么", "怎么", "为什么",
    "如何", "本书", "这本书", "讲了", "讲", "说", "意思", "相关", "内容", "主题",
    "一下", "一个", "介绍", "概括", "总结", "回答", "问题", "请问", "吗", "呢",
}
_CJK_RE = re.compile(r"\d+|[一-龥]{2,}")


def keywords(query: str) -> list[str]:
    """关键词提取：数字原样保留；CJK 串拆 2/3-gram 并滤停用词。

    避免把「什么是量子」整体当作一个关键词（否则 grep 永远无法命中）。
    """
    toks: list[str] = []
    for m in _CJK_RE.finditer(query):
        t = m.group(0)
        if t.isdigit():
            toks.append(t)
            continue
        for n in (2, 3):
            for i in range(len(t) - n + 1):
                g = t[i : i + n]
                if g not in STOPWORDS:
                    toks.append(g)
    return list(dict.fromkeys(toks))  # 去重保序


def grep_lookup(lines: list[Line], query: str) -> tuple[list[Line], float]:
    """grep 基线：任一关键词子串命中即算命中（对 grep 最宽松），线性扫描。

    返回命中行与耗时 ms。
    """
    t0 = time.perf_counter()
    keys = keywords(query)
    hits = [l for l in lines if any(k in l.text for k in keys)] if keys else []
    ms = (time.perf_counter() - t0) * 1000
    return hits, ms


def grep_eval(lines: list[Line], cases: list[EvalCase]) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        hits, ms = grep_lookup(lines, case.query)
        if case.type == "direct":
            hit = any(l.page == case.answer_page
                      and (case.answer_line is None or l.line == case.answer_line) for l in hits)
        else:
            hit = any(l.page == case.answer_page for l in hits)
        results.append(CaseResult(case.id, case.type, case.query, "grep", hit,
                                  case.answer_page, case.answer_line, ms, ms))
    return results


def save_report(report: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
