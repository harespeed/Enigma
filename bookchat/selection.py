"""框选文字 → 页行区间 匹配。

策略：归一化（NFKC、去空白、小写）后，
1. 快速过滤出与选中文本有 ≥2 字符公共子串的行；
2. 取覆盖最高的行作锚点；
3. 向同页相邻行贪心扩展：加入后对选中文本的覆盖占比提升则收下。

返回 (page, line_start, line_end)；无法定位返回 None。
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .parse import Line

_WS_RE = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """NFKC 归一化 + 去空白 + 小写（检索/比对统一口径）。"""
    return _WS_RE.sub("", unicodedata.normalize("NFKC", s)).lower()


def common_len(a: str, b: str) -> int:
    """最长公共子串长度（差异比对用）。"""
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size


def match_selection(lines: list[Line], sel_text: str, min_common: int = 2) -> tuple[int, int, int] | None:
    """把选中文本定位到 (page, line_start, line_end)。"""
    sel = norm_text(sel_text)
    if not sel:
        return None

    cand: list[tuple[Line, int]] = []
    for l in lines:
        t = norm_text(l.text)
        if not t:
            continue
        common = common_len(t, sel)
        if common >= min_common:
            cand.append((l, common))
    if not cand:
        return None

    anchor = max(cand, key=lambda x: x[1])[0]
    page = anchor.page
    by_line = {l.line: l for l in lines if l.page == page}

    ls = le = anchor.line
    joined = norm_text(anchor.text)

    def coverage(txt: str) -> float:
        return common_len(txt, sel) / len(sel) if sel else 0.0

    best_cov = coverage(joined)
    while True:
        grew = False
        for nxt in (le + 1, ls - 1):  # 先向后，再向前
            n = by_line.get(nxt)
            if n is None:
                continue
            ntext = norm_text(n.text)
            new_joined = ntext + joined if nxt < ls else joined + ntext
            c = coverage(new_joined)
            if c > best_cov + 1e-6:
                best_cov, grew = c, True
                if nxt < ls:
                    ls = nxt
                else:
                    le = nxt
                joined = new_joined
        if not grew:
            break
    return (page, ls, le)


def span_text(lines: list[Line], span: tuple[int, int, int]) -> list[Line]:
    """取出区间内的行（用于上下文/prompt）。"""
    page, ls, le = span
    return [l for l in lines if l.page == page and ls <= l.line <= le]
