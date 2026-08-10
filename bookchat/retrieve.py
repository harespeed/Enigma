"""M3 检索服务：查询解析（页行直查 / 语义检索）双路。

- 含「第X页」/「第X行」（阿拉伯数字）→ 直查：精确取目标行 + 前后 CONTEXT_WINDOW 行
  （仅页级 → 返回整页，对应 FR-4）；越界 → 明确提示。
- 无页行提及 → 语义：query 嵌入 → Milvus 向量 top-K → 去重、按页行排序。

返回 ``RetrievalResult`` 统一结构，供 M4 回答生成消费。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import CONTEXT_WINDOW, TOP_K
from .parse import Block, Line
from .store import get_client, search_blocks

PAGE_RE = re.compile(r"第\s*(\d+)\s*页")
LINE_RE = re.compile(r"第\s*(\d+)\s*行")


@dataclass
class RetrievalResult:
    kind: str  # direct | semantic | error
    query: str
    target: Line | None = None      # 直查目标行
    context: list[Line] = field(default_factory=list)   # 直查上下文（含目标行）
    blocks: list[Block] = field(default_factory=list)   # 语义命中块
    note: str | None = None         # 边界提示（页/行越界）
    page_level: bool = False        # 直查是否页级（FR-4，引用可覆盖整页）
    span: tuple[int, int, int] | None = None  # 选区模式：锚定区间 (page, line_start, line_end)


class Retriever:
    def __init__(self, lines: list[Line], client=None, k: int = TOP_K, book_id: str | None = None):
        self.lines = lines
        self.k = k
        self.book_id = book_id
        self.client = client or get_client()
        self._by_page: dict[int, list[Line]] = {}
        for ln in lines:
            self._by_page.setdefault(ln.page, []).append(ln)
        self.total_pages = max(self._by_page) if self._by_page else 0

    def retrieve(self, query: str, query_vec=None) -> RetrievalResult:
        q = query.strip()
        m_page = PAGE_RE.search(q)
        if not m_page:
            return self._semantic(q, query_vec)

        page = int(m_page.group(1))
        if page > self.total_pages:
            return RetrievalResult("error", q, note=f"本书共 {self.total_pages} 页，未找到第 {page} 页")
        page_lines = self._by_page.get(page, [])

        m_line = LINE_RE.search(q)
        if not m_line:
            # FR-4 页级查询：返回整页
            return RetrievalResult("direct", q, target=page_lines[0] if page_lines else None,
                                   context=page_lines, page_level=True)

        line = int(m_line.group(1))
        target = next((l for l in page_lines if l.line == line), None)
        if target is None:
            return RetrievalResult("error", q,
                                   note=f"第 {page} 页仅 {len(page_lines)} 行，未找到第 {line} 行")
        ctx = [l for l in page_lines if abs(l.line - line) <= CONTEXT_WINDOW]
        return RetrievalResult("direct", q, target=target, context=ctx)

    def retrieve_span(self, span: tuple[int, int, int], sel_text: str) -> RetrievalResult:
        """选区模式：按 (page, line_start, line_end) 取行 + ±CONTEXT_WINDOW 上下文。"""
        page, ls, le = span
        page_lines = self._by_page.get(page, [])
        span_lines = [l for l in page_lines if ls <= l.line <= le]
        if not span_lines:
            return RetrievalResult("error", sel_text, note="选中内容未定位到有效行")
        ctx = [l for l in page_lines if ls - CONTEXT_WINDOW <= l.line <= le + CONTEXT_WINDOW]
        return RetrievalResult("direct", sel_text, target=span_lines[0], context=ctx, span=span)

    def _semantic(self, q: str, query_vec) -> RetrievalResult:
        if query_vec is None:
            from .embed import get_embedder
            query_vec = get_embedder().embed_query(q)
        blocks = search_blocks(self.client, query_vec, k=self.k, book_id=self.book_id)
        blocks = sorted(set(blocks), key=lambda b: (b.page_start, b.line_start))
        return RetrievalResult("semantic", q, blocks=blocks)
