"""M4 回答生成：检索结果 → prompt → 带引用回答；引用校验后处理（spec §7.3）。

LLM 抽象：
- ``LLMClient``：OpenAI 兼容 Chat Completions（DeepSeek/智谱/通义/ollama 均兼容），
  配置走环境变量/本机 key 文件（config.LLM_*），不硬编码 key。
- ``FallbackLLM``：无 key 的开发/演示模式——基于检索结果直接拼回答，
  引用全部锚定检索片段（可核对率恒 100%）。
  ollama 兜底 = BOOKCHAT_LLM_BASE_URL=http://localhost:11434/v1 即可，无需改代码。

引用约定（FR-5）：「第X页 第Y-Z行」；校验：解析回答中的引用，与检索片段比对，
不在片段范围内者标记 invalid（界面灰显/剔除）。直查行锚定模式下页级引用无效。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .config import LLM_API_KEY_ENV, LLM_API_KEY_FILE, LLM_BASE_URL, LLM_MODEL
from .parse import load_meta
from .retrieve import RetrievalResult

CITE_RE = re.compile(
    r"第\s*(\d+)\s*页(?:\s*第\s*(\d+)\s*[~～\-–—至]\s*(\d+)\s*行|\s*第\s*(\d+)\s*行)?"
)


@dataclass(frozen=True)
class Citation:
    page: int
    line_start: int | None  # None = 页级引用（仅"第X页"）
    line_end: int | None
    valid: bool = True


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    source: str = "llm"  # llm | fallback


# ---------------------------------------------------------------- 引用 ----

def extract_citations(text: str) -> list[Citation]:
    out: list[Citation] = []
    for m in CITE_RE.finditer(text):
        page = int(m.group(1))
        if m.group(2) is not None:  # 区间
            out.append(Citation(page, int(m.group(2)), int(m.group(3))))
        elif m.group(4) is not None:  # 单行
            out.append(Citation(page, int(m.group(4)), int(m.group(4))))
        else:  # 仅页
            out.append(Citation(page, None, None))
    return out


def validate_citations(
    citations: list[Citation], spans: list[tuple[int, int, int]],
    page_level_allowed: bool = False,
) -> list[Citation]:
    """引用与检索片段比对：页行区间 ⊆ 某个片段区间 → 有效。

    ``spans`` = [(page, line_start, line_end), ...]。
    - 直查行锚定：spans = [(目标页, 目标行, 目标行)]，页级引用无效；
    - 直查页级 / 选区 / 语义：区间内引用有效；页级引用仅在允许时有效。
    """
    out: list[Citation] = []
    for c in citations:
        ok = any(
            c.page == p and (
                (c.line_start is None and page_level_allowed)
                or (c.line_start is not None and ls <= c.line_start and c.line_end <= le)
            )
            for p, ls, le in spans
        )
        out.append(Citation(c.page, c.line_start, c.line_end, ok))
    return out


def _anchor_for(res: RetrievalResult) -> tuple[list[tuple[int, int, int]], bool]:
    """返回 (允许引用区间, 是否允许页级引用)。"""
    if res.kind == "direct":
        if res.span is not None:
            return [res.span], False  # 选区模式：锚定选中区间
        if res.page_level and res.context:
            first, last = res.context[0], res.context[-1]
            return [(first.page, first.line, last.line)], True
        if res.target is not None:
            return [(res.target.page, res.target.line, res.target.line)], False
    if res.kind == "semantic":
        return [(b.page_start, b.line_start, b.line_end) for b in res.blocks], True
    return [], False


# ---------------------------------------------------------------- LLM ----

def _read_key_file() -> str | None:
    """本机 key 文件回退（团队规范：密钥不入源码，文件在仓库外）。"""
    try:
        content = LLM_API_KEY_FILE.read_text(encoding="utf-8").strip()
        return content or None
    except OSError:
        return None


class LLMClient:
    """OpenAI 兼容 Chat Completions 客户端。"""

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 120):
        self.model = model or LLM_MODEL
        self._api_key = api_key or os.environ.get(LLM_API_KEY_ENV) or _read_key_file()
        self._base_url = base_url or LLM_BASE_URL
        self._timeout = timeout
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self._api_key:
                raise RuntimeError(
                    f"未配置 LLM API key（环境变量 {LLM_API_KEY_ENV} 或文件 {LLM_API_KEY_FILE}）；"
                    "或改用 FallbackLLM 演示模式"
                )
            self._client = OpenAI(api_key=self._api_key, base_url=self._base_url, timeout=self._timeout)
        return self._client

    def complete(self, system: str, user: str, temperature: float = 0.3) -> str:
        resp = self._get_client().chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content.strip()


class FallbackLLM:
    """演示模式：无 key 时用检索结果直接拼回答（引用全部锚定检索片段）。"""

    source = "fallback"

    def answer(self, res: RetrievalResult, title: str) -> Answer:
        if res.kind == "error":
            return Answer(text=res.note or "无法回答", source=self.source)
        if res.kind == "direct":
            if res.span is not None:
                page, ls, le = res.span
                tgt = "\n".join(
                    f"  {l.text}" for l in res.context
                    if l.page == page and ls <= l.line <= le
                )
                ctx = "\n".join(f"  {l.text}" for l in res.context)
                text = (
                    f"选中片段（第{page}页 第{ls}-{le}行）：\n{tgt}\n"
                    f"上下文：\n{ctx}\n\n"
                    "（演示模式：未配置 LLM key，以上为检索回显；"
                    f"配置 {LLM_API_KEY_ENV} 后由模型解释该段。）"
                )
                return Answer(text=text, citations=[Citation(page, ls, le)], source=self.source)
            assert res.target is not None
            t = res.target
            ctx = "\n".join(f"  {l.text}" for l in res.context)
            text = (
                f"第{t.page}页第{t.line}行原文：「{t.text}」\n"
                f"上下文（该行前后共 {len(res.context)} 行）：\n{ctx}\n\n"
                "（演示模式：未配置 LLM key，以上为检索回显；"
                f"配置 {LLM_API_KEY_ENV} 后由模型解释该句含义。）"
            )
            return Answer(text=text, citations=[Citation(t.page, t.line, t.line)], source=self.source)
        parts = [f"检索到 {len(res.blocks)} 个相关片段："]
        for b in res.blocks:
            parts.append(f"- 第{b.page_start}页 第{b.line_start}-{b.line_end}行：{b.text.splitlines()[0]}")
        parts.append(
            f"\n（演示模式：未配置 LLM key，仅回显检索片段；"
            f"配置 {LLM_API_KEY_ENV} 后由模型归纳作答。）"
        )
        citations = [Citation(b.page_start, b.line_start, b.line_end) for b in res.blocks]
        return Answer(text="\n".join(parts), citations=citations, source=self.source)


def default_llm():
    """有 key（环境变量或本机 key 文件）→ 真实模型；无 key → 演示模式。"""
    if os.environ.get(LLM_API_KEY_ENV) or _read_key_file():
        return LLMClient()
    return FallbackLLM()


# ---------------------------------------------------------------- prompt ----

def _render_blocks(res: RetrievalResult) -> str:
    lines = []
    for b in res.blocks:
        lines.append(f"[第{b.page_start}页 第{b.line_start}-{b.line_end}行]\n{b.text}")
    return "\n\n".join(lines)


def build_prompt(res: RetrievalResult, title: str) -> tuple[str, str]:
    if res.kind == "direct":
        ctx = "\n".join(f"  {l.text}" for l in res.context)
        if res.span is not None:
            page, ls, le = res.span
            tgt = "\n".join(
                f"  {l.text}" for l in res.context
                if l.page == page and ls <= l.line <= le
            )
            system = (
                f"你是《{title}》的阅读助手。你只依据提供的原文与上下文回答，禁止编造。"
                "引用必须锚定选中片段，格式统一为「第X页 第Y-Z行」。"
            )
            user = (
                f"读者选中的文字（第{page}页 第{ls}-{le}行）：\n{tgt}\n\n"
                f"上下文（前后共 {len(res.context)} 行）：\n{ctx}\n\n"
                "请解释这段文字在书中的含义。回答开头先用「第X页 第Y-Z行」标注所解释的片段。"
            )
            return system, user
        t = res.target
        system = (
            f"你是《{title}》的阅读助手。你只依据提供的原文与上下文回答，禁止编造。"
            "引用必须锚定目标行，格式统一为「第X页 第Y行」。"
        )
        user = (
            f"目标行原文：\n  {t.text}\n\n"
            f"上下文（目标行前后共 {len(res.context)} 行）：\n{ctx}\n\n"
            f"问题：{res.query}\n"
            "请解释该句的含义。回答开头先用「第X页 第Y行」标注所解释的句子。"
        )
        return system, user
    system = (
        f"你是《{title}》的阅读助手。你只依据给定的原文片段回答，禁止引用片段之外的内容。"
        "每个论断后必须附引用，格式统一为「第X页 第Y-Z行」。"
    )
    user = (
        f"相关片段（每段含页行标注）：\n{_render_blocks(res)}\n\n"
        f"问题：{res.query}\n请归纳回答，每个论断后附引用。"
    )
    return system, user


# ---------------------------------------------------------------- 编排 ----

def answer_question(retriever, query: str, llm=None, title: str | None = None,
                    query_vec=None) -> Answer:
    """检索 → 生成 → 引用校验，返回最终回答。"""
    res = retriever.retrieve(query, query_vec)
    if title is None:
        title = load_meta().get("title", "本书")
    llm = llm or default_llm()
    return answer_from_result(res, llm, title)


def answer_from_result(res: RetrievalResult, llm, title: str) -> Answer:
    """生成 + 引用校验（供选区解释等已检索路径复用）。"""
    if res.kind == "error":
        return Answer(text=res.note or "无法回答", source="fallback")
    if isinstance(llm, FallbackLLM):
        return llm.answer(res, title)
    spans, page_ok = _anchor_for(res)
    system, user = build_prompt(res, title)
    text = llm.complete(system, user)
    citations = validate_citations(extract_citations(text), spans, page_ok)
    return Answer(text=text, citations=citations, source="llm")
