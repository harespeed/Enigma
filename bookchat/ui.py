"""M5 UI：智能阅读器 —— 书库 + 阅读器（上书下文 + 框选解释）。

- 「书库」Tab：列出全部已入库书籍，选择后打开；
- 「阅读器」Tab：上方内嵌可选中书籍（EPUB 文本 / PDF 页图+文本层），下方聊天；
- 在书中框选文字 → 点「解释选中文字」（JS 抓取 iframe 内选区）→ 定位页行 → LLM 解释；
- 也可手动提问（第X页第Y行 / 语义），保留双路检索。
"""
from __future__ import annotations

import gradio as gr

from .answer import answer_from_result, answer_question, default_llm
from .parse import load_book, load_library
from .reader import render_book_html
from .retrieve import Retriever
from .selection import match_selection

# 抓取书籍 iframe 内的文本选区；无选区时退回输入框内容
_SELECT_JS = """(sel) => {
  const f = document.querySelector('iframe');
  const d = f ? (f.contentDocument || f.contentWindow.document) : document;
  const s = d.getSelection();
  const t = s ? s.toString().trim() : '';
  return t || sel;
}"""


def build_app() -> gr.Blocks:
    llm = default_llm()
    _retrievers: dict[str, Retriever] = {}

    def retriever_for(book_id: str) -> Retriever:
        if book_id not in _retrievers:
            lines, _ = load_book(book_id)
            _retrievers[book_id] = Retriever(lines, book_id=book_id)
        return _retrievers[book_id]

    def choices():
        return [(f"{e['title']}（{e['fmt']} | {e['total_pages']}页）", e["book_id"]) for e in load_library()]

    def open_book(book_id, history):
        if not book_id:
            return history, "", "请先在书库选择书籍", "", None
        html, title = render_book_html(book_id)
        return history, html, f"### {title}", "", book_id

    def ask(history, message, book_id):
        if not book_id:
            history.append({"role": "assistant", "content": "请先在「书库」打开一本书"})
            return history, ""
        if not message.strip():
            return history, ""
        lines, meta = load_book(book_id)
        ans = answer_question(retriever_for(book_id), message, llm=llm, title=meta["title"])
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": ans.text})
        return history, ""

    def explain(history, sel_text, book_id):
        if not book_id:
            history.append({"role": "assistant", "content": "请先在「书库」打开一本书"})
            return history, ""
        if not sel_text.strip():
            history.append({"role": "assistant", "content": "请先在书中框选文字（或直接在输入框输入）"})
            return history, ""
        lines, meta = load_book(book_id)
        span = match_selection(lines, sel_text)
        if span is None:
            history.append({
                "role": "assistant",
                "content": f"未能在《{meta['title']}》中定位选中文字，请重试或换一段再选",
            })
            return history, ""
        res = retriever_for(book_id).retrieve_span(span, sel_text)
        ans = answer_from_result(res, llm, meta["title"])
        history.append({"role": "user", "content": f"（框选解释）{sel_text[:120]}"})
        history.append({"role": "assistant", "content": ans.text})
        return history, ""

    with gr.Blocks(title="BookChat 智能阅读器") as demo:
        book_state = gr.State(None)
        with gr.Tab("书库"):
            book_dd = gr.Dropdown(choices=choices(), label="书籍")
            gr.Markdown("导入新书：`python scripts/ingest_book.py <book.pdf|book.epub>`，然后点刷新")
            with gr.Row():
                refresh_btn = gr.Button("刷新书库")
                open_btn = gr.Button("打开阅读器", variant="primary")
        with gr.Tab("阅读器"):
            title_md = gr.Markdown("请先在「书库」选择并打开一本书")
            frame = gr.HTML()
            sel_box = gr.Textbox(label="选中文字（在书中框选后点下方按钮自动填入）", lines=2)
            explain_btn = gr.Button("解释选中文字")
            chat = gr.Chatbot(height=300, label="对话")
            qbox = gr.Textbox(
                placeholder="或手动提问：第 X 页 第 Y 行是什么意思 / 这一章讲了什么", show_label=False
            )

        open_btn.click(open_book, [book_dd, chat], [chat, frame, title_md, qbox, book_state])
        explain_btn.click(explain, [chat, sel_box, book_state], [chat, sel_box], js=_SELECT_JS)
        qbox.submit(ask, [chat, qbox, book_state], [chat, qbox])
    return demo
