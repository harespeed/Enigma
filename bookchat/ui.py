"""M5 UI：智能阅读器 —— 书库 + 阅读器（上书下文 + 框选解释）+ 模型配置 + API。

- 「书库」Tab：列出全部已入库书籍，选择后打开；
- 「阅读器」Tab：上方按页窗口渲染书籍（EPUB 文本 / PDF 页图+文本层），支持
  上一页/下一页/跳页；下方聊天。框选文字 → 「解释选中文字」→ 定位页行 → LLM 解释；
- 多轮记忆：上一轮回答的有效引用自动注入下一轮语义提问（延续话题）；
- 「模型配置」Tab：运行时修改 LLM 参数，持久化并即时生效；
- 「API」Tab：OpenAI 兼容接口文档（:8000）+ 快速测试。
"""
from __future__ import annotations

import gradio as gr

from .answer import answer_from_result, answer_question
from .parse import Line, load_book, load_library
from .reader import book_page_count, render_pages
from .retrieve import Retriever
from .selection import match_selection
from .settings import Settings, status_text

# 抓取书籍 iframe 内的文本选区；无选区时退回输入框内容
_SELECT_JS = """(sel) => {
  const f = document.querySelector('iframe');
  const d = f ? (f.contentDocument || f.contentWindow.document) : document;
  const s = d.getSelection();
  const t = s ? s.toString().trim() : '';
  return t || sel;
}"""

_API_DOCS = """### 端点（服务：`python scripts/serve_api.py`，默认 127.0.0.1:8000）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/models` | 模型列表 |
| GET | `/v1/books` | 书库列表 |
| POST | `/v1/chat/completions` | 书籍问答（OpenAI 兼容） |

**curl 示例**

```bash
curl http://127.0.0.1:8000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"messages": [{"role": "user", "content": "第 3 页 第 4 行 是什么意思"}], "book_id": "test_book"}'
```

**说明**
- 响应为 OpenAI 格式，另附扩展字段：`book_id`、`latency_ms`、`citations`（页行引用）
- `book_id` 缺省取书库第一本；`stream` 暂不支持
- 本界面（Gradio）自带 API：`/gradio_api`（open_book / ask / explain）"""

_settings_cache = {"cfg": None, "llm": None}


def get_llm():
    """按当前设置惰性构建 LLM 客户端（配置变化时重建）。"""
    s = Settings.load()
    cfg = (s.llm_model, s.llm_base_url, s.llm_api_key, s.temperature)
    if cfg != _settings_cache["cfg"]:
        _settings_cache["cfg"] = cfg
        _settings_cache["llm"] = s.llm_client()
    return _settings_cache["llm"]


def _cited_lines(lines: list[Line], ans) -> list[dict]:
    """回答的有效行级引用 → Line 字典列表（多轮上下文注入用）。"""
    out: list[dict] = []
    for c in ans.citations:
        if not c.valid or c.line_start is None:
            continue
        for l in lines:
            if l.page == c.page and c.line_start <= l.line <= c.line_end:
                out.append({"page": l.page, "line": l.line, "text": l.text})
    return out


def _lines_from_state(state) -> list[Line] | None:
    if not state:
        return None
    return [Line(d["page"], d["line"], d["text"]) for d in state]


def build_app() -> gr.Blocks:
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
            return history, "", "请先在书库选择书籍", "", None, 1, None
        html, title = render_pages(book_id, 1)
        total = book_page_count(book_id)
        return history, html, f"### {title} · 1/{total}", "", book_id, 1, None

    def go(delta, book_id, page):
        if not book_id:
            return "", "请先打开一本书", 1
        total = book_page_count(book_id)
        p = min(max(1, page + delta), total)
        html, title = render_pages(book_id, p)
        return html, f"### {title} · {p}/{total}", p

    def jump(book_id, page_str):
        if not book_id:
            return "", "请先打开一本书", 1
        try:
            p = int(page_str)
        except ValueError:
            p = 1
        total = book_page_count(book_id)
        p = min(max(1, p), total)
        html, title = render_pages(book_id, p)
        return html, f"### {title} · {p}/{total}", p

    def ask(history, message, book_id, last_cites):
        if not book_id:
            history.append({"role": "assistant", "content": "请先在「书库」打开一本书"})
            return history, "", None
        if not message.strip():
            return history, "", last_cites
        lines, meta = load_book(book_id)
        ans = answer_question(retriever_for(book_id), message, llm=get_llm(),
                              title=meta["title"], extra_lines=_lines_from_state(last_cites))
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": ans.text})
        return history, "", _cited_lines(lines, ans)

    def explain(history, sel_text, book_id, last_cites):
        if not book_id:
            history.append({"role": "assistant", "content": "请先在「书库」打开一本书"})
            return history, "", None
        if not sel_text.strip():
            history.append({"role": "assistant", "content": "请先在书中框选文字（或直接在输入框输入）"})
            return history, "", last_cites
        lines, meta = load_book(book_id)
        span = match_selection(lines, sel_text)
        if span is None:
            history.append({
                "role": "assistant",
                "content": f"未能在《{meta['title']}》中定位选中文字，请重试或换一段再选",
            })
            return history, "", last_cites
        res = retriever_for(book_id).retrieve_span(span, sel_text)
        ans = answer_from_result(res, get_llm(), meta["title"], lines=lines,
                                 extra_lines=_lines_from_state(last_cites))
        history.append({"role": "user", "content": f"（框选解释）{sel_text[:120]}"})
        history.append({"role": "assistant", "content": ans.text})
        return history, "", _cited_lines(lines, ans)

    def save_settings(model, url, key, temp):
        s = Settings(llm_model=model.strip(), llm_base_url=url.strip(),
                     llm_api_key=key.strip(), temperature=temp)
        s.save()
        return status_text(), f"已保存并生效：{s.effective()['model']}"

    def test_settings(model, url, key, temp):
        s = Settings(llm_model=model.strip(), llm_base_url=url.strip(),
                     llm_api_key=key.strip(), temperature=temp)
        _, msg = s.test_connection()
        return msg

    def api_test(question, book_id):
        from .api_server import ChatRequest, chat_completions
        from fastapi import HTTPException

        try:
            resp = chat_completions(ChatRequest(
                messages=[{"role": "user", "content": question}], book_id=book_id or None,
            ))
            content = resp["choices"][0]["message"]["content"]
            cites = ", ".join(
                f"第{c['page']}页" + (f" 第{c['line_start']}-{c['line_end']}行" if c["line_start"] else "")
                for c in resp["citations"] if c["valid"]
            ) or "（无）"
            return (f"**回答**（{resp['latency_ms']}ms · book={resp['book_id']}）：\n"
                    f"{content}\n\n**引用**：{cites}")
        except HTTPException as e:
            return f"错误：{e.detail}"

    with gr.Blocks(title="BookChat 智能阅读器") as demo:
        book_state = gr.State(None)
        page_state = gr.State(1)
        last_cites = gr.State(None)

        with gr.Tab("书库"):
            book_dd = gr.Dropdown(choices=choices(), label="书籍")
            gr.Markdown("导入新书：`python scripts/ingest_book.py <book.pdf|book.epub>`；删除：`python scripts/delete_book.py <book_id>`，然后点刷新")
            with gr.Row():
                refresh_btn = gr.Button("刷新书库")
                open_btn = gr.Button("打开阅读器", variant="primary")
        with gr.Tab("阅读器"):
            title_md = gr.Markdown("请先在「书库」选择并打开一本书")
            frame = gr.HTML()
            with gr.Row():
                prev_btn = gr.Button("◀ 上一页")
                page_input = gr.Textbox(value="1", show_label=False, scale=1, min_width=60)
                jump_btn = gr.Button("跳页")
                next_btn = gr.Button("下一页 ▶")
            sel_box = gr.Textbox(label="选中文字（在书中框选后点下方按钮自动填入）", lines=2)
            explain_btn = gr.Button("解释选中文字")
            chat = gr.Chatbot(height=280, label="对话")
            qbox = gr.Textbox(
                placeholder="或手动提问：第 X 页 第 Y 行是什么意思 / 这一章讲了什么", show_label=False
            )
        with gr.Tab("模型配置"):
            initial = Settings.load()
            m_model = gr.Textbox(label="模型", value=initial.llm_model,
                                 placeholder="留空 = 默认（当前环境配置）")
            m_url = gr.Textbox(label="Base URL", value=initial.llm_base_url,
                               placeholder="留空 = 默认（当前环境配置）")
            m_key = gr.Textbox(label="API Key（留空 = 环境变量或本机 key 文件）",
                               value=initial.llm_api_key, type="password")
            m_temp = gr.Slider(0.0, 1.0, value=initial.temperature, step=0.05, label="temperature")
            status_md = gr.Markdown(status_text())
            with gr.Row():
                save_btn = gr.Button("保存并生效", variant="primary")
                test_btn = gr.Button("测试连接")
            cfg_msg = gr.Markdown()
        with gr.Tab("API"):
            gr.Markdown(_API_DOCS)
            ap_q = gr.Textbox(label="快速测试：问题", value="这本书讲了哪些主题")
            ap_book = gr.Dropdown(choices=choices(), label="书籍（可选）")
            ap_btn = gr.Button("调用", variant="primary")
            ap_out = gr.Markdown()

        open_btn.click(open_book, [book_dd, chat],
                       [chat, frame, title_md, qbox, book_state, page_state, last_cites])
        refresh_btn.click(lambda: gr.Dropdown(choices=choices()), None, book_dd)
        prev_btn.click(lambda b, p: go(-1, b, p), [book_state, page_state], [frame, title_md, page_state])
        next_btn.click(lambda b, p: go(1, b, p), [book_state, page_state], [frame, title_md, page_state])
        jump_btn.click(jump, [book_state, page_input], [frame, title_md, page_state])
        qbox.submit(ask, [chat, qbox, book_state, last_cites], [chat, qbox, last_cites])
        explain_btn.click(explain, [chat, sel_box, book_state, last_cites], [chat, sel_box, last_cites], js=_SELECT_JS)
        save_btn.click(save_settings, [m_model, m_url, m_key, m_temp], [status_md, cfg_msg])
        test_btn.click(test_settings, [m_model, m_url, m_key, m_temp], cfg_msg)
        ap_btn.click(api_test, [ap_q, ap_book], ap_out)
    return demo
