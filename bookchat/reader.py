"""阅读器渲染：把书渲染成可选中文本的 HTML（iframe srcdoc 内嵌）。

- EPUB：段落化文本（每行一个 ``<p>``，带 data-page/data-line）；
- PDF：页图 + 绝对定位文本层（PyMuPDF 布局），文本为真实 DOM 节点，可框选。

框选内容由 UI 端 JS 读取，交给 ``selection.match_selection`` 定位到页行。
"""
from __future__ import annotations

import base64
from html import escape

import fitz  # PyMuPDF

from .parse import load_book

_PAGE_WIDTH = 640  # 渲染页宽（px）


def render_book_html(book_id: str) -> tuple[str, str]:
    """返回 (iframe srcdoc HTML, 标题)。"""
    lines, meta = load_book(book_id)
    if meta["fmt"] == "epub":
        return _render_epub(lines, meta), meta["title"]
    return _render_pdf(meta), meta["title"]


def _shell(title: str, body: str) -> str:
    css = (
        "body{font-family:Georgia,'Songti SC',serif;line-height:1.75;"
        "max-width:760px;margin:0 auto;padding:20px 24px;color:#1a1a1a}"
        "h1{font-size:1.4em;margin:0 0 4px}"
        ".meta{color:#888;font-size:.85em;margin-bottom:18px}"
        "p{margin:5px 0;text-align:justify}"
        ".page{position:relative;margin:0 auto 14px;box-shadow:0 1px 4px rgba(0,0,0,.25)}"
    )
    return (
        f"<html><head><meta charset='utf-8'><style>{css}</style></head>"
        f"<body><h1>{escape(title)}</h1>{body}</body></html>"
    )


def _render_epub(lines, meta) -> str:
    parts = [f"<div class='meta'>EPUB · 虚拟分页 {meta['total_pages']} 页（页=章节，行=段落）</div>"]
    for l in lines:
        parts.append(f'<p data-page="{l.page}" data-line="{l.line}">{escape(l.text)}</p>')
    return _shell(meta["title"], "".join(parts))


def _render_pdf(meta) -> str:
    doc = fitz.open(meta["source"])
    scale = _PAGE_WIDTH / doc[0].rect.width
    parts: list[str] = []
    try:
        for pno in range(doc.page_count):
            page = doc[pno]
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            img_b64 = base64.b64encode(pix.tobytes("png")).decode()
            spans: list[str] = []
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:  # 仅文本块
                    continue
                for bline in block["lines"]:
                    for sp in bline["spans"]:
                        if not sp["text"].strip():
                            continue
                        x0, y0, _, _ = sp["bbox"]
                        spans.append(
                            f'<span style="position:absolute;left:{x0 * scale:.1f}px;'
                            f'top:{y0 * scale:.1f}px;font-size:{sp["size"] * scale:.1f}px;'
                            f'line-height:{sp["size"] * scale * 1.4:.1f}px">'
                            f'{escape(sp["text"])}</span>'
                        )
            parts.append(
                f'<div class="page" style="width:{pix.width}px;height:{pix.height}px">'
                f'<img src="data:image/png;base64,{img_b64}" '
                f'style="width:{pix.width}px;height:{pix.height}px">{"".join(spans)}</div>'
            )
    finally:
        doc.close()
    return _shell(meta["title"], "".join(parts))
