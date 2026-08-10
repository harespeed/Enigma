"""阅读器渲染：按页窗口渲染可选中文本（iframe srcdoc 内嵌）。

- EPUB：虚拟分页（页=章节），每页段落化文本（带 data-page/data-line）；
- PDF：页图 + 绝对定位文本层（PyMuPDF 布局），文本为真实 DOM 节点，可框选；
- 只渲染当前窗口（当前页 ± window），避免整本书（2000 页）进 DOM 卡死浏览器。

框选内容由 UI 端 JS 读取，交给 ``selection.match_selection`` 定位到页行。
"""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import fitz  # PyMuPDF

from .config import DATA_DIR
from .parse import load_book

_PAGE_WIDTH = 640  # 渲染页宽（px）


def book_page_count(book_id: str, data_dir: Path | None = None) -> int:
    _, meta = load_book(book_id, data_dir or DATA_DIR)
    return meta["total_pages"]


def render_pages(book_id: str, center: int, window: int = 1,
                 data_dir: Path | None = None) -> tuple[str, str]:
    """渲染 [center-window, center+window] 页；返回 (iframe srcdoc, 标题)。"""
    lines, meta = load_book(book_id, data_dir or DATA_DIR)
    total = meta["total_pages"]
    lo = max(1, min(center - window, total))
    hi = min(total, max(center + window, 1))
    if meta["fmt"] == "epub":
        body = "".join(_render_epub_page(lines, meta, p) for p in range(lo, hi + 1))
    else:
        doc = fitz.open(meta["source"])
        try:
            body = "".join(_render_pdf_page(doc, meta, p) for p in range(lo, hi + 1))
        finally:
            doc.close()
    return _shell(meta["title"], body), meta["title"]


def _shell(title: str, body: str) -> str:
    css = (
        "body{font-family:Georgia,'Songti SC',serif;line-height:1.75;"
        "max-width:760px;margin:0 auto;padding:20px 24px;color:#1a1a1a}"
        "h1{font-size:1.4em;margin:0 0 4px}"
        ".meta{color:#888;font-size:.85em;margin-bottom:18px}"
        "p{margin:5px 0;text-align:justify}"
        ".pm{text-align:center;color:#888;margin:14px 0 2px}"
        ".page{position:relative;margin:0 auto 14px;box-shadow:0 1px 4px rgba(0,0,0,.25)}"
    )
    return (
        f"<html><head><meta charset='utf-8'><style>{css}</style></head>"
        f"<body><h1>{escape(title)}</h1>{body}</body></html>"
    )


def _render_epub_page(lines, meta, page: int) -> str:
    parts = [f"<div class='pm'>—— 第 {page} 页 ——</div>"]
    for l in lines:
        if l.page != page:
            continue
        parts.append(f'<p data-page="{l.page}" data-line="{l.line}">{escape(l.text)}</p>')
    if len(parts) == 1:
        parts.append("<p class='meta'>（本页无内容）</p>")
    return "".join(parts)


def _render_pdf_page(doc, meta, printed_page: int) -> str:
    parts = [f"<div class='pm'>—— 第 {printed_page} 页 ——</div>"]
    phys = meta.get("page_map", {}).get(printed_page, printed_page)
    if not (1 <= phys <= doc.page_count):
        parts.append("<p class='meta'>（页码超出范围）</p>")
        return "".join(parts)
    page = doc[phys - 1]
    scale = _PAGE_WIDTH / page.rect.width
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
    return "".join(parts)
