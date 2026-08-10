"""启动 OpenAI 兼容 API 服务（127.0.0.1:8000）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

if __name__ == "__main__":
    uvicorn.run("bookchat.api_server:app", host="127.0.0.1", port=8000)
