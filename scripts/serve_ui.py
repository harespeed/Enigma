"""启动 BookChat 聊天界面（M5）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookchat.ui import build_app

if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7860)
