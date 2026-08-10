"""运行时设置：LLM 配置等，持久化到 data/settings.json。

- 默认值回退：环境变量 / 本机 key 文件（config.LLM_*）；
- UI「模型配置」板块修改后保存，重启仍生效；
- ``Settings.llm_client()`` 构造与配置一致的 LLM 客户端。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import (
    DATA_DIR, EMBED_MODEL, LLM_API_KEY_ENV, LLM_API_KEY_FILE, LLM_BASE_URL, LLM_MODEL,
)

SETTINGS_FILE = DATA_DIR / "settings.json"

_FIELDS = ("llm_model", "llm_base_url", "llm_api_key", "temperature")


@dataclass
class Settings:
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""  # 留空 = 用环境变量/本机 key 文件
    temperature: float = 0.3

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "Settings":
        s = cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for k in _FIELDS:
                if k in data:
                    setattr(s, k, data[k])
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        return s

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    def effective(self) -> dict:
        """生效配置（设置为空时回退环境变量默认）。"""
        return {
            "model": self.llm_model or LLM_MODEL,
            "base_url": self.llm_base_url or LLM_BASE_URL,
            "api_key": self.llm_api_key or os.environ.get(LLM_API_KEY_ENV) or "",
        }

    def llm_client(self):
        from .answer import LLMClient

        return LLMClient(
            api_key=self.llm_api_key or None,
            base_url=self.llm_base_url or None,
            model=self.llm_model or None,
        )

    def test_connection(self) -> tuple[bool, str]:
        """发一条最小请求验证 LLM 连通性。"""
        try:
            client = self.llm_client()
            t0 = time.perf_counter()
            reply = client.complete("你是连接测试助手", "请只回复两个字：正常", temperature=0)
            ms = (time.perf_counter() - t0) * 1000
            return True, f"连接成功（{ms:.0f}ms）：{reply[:60]}"
        except Exception as e:  # noqa: BLE001
            return False, f"连接失败：{type(e).__name__}: {e}"


def status_text() -> str:
    """设置面板状态摘要：LLM / 嵌入模型 / Milvus。"""
    s = Settings.load()
    eff = s.effective()
    if s.llm_api_key:
        key_src = "UI 设置"
    elif os.environ.get(LLM_API_KEY_ENV):
        key_src = "环境变量"
    elif LLM_API_KEY_FILE.exists():
        key_src = f"本机 key 文件（{LLM_API_KEY_FILE}）"
    else:
        key_src = "未配置（将使用演示模式）"
    try:
        from .store import get_client

        colls = get_client().list_collections()
        mil = f"已连接（collections: {colls}）"
    except Exception as e:  # noqa: BLE001
        mil = f"连接失败：{e}"
    return (
        f"- **LLM**：{eff['model']} @ {eff['base_url']}（key: {key_src}，temperature={s.temperature}）\n"
        f"- **嵌入模型**：{EMBED_MODEL}\n"
        f"- **Milvus**：{mil}"
    )
