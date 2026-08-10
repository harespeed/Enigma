"""嵌入封装：bge-small-zh-v1.5，512 维，输出 L2 归一化。

bge 检索约定：query 加指令前缀，passage 不加（见 config.QUERY_INSTRUCTION）。
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL, QUERY_INSTRUCTION

_embedder: "Embedder | None" = None


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)

    @property
    def dim(self) -> int:
        # sentence-transformers ≥5.7 更名；兼容旧版本
        getter = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        return getter()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            [QUERY_INSTRUCTION + text], normalize_embeddings=True, show_progress_bar=False
        )[0]


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
