"""M2 数据层：Milvus collection ``bookchat``（多书，块级向量）。

多书设计：
- ``book_id`` VARCHAR 标量字段，语义搜索按书过滤（filter: book_id == "..."）；
- 主键 ``id`` = book_no * 1_000_000 + 块内序号（book_no 由入库时分配，全局唯一）；
- 直查走内存行索引（data/books/<book_id>/book_lines.json），不走 Milvus；
- 旧 schema（无 book_id）自动迁移：检测字段缺失 → 重建。
"""
from __future__ import annotations

import numpy as np
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from pymilvus.milvus_client.index import IndexParams

from .config import COLLECTION, DIM, INDEX_PARAMS, MILVUS_URI, SEARCH_PARAMS, TOP_K, VECTOR_FIELD
from .parse import Block

ID_BASE = 1_000_000  # 每本书的主键段大小

SCHEMA = CollectionSchema(
    fields=[
        FieldSchema("id", DataType.INT64, is_primary=True),
        FieldSchema("book_id", DataType.VARCHAR, max_length=255),
        FieldSchema("page_start", DataType.INT64),
        FieldSchema("page_end", DataType.INT64),
        FieldSchema("line_start", DataType.INT64),
        FieldSchema("line_end", DataType.INT64),
        FieldSchema("text", DataType.VARCHAR, max_length=65535),
        FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=DIM),
    ],
    description="BookChat 语义检索块（单页内行聚合，多书，引用范围 = 块内首行至末行）",
)


def get_client() -> MilvusClient:
    return MilvusClient(uri=MILVUS_URI)


def _index_params() -> IndexParams:
    ip = IndexParams()
    ip.add_index(
        field_name=VECTOR_FIELD,
        index_type=INDEX_PARAMS["index_type"],
        metric_type=INDEX_PARAMS["metric_type"],
        params=INDEX_PARAMS["params"],
    )
    return ip


def ensure_collection(client: MilvusClient, drop: bool = False) -> None:
    """幂等建集并加载；``drop=True`` 或 schema 不匹配（旧版单书）时重建。"""
    if drop and client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    if not client.has_collection(COLLECTION):
        client.create_collection(COLLECTION, schema=SCHEMA, index_params=_index_params())
    else:
        info = client.describe_collection(COLLECTION)
        fields = {f["name"] for f in info["fields"]}
        if "book_id" not in fields:
            client.drop_collection(COLLECTION)
            client.create_collection(COLLECTION, schema=SCHEMA, index_params=_index_params())
    client.load_collection(COLLECTION)


def index_blocks(
    client: MilvusClient, blocks: list[Block], embeddings: np.ndarray,
    book_id: str, book_no: int,
) -> None:
    rows = [
        {
            "id": book_no * ID_BASE + b.id,
            "book_id": book_id,
            "page_start": b.page_start,
            "page_end": b.page_end,
            "line_start": b.line_start,
            "line_end": b.line_end,
            "text": b.text,
            "embedding": embeddings[i].tolist(),
        }
        for i, b in enumerate(blocks)
    ]
    client.insert(COLLECTION, rows)
    client.flush(COLLECTION)  # 立即落盘可见，否则 row_count/搜索拿不到新数据


def search_blocks(
    client: MilvusClient, query_vec: np.ndarray, k: int = TOP_K, book_id: str | None = None
) -> list[Block]:
    filter_ = f'book_id == "{book_id}"' if book_id else None
    res = client.search(
        COLLECTION,
        data=[query_vec.tolist()],
        limit=k,
        search_params=SEARCH_PARAMS,
        output_fields=["book_id", "page_start", "page_end", "line_start", "line_end", "text"],
        filter=filter_,
    )
    out: list[Block] = []
    for hit in res[0]:
        e = hit["entity"]
        out.append(
            Block(
                id=hit["id"],
                page_start=e["page_start"],
                page_end=e["page_end"],
                line_start=e["line_start"],
                line_end=e["line_end"],
                text=e["text"],
            )
        )
    return out


def delete_blocks(client: MilvusClient, book_id: str) -> None:
    """按书删除全部块（删书/覆盖重导时清理，防主键段复用冲突）。"""
    client.delete(COLLECTION, filter=f'book_id == "{book_id}"')
    client.flush(COLLECTION)
