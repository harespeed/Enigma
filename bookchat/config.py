"""BookChat 全局配置。"""

import os
from pathlib import Path

# ---- 路径 ----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BOOKS_DIR = DATA_DIR / "books"

# ---- Milvus ----
MILVUS_URI = "http://localhost:19530"
COLLECTION = "bookchat"
VECTOR_FIELD = "embedding"
DIM = 512  # bge-small-zh-v1.5
INDEX_PARAMS = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 16, "efConstruction": 200},
}
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}

# ---- 嵌入模型 ----
LOCAL_MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
# 优先加载本地模型（本机无法直连 huggingface.co，模型已从 ModelScope 拉取）；
# 无本地副本时回退到 HF hub 在线加载。
EMBED_MODEL = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else "BAAI/bge-small-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# ---- LLM（M4；环境变量驱动，不硬编码 key，遵循团队配置规范）----
LLM_API_KEY_ENV = "BOOKCHAT_LLM_API_KEY"
# 本机 key 文件约定（团队规范：密钥不入源码；文件在仓库外）
LLM_API_KEY_FILE = Path(
    os.environ.get("BOOKCHAT_LLM_API_KEY_FILE", str(Path.home() / "Fu" / "dpsk_api"))
)
LLM_BASE_URL = os.environ.get("BOOKCHAT_LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.environ.get("BOOKCHAT_LLM_MODEL", "deepseek-chat")
# ---- 分块（spec §6：默认 5-10 行/块，块间重叠 2 行）----
BLOCK_SIZE = 8
BLOCK_OVERLAP = 2

# ---- 直查（spec §7.2：目标行 ± 上下文窗口）----
CONTEXT_WINDOW = 5

# ---- 语义检索 ----
TOP_K = 5
