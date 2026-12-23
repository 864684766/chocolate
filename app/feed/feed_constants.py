"""喂养层常量（与 media.ai ingestion 契约对齐）。"""

# Job 状态
JOB_STATUS_PENDING = "pending"
JOB_STATUS_RUNNING = "running"
JOB_STATUS_COMPLETED = "completed"
JOB_STATUS_FAILED = "failed"

# Embedding provider
EMBEDDING_PROVIDER_HASHING = "hashing"
EMBEDDING_PROVIDER_ZHIPU = "zhipu"
DEFAULT_EMBEDDING_PROVIDER = EMBEDDING_PROVIDER_HASHING
DEFAULT_EMBEDDING_DIMENSION = 256

# PG 表名
TABLE_DOCUMENTS = "documents"
TABLE_CHUNKS = "chunks"

# Neo4j 标签与关系
LABEL_DOCUMENT = "Document"
LABEL_CHUNK = "Chunk"
REL_HAS_CHUNK = "HAS_CHUNK"
REL_NEXT = "NEXT"
CHUNK_VECTOR_INDEX = "chunk_embedding_index"

# API 路由前缀
FEED_API_PREFIX = "/feed/v1"

# 智谱 embedding API
ZHIPU_EMBEDDING_MODEL = "embedding-2"
ZHIPU_EMBEDDINGS_PATH = "/embeddings"
