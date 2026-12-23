"""喂养数据模型（对齐 media.ai IngestionDocument / IngestionChunk）。"""

from pydantic import BaseModel, Field


class FeedDocument(BaseModel):
    """待写入 PG 的文档。"""

    document_id: str = Field(description="文档 id，幂等键")
    project_id: str = Field(description="项目 id，检索过滤")
    source: str = Field(default="", description="来源说明")
    text: str = Field(description="清洗后全文")


class FeedChunk(BaseModel):
    """待写入 PG/Neo4j 的 chunk。"""

    chunk_id: str = Field(description="格式 document_id:index")
    document_id: str = Field(description="所属文档 id")
    project_id: str = Field(description="项目 id")
    index: int = Field(description="文档内序号，从 0 起")
    text: str = Field(description="chunk 文本")
    source: str = Field(default="", description="来源")


class FeedJobRecord(BaseModel):
    """异步喂养 Job 记录。"""

    job_id: str = Field(description="Job id")
    project_id: str = Field(description="项目 id")
    document_id: str = Field(description="文档 id")
    status: str = Field(description="pending/running/completed/failed")
    chunks_written: int = Field(default=0, description="写入 chunk 数")
    error_message: str = Field(default="", description="失败原因")
    accepted_count: int = Field(default=0, description="接受文件数")
    rejected: list[dict[str, str]] = Field(default_factory=list, description="拒绝文件")
