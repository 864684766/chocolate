"""chunk_id 生成（media.ai 契约：document_id:index）。"""


def build_chunk_id(document_id: str, index: int) -> str:
    """生成 chunk_id。

    参数:
        document_id: 文档 id。
        index: 块序号。

    返回:
        str: 如 demo-doc:0。
    """
    return f"{document_id}:{index}"
