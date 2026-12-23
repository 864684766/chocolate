"""文本规范化（processing 阶段，与 feed chunk 映射前清洗一致）。"""

from __future__ import annotations

import re
import unicodedata


def normalize_text_for_vector(text: str) -> str:
    """将文本规范化用于分块与稳定 ID 生成。

    参数:
        text: 原始文本。

    返回:
        str: NFKC 规范化并折叠空白后的文本。
    """
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    printable = "".join(
        ch for ch in normalized if (ch.isprintable() or ch in ("\n", "\t", " "))
    )
    return re.sub(r"\s+", " ", printable).strip()
