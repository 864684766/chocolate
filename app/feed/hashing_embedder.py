"""哈希技巧 Embedder（与 media.ai HashingEmbedder 语义一致）。"""

import hashlib


def _extract_features(text: str) -> list[str]:
    """提取 bigram 特征。"""
    normalized = text.strip().lower()
    if len(normalized) < 2:
        return [normalized] if normalized else []
    return [normalized[i : i + 2] for i in range(len(normalized) - 1)]


def _stable_bucket(feature: str, dimension: int) -> int:
    """特征哈希到桶索引。"""
    digest = hashlib.md5(feature.encode("utf-8")).hexdigest()
    return int(digest, 16) % dimension


def _l2_normalize(vector: list[float]) -> list[float]:
    """L2 归一化。"""
    norm = sum(value * value for value in vector) ** 0.5
    if norm <= 0:
        return vector
    return [value / norm for value in vector]


class HashingEmbedder:
    """本地确定性 Embedder。"""

    def __init__(self, dimension: int) -> None:
        """记录向量维度。"""
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量向量化。"""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        """单条文本向量化。"""
        vector = [0.0] * self.dimension
        for feature in _extract_features(text):
            vector[_stable_bucket(feature, self.dimension)] += 1.0
        return _l2_normalize(vector)
