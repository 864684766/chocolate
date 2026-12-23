"""智谱 API Embedder。"""

import os

import httpx

from app.feed import feed_constants as fc
from app.feed.feed_settings import load_zhipu_api_base, load_zhipu_api_key
from app.feed.hashing_embedder import HashingEmbedder


class ZhipuApiEmbedder:
    """调用智谱 embedding-2 API。"""

    def __init__(self, dimension: int) -> None:
        """记录目标维度。"""
        self.dimension = dimension
        self._api_key = load_zhipu_api_key()
        self._api_base = load_zhipu_api_base()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量向量化。"""
        if not self._api_key:
            raise RuntimeError("ZHIPU_API_KEY 未配置")
        url = f"{self._api_base.rstrip('/')}{fc.ZHIPU_EMBEDDINGS_PATH}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        payload = {"model": fc.ZHIPU_EMBEDDING_MODEL, "input": texts}
        response = httpx.post(url, headers=headers, json=payload, timeout=60.0)
        response.raise_for_status()
        data = response.json()["data"]
        vectors = [item["embedding"] for item in data]
        return [_fit_dimension(vector, self.dimension) for vector in vectors]


def _fit_dimension(vector: list[float], dimension: int) -> list[float]:
    """裁剪或补零到目标维度。"""
    if len(vector) == dimension:
        return vector
    if len(vector) > dimension:
        return vector[:dimension]
    return vector + [0.0] * (dimension - len(vector))


def build_embedder(provider: str, dimension: int):
    """按 provider 构造 Embedder。"""
    if provider == fc.EMBEDDING_PROVIDER_ZHIPU:
        try:
            return ZhipuApiEmbedder(dimension=dimension)
        except Exception:
            return HashingEmbedder(dimension=dimension)
    return HashingEmbedder(dimension=dimension)
