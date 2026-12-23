"""
模型加载器注册表。

职责：注册 OCR/ASR/Caption 等 processing 所需加载器；
何时调用：import app.infra.models 时自动执行。
"""

from .loaders import (
    ModelLoader,
    ModelType,
    CLIPLoader,
    SentenceTransformerLoader,
    TransformersLoader,
    WhisperLoader,
)


def register_default_loaders() -> None:
    """注册喂养 processing 使用的默认模型加载器。"""
    ModelLoader.register_loader(ModelType.SENTENCE_TRANSFORMER, SentenceTransformerLoader)
    ModelLoader.register_loader(ModelType.TRANSFORMERS, TransformersLoader)
    ModelLoader.register_loader(ModelType.WHISPER, WhisperLoader)
    ModelLoader.register_loader(ModelType.CLIP, CLIPLoader)


register_default_loaders()
