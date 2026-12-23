"""
模型加载器模块。

每个模型类型独立文件，供多媒体 processing 使用。
"""

from .base import ModelLoader, ModelType, LoaderConfig, ModelLoaderBase
from .sentence_transformer import SentenceTransformerLoader
from .transformers import TransformersLoader
from .whisper import WhisperLoader
from .clip import CLIPLoader

__all__ = [
    "ModelLoader",
    "ModelType",
    "LoaderConfig",
    "ModelLoaderBase",
    "SentenceTransformerLoader",
    "TransformersLoader",
    "WhisperLoader",
    "CLIPLoader",
]
