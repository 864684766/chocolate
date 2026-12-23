"""
通用模型加载器模块。

提供 OCR/ASR/Caption 等多媒体 processing 的统一模型加载与缓存。
"""

from .loaders import (
    ModelLoader,
    ModelType,
    LoaderConfig,
    ModelLoaderBase,
    SentenceTransformerLoader,
    TransformersLoader,
    WhisperLoader,
    CLIPLoader,
)
from . import registry  # 触发自动注册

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
