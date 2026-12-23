"""
巧克力喂养服务配置管理。

职责：从 config/app_config.json 读取 processing / ingestion / server 等段；
何时调用：main.py、feed capabilities、rag processing 流水线各阶段。
简例：get_config_manager().get_config("ingestion") → supported_extensions
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional


class ConfigManager:
    """配置管理器：从 JSON 文件加载喂养与多媒体 processing 配置。"""

    def __init__(self, config_file: str = "config/app_config.json") -> None:
        """初始化并加载配置文件。

        参数:
            config_file: 相对项目根的 JSON 路径。
        """
        self.config_file = config_file
        self._config_data = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """从 JSON 文件加载配置。

        返回:
            完整配置字典。
        """
        project_root = Path(__file__).parent.parent
        config_path = project_root / self.config_file
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception as exc:
            raise RuntimeError(f"无法加载配置文件 {self.config_file}: {exc}") from exc

    def get_config(self, section: Optional[str] = None) -> Dict[str, Any]:
        """获取配置数据。

        参数:
            section: 配置段名；None 返回全文。
        返回:
            配置字典。
        """
        if section:
            return self._config_data.get(section, {})
        return self._config_data

    def get_cache_config(self) -> Dict[str, Any]:
        """获取模型实例缓存配置。"""
        return self._config_data.get("cache", {})

    def get_server_config(self) -> Dict[str, Any]:
        """获取 API 服务器 host/port 配置。"""
        return self._config_data.get("server", {})

    def get_media_processing_config(self) -> Dict[str, Any]:
        """获取多媒体 processing 配置（OCR/ASR/caption/chunking）。"""
        return self._config_data.get("media_processing", {})

    def get_image_captioning_config(self) -> Dict[str, Any]:
        """获取图像描述（caption）配置。"""
        return self.get_media_processing_config().get("image_captioning", {})

    def get_ocr_config(self) -> Dict[str, Any]:
        """获取 OCR 引擎配置。"""
        return self.get_media_processing_config().get("ocr", {})

    def get_video_processing_config(self) -> Dict[str, Any]:
        """获取视频处理配置。"""
        return self.get_media_processing_config().get("video_processing", {})

    def get_speech_recognition_config(self) -> Dict[str, Any]:
        """获取语音识别（Whisper）配置。"""
        return self.get_media_processing_config().get("speech_recognition", {})

    def get_logging_config(self) -> Dict[str, Any]:
        """获取日志 handlers 配置。"""
        return self._config_data.get("logging", {})

    def get_language_processing_config(self) -> Dict[str, Any]:
        """获取语言处理配置。"""
        return self._config_data.get("language_processing", {})

    def get_chinese_processing_config(self) -> Dict[str, Any]:
        """获取中文分块与清洗配置。"""
        return self.get_language_processing_config().get("chinese", {})

    def reload_config(self) -> None:
        """重新加载配置文件（热更新预留）。"""
        self._config_data = self._load_config()


_config_manager = ConfigManager()


def get_config_manager() -> ConfigManager:
    """获取全局配置管理器单例。"""
    return _config_manager


def get_config(section: Optional[str] = None) -> Dict[str, Any]:
    """获取配置段的便捷函数。"""
    return _config_manager.get_config(section)
