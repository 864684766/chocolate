"""喂养能力清单（扩展名与 media_type 分组）。"""

from app.config import get_config_manager

CAPABILITY_GROUPS = [
    {"media_type": "text", "label": "纯文本", "extensions": [".txt", ".md"]},
    {"media_type": "pdf", "label": "PDF", "extensions": [".pdf"]},
    {"media_type": "document", "label": "Office 文档", "extensions": [".doc", ".docx"]},
    {"media_type": "spreadsheet", "label": "表格", "extensions": [".csv", ".xls", ".xlsx"]},
    {"media_type": "image", "label": "图片", "extensions": [".png", ".jpg", ".jpeg", ".webp"]},
    {"media_type": "audio", "label": "音频", "extensions": [".mp3", ".wav"]},
    {"media_type": "video", "label": "视频", "extensions": [".mp4", ".mov", ".avi", ".mkv"]},
]


def build_capabilities_payload() -> dict:
    """构造 GET /capabilities 响应。"""
    cfg = get_config_manager().get_config()
    supported = sorted(list((cfg.get("ingestion", {}) or {}).get("supported_extensions", [])))
    return {
        "supported_extensions": supported,
        "groups": CAPABILITY_GROUPS,
    }
