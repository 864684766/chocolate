# -*- coding: utf-8 -*-
"""Pytest 全局配置：确保可导入 app 包。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
