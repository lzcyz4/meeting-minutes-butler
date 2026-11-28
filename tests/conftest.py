"""Pytest 全局配置：UI 测试统一使用离屏平台，避免无显示环境失败。"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
