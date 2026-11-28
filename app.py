"""会议纪要管家 — 兼容 shim（已迁移到分层包 ``meeting_butler``）。

本文件历史上是 Streamlit 网页版入口；项目 v2.0 完成系统性重构后，业务逻辑已按
开题报告的四层架构拆分进 ``meeting_butler`` 包（见 ``meeting_core.py`` 顶部说明）。
本文件仅做兼容再导出，保证既有测试（``tests/test_core.py`` 中的 ``from app import ...``）
与评估脚本继续可用。

运行桌面应用：``python desktop_app.py``
"""
from meeting_core import *  # noqa: F401,F403
from meeting_core import _has_meaningful_text  # noqa: F401  （单元测试需要下划线命名）
