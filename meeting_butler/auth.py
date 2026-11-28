"""应用层 — 双角色权限模型（秘书起草 / 高管拍板）。

对应开题报告「需求分析与双角色建模」：秘书负责会议与任务的录入维护，
高管拥有决策终审权。权限通过 ``can_edit()`` / ``can_confirm()`` 两个谓词
统一暴露，界面层据此显隐控件，业务层据此拦截越权操作。

当前为演示用硬编码账号；生产环境应替换为企业 SSO 或数据库用户表。
"""
from __future__ import annotations

from dataclasses import dataclass

ROLE_EXEC = "高管"
ROLE_SECRETARY = "秘书"

DEMO_USERS: dict[str, dict[str, str]] = {
    "exec": {"password": "exec123", "role": ROLE_EXEC, "name": "高管用户"},
    "sec": {"password": "sec123", "role": ROLE_SECRETARY, "name": "秘书用户"},
}


@dataclass
class Session:
    """当前登录会话（进程内单例）。"""

    current_user: dict | None = None

    def login(self, username: str, password: str) -> dict | None:
        info = DEMO_USERS.get((username or "").strip())
        if info and info["password"] == password:
            self.current_user = {"username": (username or "").strip(), **info}
            return self.current_user
        return None

    def logout(self) -> None:
        self.current_user = None

    @property
    def role(self) -> str:
        return self.current_user["role"] if self.current_user else ""

    @property
    def can_edit(self) -> bool:
        """秘书：可执行录入/编辑等操作性工作（创建/编辑会议、维护任务）。"""
        return self.role == ROLE_SECRETARY

    @property
    def can_confirm(self) -> bool:
        """高管：拥有决策终审权（确认/否决决策），秘书无此权限。"""
        return self.role == ROLE_EXEC


_session = Session()


def login_user(username: str, password: str) -> dict | None:
    return _session.login(username, password)


def logout_user() -> None:
    _session.logout()


def current_user() -> dict | None:
    return _session.current_user


def current_role() -> str:
    return _session.role


def can_edit() -> bool:
    return _session.can_edit


def can_confirm() -> bool:
    return _session.can_confirm
