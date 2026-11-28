"""流式处理层 — 说话人标签到姓名的绑定。

声学说话人分离只能回答「这段和第 3 段是同一个人」，给不出「他是谁」——
分出来的是**匿名簇**，标签形如 ``SPK-1`` / ``SPK-2``。而开题报告要求
「带说话人归属的转写文本」并且结论要能溯源到具体发言人，因此还需要
把匿名标签绑定到姓名。本模块负责这层绑定，共三条规则：

1. **人工改名最权威**。界面上改定的姓名不再被后续观测覆盖——现场会议
   里「我是市场部老张」这类口语表达常有歧义，人工判断优先。
2. **自我介绍自动绑定**。某个标签名下出现「我是王坤」/「我叫李四」时，
   把该标签绑定到这个名字。用的是已有的 ``extract_speaker_name`` 规则，
   它已经能排除「我是说」「我觉得」这类非自我介绍句。
3. **未绑定则保留匿名标签**。返回 ``SPK-2``，界面渲染为「说话人 2」。
   宁可显示匿名编号，也不猜名字——猜错会把 A 的承诺记到 B 头上，
   直接破坏待办追踪的可信度。

姓名冲突（同一个名字出现在两个不同标签下）不自动改绑，只记录为诊断信息：
这通常是声学过分裂造成的，正确的处理是合并两个说话人（由 ``MergeEvent``
或界面操作完成），而不是让两个标签互相抢一个名字。
"""
from __future__ import annotations

import re

from ..services.rule_extractor import extract_speaker_name

#: 匿名标签格式：SPK-<正整数>
LABEL_PATTERN = re.compile(r"^SPK-(\d+)$")


def parse_label(label: str) -> int | None:
    """``SPK-3`` → 3；不是匿名标签则返回 ``None``。"""
    match = LABEL_PATTERN.match((label or "").strip())
    return int(match.group(1)) if match else None


def label_text(label: str) -> str:
    """把匿名标签渲染成给用户看的文本（``SPK-3`` → ``说话人 3``）。"""
    index = parse_label(label)
    return f"说话人 {index}" if index is not None else (label or "未识别")


class SpeakerNamer:
    """说话人标签 ↔ 姓名的双向绑定表。"""

    def __init__(self) -> None:
        self._names: dict[str, str] = {}
        self._labels_by_name: dict[str, str] = {}
        self._manual: set[str] = set()
        self._conflicts: list[str] = []

    # -- 查询 --

    def resolve(self, label: str) -> str:
        """返回入库用的说话人标识：已绑定则给姓名，否则给匿名标签。"""
        key = (label or "").strip()
        if not key:
            return ""
        return self._names.get(key, key)

    def name_of(self, label: str) -> str:
        """仅返回已绑定的姓名（未绑定返回空串）。"""
        return self._names.get((label or "").strip(), "")

    def is_manual(self, label: str) -> bool:
        return (label or "").strip() in self._manual

    def snapshot(self) -> list[dict]:
        """供界面渲染的绑定表。"""
        labels = sorted(self._names, key=lambda item: (parse_label(item) or 0, item))
        return [
            {
                "label": label,
                "name": self._names[label],
                "display": label_text(label),
                "manual": label in self._manual,
            }
            for label in labels
        ]

    @property
    def conflicts(self) -> list[str]:
        return list(self._conflicts)

    # -- 写入 --

    def bind(self, label: str, name: str) -> bool:
        """人工绑定 / 改名。返回是否生效（姓名为空等价于解绑）。"""
        key = (label or "").strip()
        if not key:
            return False
        clean = (name or "").strip()
        if not clean:
            return self.unbind(key)
        previous = self._names.get(key)
        if previous:
            self._labels_by_name.pop(previous, None)
        self._names[key] = clean
        self._labels_by_name[clean] = key
        self._manual.add(key)
        return True

    def unbind(self, label: str) -> bool:
        key = (label or "").strip()
        name = self._names.pop(key, "")
        if name:
            self._labels_by_name.pop(name, None)
        self._manual.discard(key)
        return bool(name)

    def observe(self, label: str, text: str) -> str:
        """用一段文本更新绑定（识别自我介绍），返回该标签的当前标识。

        人工绑定过的标签不再被自动观测覆盖；同名的其它标签不会被抢名，
        只记一条冲突诊断，交由上层用合并解决。
        """
        key = (label or "").strip()
        name = extract_speaker_name(text or "")
        if not key or not name:
            return self.resolve(key)

        if key in self._manual:
            return self.resolve(key)

        bound_here = self._names.get(key)
        if bound_here == name:
            return self.resolve(key)

        holder = self._labels_by_name.get(name)
        if holder and holder != key:
            message = (
                f"姓名「{name}」同时出现在 {label_text(holder)} 与 {label_text(key)}，"
                "推测是同一人被拆成了两类，建议合并这两个说话人。"
            )
            if message not in self._conflicts:
                self._conflicts.append(message)
            return self.resolve(key)

        if bound_here:
            # 该标签已有姓名：不改绑，避免一句口误把整条链路的归属改掉
            return self.resolve(key)

        self._names[key] = name
        self._labels_by_name[name] = key
        return self.resolve(key)

    def rename_alias(self, old_label: str, new_label: str) -> None:
        """说话人合并时把旧标签的绑定迁到保留标签。"""
        old = (old_label or "").strip()
        new = (new_label or "").strip()
        if not old or not new or old == new:
            return
        name = self._names.pop(old, None)
        was_manual = old in self._manual
        self._manual.discard(old)
        if name and new not in self._names:
            self._names[new] = name
            self._labels_by_name[name] = new
            if was_manual:
                self._manual.add(new)

    def reset(self) -> None:
        self._names.clear()
        self._labels_by_name.clear()
        self._manual.clear()
        self._conflicts.clear()
