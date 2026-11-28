"""索引有效性基准：对比「升级前的老库（无索引）」与「补索引后」热查询耗时。

为什么需要：SQLite 不会为外键自动建索引，``Base.metadata.create_all()`` 也只建
缺失的**表**、不会给已存在的表补索引。老库升级后如果只跑 ``create_all``，
「按会议取片段 / 按决策取待办 / 操作日志联表」都会退化成全表扫描 + 临时排序。

做法：在**临时库**里造 200 场会议 / 6 万片段 / 4 万决策 / 4 万待办（不碰项目数据），
先删掉 create_all 建的索引测一遍基线，再用 ``db._create_missing_indexes`` 补回索引测一遍。

用法：python evaluation/db_index_benchmark.py
"""
from __future__ import annotations

import os
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import create_engine

from meeting_butler.db import _create_missing_indexes
from meeting_butler.domain import Base

N_MEETINGS = 200
N_SEGMENTS = 300       # 每场会议 300 条片段 → 6 万条
N_DECISIONS = 200      # 每场会议 200 条决策 → 4 万条
N_ACTIONS = N_DECISIONS  # 每条决策 1 个待办
N_LOGS = 2             # 每条决策 / 待办各 2 条日志

#: 界面与服务层最热的查询；参数统一取会议 1（片段最多的那场）
QUERIES = {
    "按会议取片段（实时页每秒轮询）": (
        "select * from transcript_segments where meeting_id = ? order by sequence", 1
    ),
    "按会议取决策（详情页/看板）": ("select * from decisions where meeting_id = ?", 1),
    "按决策取待办（详情页联表）": ("select * from action_items where decision_id = ?", 1),
    "决策日志按决策取": (
        "select * from decision_logs where decision_id = ? order by created_at desc", 1
    ),
    "待办日志按待办取": (
        "select * from action_logs where action_id = ? order by created_at desc", 1
    ),
    "操作历史联表（按会议）": (
        "select l.* from decision_logs l join decisions d on d.id = l.decision_id "
        "where d.meeting_id = ? order by l.created_at desc", 1
    ),
}


def _seed(conn: sqlite3.Connection) -> tuple[int, int, int]:
    """灌入合成数据，返回 (片段数, 决策数, 待办数)。"""
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA synchronous=OFF")
    conn.executemany(
        "insert into meetings (id, title, processing_status, transcript, summary,"
        " error_message, source_type, sensitivity_level, created_at)"
        " values (?,?,?,?,?,?,?,?,?)",
        [(i, f"会议{i}", "已完成", "", "", "", "file", "L2", "2026-11-28 10:00:00")
         for i in range(1, N_MEETINGS + 1)],
    )

    seg_rows, dec_rows, act_rows, dlog_rows, alog_rows = [], [], [], [], []
    seg_id = dec_id = act_id = 0
    for meeting_id in range(1, N_MEETINGS + 1):
        for seq in range(N_SEGMENTS):
            seg_id += 1
            seg_rows.append((seg_id, meeting_id, seq, "00:00.0", "00:01.0", "文本", "摘要",
                             "SPK-0", 1, 0))
        for _ in range(N_DECISIONS):
            dec_id += 1
            dec_rows.append((dec_id, meeting_id, None, "决策内容", "原文", 0, "llm", 0.9,
                             "SPK-0", "local", "2026-11-28 10:00:00"))
            act_id += 1
            act_rows.append((act_id, dec_id, "任务内容", "未指定", None, "待确认", "执行",
                             "中", "低", "未指定", None, 0, None, "2026-11-28 10:00:00"))
            for _ in range(N_LOGS):
                dlog_rows.append((len(dlog_rows) + 1, dec_id, "确认", "详情",
                                  "2026-11-28 10:00:00"))
                alog_rows.append((len(alog_rows) + 1, act_id, "更新", "详情",
                                  "2026-11-28 10:00:00"))

    conn.executemany(
        "insert into transcript_segments (id, meeting_id, sequence, start_time, end_time,"
        " text, segment_summary, speaker, displayed, is_partial)"
        " values (?,?,?,?,?,?,?,?,?,?)", seg_rows,
    )
    conn.executemany(
        "insert into decisions (id, meeting_id, source_segment_id, content, source_text,"
        " confirmed, extractor, confidence, speaker, generator_source, created_at)"
        " values (?,?,?,?,?,?,?,?,?,?,?)", dec_rows,
    )
    conn.executemany(
        "insert into action_items (id, decision_id, content, owner, deadline, status,"
        " category, priority, risk_level, department, impact_amount, progress,"
        " next_report_at, updated_at) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", act_rows,
    )
    conn.executemany(
        "insert into decision_logs (id, decision_id, operation, detail, created_at)"
        " values (?,?,?,?,?)", dlog_rows,
    )
    conn.executemany(
        "insert into action_logs (id, action_id, operation, detail, created_at)"
        " values (?,?,?,?,?)", alog_rows,
    )
    conn.commit()
    return seg_id, dec_id, act_id


def _median_ms(conn: sqlite3.Connection, sql: str, param: int, rounds: int = 30) -> float:
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        conn.execute(sql, (param,)).fetchall()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def _drop_indexes(conn: sqlite3.Connection) -> None:
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            conn.execute(f'DROP INDEX IF EXISTS "{index.name}"')
    conn.commit()


def main() -> None:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = None
    try:
        engine = create_engine(f"sqlite:///{path}")
        Base.metadata.create_all(engine)
        engine.dispose()

        conn = sqlite3.connect(path)
        counts = _seed(conn)
        _drop_indexes(conn)   # 回到「升级前老库」的无索引状态
        print(f"数据量：会议 {N_MEETINGS} / 片段 {counts[0]} / 决策 {counts[1]} / 待办 {counts[2]}")
        print(f"{'查询':30s} {'无索引(ms)':>11s} {'有索引(ms)':>11s} {'提速':>8s}")
        before = {label: _median_ms(conn, sql, param)
                  for label, (sql, param) in QUERIES.items()}

        engine = create_engine(f"sqlite:///{path}")
        with engine.begin() as connection:
            _create_missing_indexes(connection)
        engine.dispose()

        for label, (sql, param) in QUERIES.items():
            after = _median_ms(conn, sql, param)
            speedup = before[label] / after if after else float("inf")
            print(f"{label:30s} {before[label]:11.3f} {after:11.3f} {speedup:7.1f}x")
    finally:
        if conn is not None:
            conn.close()
        os.unlink(path)


if __name__ == "__main__":
    main()
