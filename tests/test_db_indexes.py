"""数据库索引回归测试：老库升级后必须补齐外键/热路径索引。

背景：SQLite 不会为外键自动建索引，``Base.metadata.create_all()`` 也只会建缺失的
**表**，不会给已存在的表补索引。因此老库升级后如果只跑 ``create_all``，查询会退化成
全表扫描 + 临时排序（实测「按会议取片段」从 SEARCH 变 SCAN）。这里锁定三件事：

1. ``domain`` 声明的索引在库里真实存在；
2. 老库（表已存在、索引缺失）经 ``_create_missing_indexes`` 后能被补齐，且可重复执行；
3. 补齐后主查询计划确实走上索引（SEARCH / USING INDEX），而不是 SCAN 全表。
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine

from meeting_butler.db import _create_missing_indexes
from meeting_butler.domain import Base

EXPECTED_INDEXES = {
    "ix_meetings_created_at",
    "ix_segments_meeting_seq",
    "ix_decisions_meeting",
    "ix_actions_decision",
    "ix_action_logs_action",
    "ix_decision_logs_decision",
}

# 界面/服务层最热的查询（WHERE 条件与 ORDER BY 对应真实代码）
HOT_QUERIES = {
    "segments_by_meeting": (
        "select * from transcript_segments where meeting_id = 1 order by sequence"
    ),
    "decisions_by_meeting": "select * from decisions where meeting_id = 1",
    "actions_by_decision": "select * from action_items where decision_id = 1",
    "decision_logs": (
        "select * from decision_logs where decision_id = 1 order by created_at desc"
    ),
    "action_logs": "select * from action_logs where action_id = 1 order by created_at desc",
    "meetings_recent": "select * from meetings order by created_at desc",
}


@pytest.fixture()
def temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'indexes.db'}")
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


def _index_names(engine) -> set[str]:
    with engine.connect() as conn:
        rows = conn.exec_driver_sql(
            "select name from sqlite_master where type = 'index' and tbl_name not like 'sqlite_%'"
        ).fetchall()
    return {row[0] for row in rows}


def _plan(engine, sql: str) -> str:
    with engine.connect() as conn:
        rows = conn.exec_driver_sql("EXPLAIN QUERY PLAN " + sql).fetchall()
    return " | ".join(str(row[3]) for row in rows)


def test_metadata_declares_expected_indexes(temp_engine):
    """模型里声明的索引正好是这 6 个（新增索引时同步更新本表）。"""
    assert _index_names(temp_engine) >= EXPECTED_INDEXES


def test_old_database_gets_indexes_backfilled(temp_engine):
    """模拟升级前的老库（表存在、无索引），迁移后索引必须补齐且幂等。"""
    with temp_engine.begin() as conn:
        for name in EXPECTED_INDEXES:
            conn.exec_driver_sql(f'DROP INDEX IF EXISTS "{name}"')
    assert _index_names(temp_engine).isdisjoint(EXPECTED_INDEXES)

    with temp_engine.begin() as conn:
        _create_missing_indexes(conn)
    assert _index_names(temp_engine) >= EXPECTED_INDEXES

    # 再跑一次不应报错、不应重复建
    with temp_engine.begin() as conn:
        _create_missing_indexes(conn)
    assert _index_names(temp_engine) >= EXPECTED_INDEXES


@pytest.mark.parametrize("label", sorted(HOT_QUERIES))
def test_hot_queries_use_index(temp_engine, label):
    """迁移后热查询不能退化为全表扫描 + 临时排序。"""
    plan = _plan(temp_engine, HOT_QUERIES[label])
    assert "SCAN transcript_segments" not in plan, plan
    assert "SCAN decisions" not in plan, plan
    assert "SCAN action_items" not in plan, plan
    assert "SCAN decision_logs" not in plan, plan
    assert "SCAN action_logs" not in plan, plan
    assert "USE TEMP B-TREE" not in plan, plan
    assert "USING INDEX" in plan or "USING INTEGER PRIMARY KEY" in plan, plan
