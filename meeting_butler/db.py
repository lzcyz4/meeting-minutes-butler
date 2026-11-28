"""存储层 — 数据库引擎、会话与结构迁移。

负责 SQLite 引擎/会话工厂、首次建库与增量列迁移，保证历史数据库可平滑升级
（新增字段通过 ``ALTER TABLE`` 补齐，不丢数据）。
"""
from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from .config import DATA_DIR, DB_PATH, UPLOAD_DIR
from .domain import Base

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

# 表名 → 需补齐的列定义（迁移用，值形如 "列名": "DDL 片段"）
_MIGRATIONS: dict[str, dict[str, str]] = {
    "transcript_segments": {
        "is_partial": "BOOLEAN NOT NULL DEFAULT 0",
        "speaker": "VARCHAR(60) NOT NULL DEFAULT 'SPK-0'",
    },
    "meetings": {
        "error_message": "TEXT NOT NULL DEFAULT ''",
        "source_type": "VARCHAR(20) NOT NULL DEFAULT 'file'",
        "sensitivity_level": "VARCHAR(4) NOT NULL DEFAULT 'L2'",
    },
    "action_items": {
        "category": "VARCHAR(30) NOT NULL DEFAULT '执行'",
        "priority": "VARCHAR(10) NOT NULL DEFAULT '中'",
        "risk_level": "VARCHAR(10) NOT NULL DEFAULT '低'",
        "department": "VARCHAR(60) NOT NULL DEFAULT '未指定'",
        "impact_amount": "FLOAT",
        "progress": "INTEGER NOT NULL DEFAULT 0",
        "next_report_at": "DATE",
    },
    "decisions": {
        "extractor": "VARCHAR(30) NOT NULL DEFAULT 'llm'",
        "confidence": "FLOAT NOT NULL DEFAULT 0",
        "speaker": "VARCHAR(60) NOT NULL DEFAULT 'SPK-0'",
        "source_segment_id": "INTEGER",
        "generator_source": "VARCHAR(20) NOT NULL DEFAULT 'cloud'",
        "created_at": "DATETIME",
    },
}


def _add_missing_columns(connection, table: str, required: dict[str, str]) -> None:
    rows = connection.exec_driver_sql(f"PRAGMA table_info({table})").fetchall()
    if not rows:
        return
    existing = {row[1] for row in rows}
    for name, definition in required.items():
        if name not in existing:
            connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _create_missing_indexes(connection) -> None:
    """为既有库补齐 ``domain`` 中声明的索引。

    ``Base.metadata.create_all()`` 只建缺失的**表**，对已存在的表不会补索引，
    因此老库（升级前建的）需要在这里显式 ``CREATE INDEX IF NOT EXISTS``。
    索引定义只在 ``domain.py`` 维护一处，这里按元数据逐条落地，幂等可重复执行。
    """
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            if not index.name:
                continue
            columns = ", ".join(f'"{column.name}"' for column in index.columns)
            unique = "UNIQUE " if index.unique else ""
            connection.exec_driver_sql(
                f'CREATE {unique}INDEX IF NOT EXISTS "{index.name}" '
                f'ON "{table.name}" ({columns})'
            )


def migrate_schema() -> None:
    """对既有库执行增量迁移（补列 + 补索引，幂等，可重复调用）。"""
    with engine.begin() as connection:
        for table, required in _MIGRATIONS.items():
            _add_missing_columns(connection, table, required)
        _create_missing_indexes(connection)


def init_db(seed_demo: bool = False) -> None:
    """建库 + 迁移（+ 可选写入演示会议）。应在应用启动时调用一次。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    migrate_schema()
    if seed_demo:
        from .seed import seed_demo_meeting

        with SessionLocal() as db:
            from .domain import Meeting

            if db.scalar(select(Meeting.id).limit(1)) is None:
                seed_demo_meeting(db)


def get_session() -> Session:
    """返回一个新的会话（调用方负责关闭 / 使用 with 语句）。"""
    return SessionLocal()
