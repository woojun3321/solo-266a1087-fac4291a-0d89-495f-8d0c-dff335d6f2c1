"""SQLite 连接管理与建表/恢复逻辑。

设计要点：
- WAL + busy_timeout + 每次写事务使用 IMMEDIATE，保证多 gunicorn worker 并发安全；
- 标识映射（UID/PatientID）全局唯一且只插入、不更新，保证跨批次一致与重试不变号；
- 实例按 (原 SOP UID, 原文件 sha256) 去重，字节不同直接冲突，由上层整批拒绝。
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS uid_mappings (
    role          TEXT NOT NULL CHECK (role IN ('study','series','sop')),
    original_uid  TEXT NOT NULL,
    new_uid       TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (role, original_uid)
);

CREATE TABLE IF NOT EXISTS patient_mappings (
    original_patient_id TEXT PRIMARY KEY,
    new_patient_id      TEXT NOT NULL UNIQUE,
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS instances (
    sop_uid        TEXT PRIMARY KEY,           -- 原 SOPInstanceUID
    sha256         TEXT NOT NULL,
    new_sop_uid    TEXT NOT NULL UNIQUE,
    object_path    TEXT NOT NULL,              -- 处理结果在对象存储中的相对路径
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS batches (
    id               TEXT PRIMARY KEY,
    status           TEXT NOT NULL CHECK (status IN ('processing','ready','failed')),
    original_count   INTEGER NOT NULL DEFAULT 0,
    zip_path         TEXT,
    error            TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at      TEXT
);

CREATE TABLE IF NOT EXISTS batch_files (
    batch_id              TEXT NOT NULL REFERENCES batches(id),
    sop_uid               TEXT NOT NULL,                  -- 原 SOP UID
    orig_name             TEXT NOT NULL,
    original_patient_id   TEXT NOT NULL DEFAULT '',
    original_study_uid    TEXT NOT NULL DEFAULT '',
    original_series_uid   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (batch_id, sop_uid)
);

-- 训练/验证划分版本。整版数据在单个 IMMEDIATE 事务内写入，失败即回滚，
-- 不存在半份版本；写入后只追加新版本、绝不修改旧版本。
CREATE TABLE IF NOT EXISTS split_versions (
    id                    TEXT PRIMARY KEY,
    parent_id             TEXT REFERENCES split_versions(id),  -- NULL 表示首版
    target_instances      INTEGER NOT NULL,                   -- 本次请求的验证集目标实例数
    patient_count         INTEGER NOT NULL,
    instance_count        INTEGER NOT NULL,
    train_patient_count   INTEGER NOT NULL,
    val_patient_count     INTEGER NOT NULL,
    train_instance_count  INTEGER NOT NULL,
    val_instance_count    INTEGER NOT NULL,
    created_at            TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 每个划分版本实际使用了哪些（必为 ready 的）批次
CREATE TABLE IF NOT EXISTS split_batches (
    split_id   TEXT NOT NULL REFERENCES split_versions(id),
    batch_id   TEXT NOT NULL REFERENCES batches(id),
    PRIMARY KEY (split_id, batch_id)
);

-- 每版独立的匿名患者号与分组（旧患者新实例随原组，仅新患者参与分组）
CREATE TABLE IF NOT EXISTS split_patients (
    split_id              TEXT NOT NULL REFERENCES split_versions(id),
    original_patient_id   TEXT NOT NULL,
    anon_patient_id       TEXT NOT NULL,
    grp                   TEXT NOT NULL CHECK (grp IN ('train','validation')),
    instance_count        INTEGER NOT NULL,
    PRIMARY KEY (split_id, original_patient_id),
    UNIQUE (split_id, anon_patient_id)
);

-- 每版独立的新 SOP UID 清单（快照拷贝，后续上传不会改动旧版清单）
CREATE TABLE IF NOT EXISTS split_instances (
    split_id              TEXT NOT NULL REFERENCES split_versions(id),
    sop_uid               TEXT NOT NULL,                    -- 原 SOP UID（跨批去重后）
    new_sop_uid           TEXT NOT NULL,
    original_patient_id   TEXT NOT NULL,
    grp                   TEXT NOT NULL CHECK (grp IN ('train','validation')),
    object_path           TEXT NOT NULL,
    PRIMARY KEY (split_id, sop_uid),
    UNIQUE (split_id, new_sop_uid)
);

CREATE INDEX IF NOT EXISTS idx_batch_files_sop ON batch_files(sop_uid);
CREATE INDEX IF NOT EXISTS idx_instances_sha  ON instances(sha256);
CREATE INDEX IF NOT EXISTS idx_split_inst_grp ON split_instances(split_id, grp);
CREATE INDEX IF NOT EXISTS idx_split_pat_grp  ON split_patients(split_id, grp);
"""


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(
        config.get_db_path(),
        timeout=config.SQLITE_BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,  # 手动事务
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute(f"PRAGMA busy_timeout={config.SQLITE_BUSY_TIMEOUT_MS}")
    return conn


@contextmanager
def immediate_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """开启 IMMEDIATE 事务，避免写-写竞争下的 deferred 死锁。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def init_db() -> None:
    config.ensure_dirs()
    conn = get_db()
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()


def recover_interrupted_batches() -> list[str]:
    """进程启动时把上次中断遗留的 processing 批次标记为 failed。

    已成功入库的 instances/映射一律保留（它们本身是有效的、可被后续批次复用）；
    没有生成 zip 的批次绝不可能以 ready 状态出现，因此不存在可下载的半批。
    """
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id FROM batches WHERE status='processing'"
        ).fetchall()
        ids = [r["id"] for r in rows]
        if ids:
            conn.execute(
                "UPDATE batches SET status='failed', error='服务重启，批次中断', "
                "finished_at=datetime('now') WHERE status='processing'"
            )
        return ids
    finally:
        conn.close()
