"""训练集 / 验证集划分服务。

规则总览（与需求逐条对应）：

- 输入：若干已发布（status='ready'）批次 + 验证集目标实例数。
- 以原 PatientID 为单位整组划分，训练集与验证集都必须至少有 1 名患者。
- 跨批次重复的同一原 SOP UID 只计一次（不同批次间同 SOP 的 PatientID 还必须一致）。
- 单次最多处理 30 名患者、200 个不同实例，超出直接拒绝。
- 取“验证集实例数最接近目标”的划分；同样输入在任何时间得到完全一致的结果
  （患者按原 ID 排序，子集和 DP 的并列按患者 ID 字典序消解）。
- 增补（基于已保存划分）：旧患者的新实例随原组，只为新患者做子集划分；
  每版保留自己的匿名患者号（按全量患者重排的顺序号）与新 SOP UID 清单。
- 仅允许使用完整已发布批次；原 PatientID 缺失或对象文件缺失即拒绝。
- 整版在单个 IMMEDIATE 事务内写入，任何失败全部回滚，不留半份版本。
- 版本快照不可变：后续上传不会修改任何旧版清单（只允许追加新版本）。
"""
from __future__ import annotations

import csv
import io
import sqlite3
import uuid
from dataclasses import dataclass

from . import config, identifiers
from .db import get_db, immediate_tx

# 单次划分的硬性容量上限
MAX_PATIENTS = 30
MAX_INSTANCES = 200


class SplitError(Exception):
    """划分请求被拒绝（不会产生任何版本数据）。"""


@dataclass(frozen=True)
class SplitInstance:
    sop_uid: str
    patient_id: str
    object_path: str


def _collect_instances(conn: sqlite3.Connection, batch_ids: list[str]) -> list[SplitInstance]:
    """汇总所选批次的去重实例，并做全部前置完整性校验。"""
    if not batch_ids:
        raise SplitError("请至少选择一个批次")

    placeholders = ",".join("?" * len(batch_ids))
    batches = conn.execute(
        f"SELECT id, status FROM batches WHERE id IN ({placeholders})",
        batch_ids,
    ).fetchall()
    found = {row["id"]: row["status"] for row in batches}
    missing = [bid for bid in batch_ids if bid not in found]
    if missing:
        raise SplitError(f"批次不存在: {', '.join(missing)}")
    not_ready = [bid for bid in batch_ids if found[bid] != "ready"]
    if not_ready:
        raise SplitError(
            "仅允许使用完整已发布（ready）批次，以下批次不可用: "
            + ", ".join(not_ready)
        )

    rows = conn.execute(
        f"""
        SELECT DISTINCT bf.sop_uid            AS sop_uid,
                        bf.original_patient_id AS patient_id,
                        i.object_path          AS object_path,
                        i.new_sop_uid          AS new_sop_uid
        FROM batch_files bf
        JOIN instances i ON i.sop_uid = bf.sop_uid
        WHERE bf.batch_id IN ({placeholders})
        ORDER BY bf.sop_uid
        """,
        batch_ids,
    ).fetchall()

    # 防御性完整性校验：ready 批次的每个 SOP 都应有 instances 行，
    # 若 JOIN 丢行说明库内对象记录缺失，直接拒绝而非静默少算
    total_distinct = conn.execute(
        f"SELECT COUNT(DISTINCT sop_uid) AS c FROM batch_files "
        f"WHERE batch_id IN ({placeholders})",
        batch_ids,
    ).fetchone()["c"]
    joined_distinct = len({row["sop_uid"] for row in rows})
    if joined_distinct != total_distinct:
        raise SplitError("部分实例缺少对象记录（instances），拒绝划分")

    instances: list[SplitInstance] = []
    patient_of_sop: dict[str, str] = {}
    for row in rows:
        sop_uid = row["sop_uid"]
        patient_id = row["patient_id"]
        if not patient_id:
            raise SplitError(
                f"实例 {sop_uid} 缺少原 PatientID，无法按患者分组，拒绝划分"
            )
        if not row["object_path"]:
            raise SplitError(f"实例 {sop_uid} 缺少对象文件记录，拒绝划分")
        object_abs = config.get_objects_dir() / row["object_path"]
        if not object_abs.exists():
            raise SplitError(f"实例 {sop_uid} 的对象文件缺失（{object_abs}），拒绝划分")
        if sop_uid in patient_of_sop:
            # 跨批重复 SOP 只计一次，但要求其原 PatientID 一致，否则无法确定归属
            if patient_of_sop[sop_uid] != patient_id:
                raise SplitError(
                    f"同一 SOP UID {sop_uid} 在不同批次中对应不同原 PatientID，"
                    "无法按患者分组，拒绝划分"
                )
            continue
        patient_of_sop[sop_uid] = patient_id
        instances.append(
            SplitInstance(sop_uid=sop_uid, patient_id=patient_id,
                          object_path=row["object_path"])
        )

    if not instances:
        raise SplitError("所选批次不包含任何实例")
    return instances


def _group_by_patient(
    instances: list[SplitInstance],
) -> dict[str, list[SplitInstance]]:
    """按原 PatientID 聚合（输入已按 SOP 排序，组内实例天然有序）。"""
    groups: dict[str, list[SplitInstance]] = {}
    for inst in instances:
        groups.setdefault(inst.patient_id, []).append(inst)
    return groups


def _check_capacity(patient_ids: list[str], instances: list[SplitInstance]) -> None:
    if len(patient_ids) > MAX_PATIENTS:
        raise SplitError(
            f"最多处理 {MAX_PATIENTS} 名患者，当前为 {len(patient_ids)} 名，请减少批次"
        )
    if len(instances) > MAX_INSTANCES:
        raise SplitError(
            f"最多处理 {MAX_INSTANCES} 个不同实例，当前为 {len(instances)} 个，请减少批次"
        )


def choose_validation_patients(
    patient_ids: list[str],
    counts: dict[str, int],
    target: int,
    *,
    fixed_groups: dict[str, str] | None = None,
) -> set[str]:
    """选择进入验证集的患者，使验证集实例数最接近目标。

    patient_ids 必须已按字典序排好，保证同样输入在任何进程/时间下结果一致。
    fixed_groups 用于增补场景：这些患者的分组已固定（旧患者随原组），
    只对其余新患者做子集和选择；此时 target 表示“最终验证集总实例数”的目标。

    确定性并列消解（全部基于已排序的患者 ID）：
      1) |验证实例数 - 目标| 最小；
      2) 距离相同取验证实例数较小者（少进验证集）；
      3) 仍相同取患者 ID 元组字典序较小的验证子集。
    """
    fixed_groups = fixed_groups or {}
    fixed_val_count = sum(
        counts[pid] for pid in patient_ids
        if fixed_groups.get(pid) == "validation"
    )
    new_patients = [pid for pid in patient_ids if pid not in fixed_groups]

    # 新患者子集 -> 可达实例数；空集恒可达。并列时保留患者 ID 元组字典序更小者
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for pid in new_patients:
        weight = counts[pid]
        # 按当前和倒序更新，保证每名患者至多选一次（0/1 背包）
        for total in sorted(reachable.keys(), reverse=True):
            cand = total + weight
            cand_tuple = tuple(sorted(reachable[total] + (pid,)))
            existing = reachable.get(cand)
            if existing is None or cand_tuple < existing:
                reachable[cand] = cand_tuple

    best: tuple[str, ...] | None = None
    best_key: tuple[int, int, tuple[str, ...]] | None = None
    for total, members in reachable.items():
        val_total = fixed_val_count + total
        key = (abs(val_total - target), val_total, members)
        if best_key is None or key < best_key:
            best_key = key
            best = members
    assert best is not None
    return set(best)


def _validate_target(target: int) -> None:
    if not isinstance(target, int) or target <= 0:
        raise SplitError("验证集目标实例数必须是正整数")


def _load_parent(
    conn: sqlite3.Connection, parent_id: str | None
) -> tuple[dict[str, str], set[str]]:
    """读取父版本：返回 (旧患者 -> 原组, 父版本 SOP 集合)。"""
    if parent_id is None:
        return {}, set()
    parent = conn.execute(
        "SELECT id FROM split_versions WHERE id=?", (parent_id,)
    ).fetchone()
    if parent is None:
        raise SplitError(f"被增补的划分版本不存在: {parent_id}")
    old_groups = {
        row["original_patient_id"]: row["grp"]
        for row in conn.execute(
            "SELECT original_patient_id, grp FROM split_patients WHERE split_id=?",
            (parent_id,),
        ).fetchall()
    }
    parent_sops = {
        row["sop_uid"]
        for row in conn.execute(
            "SELECT sop_uid FROM split_instances WHERE split_id=?", (parent_id,)
        ).fetchall()
    }
    return old_groups, parent_sops


def _parent_batches(conn: sqlite3.Connection, parent_id: str) -> set[str]:
    return {
        row["batch_id"]
        for row in conn.execute(
            "SELECT batch_id FROM split_batches WHERE split_id=?", (parent_id,)
        ).fetchall()
    }


def create_split(
    batch_ids: list[str], target: int, parent_id: str | None = None
) -> str:
    """创建一个划分版本（首版 parent_id=None；增补传父版本 id）。

    所有校验与整版写入在同一个 IMMEDIATE 事务内完成，任何异常都回滚，
    因此失败绝不会留下半份版本。
    """
    _validate_target(target)
    # 去重并稳定排序批次选择，保证输入顺序不影响结果
    batch_ids = sorted(set(batch_ids))

    split_id = uuid.uuid4().hex
    conn = get_db()
    try:
        with immediate_tx(conn):
            instances = _collect_instances(conn, batch_ids)
            patient_groups = _group_by_patient(instances)
            patient_ids = sorted(patient_groups)
            _check_capacity(patient_ids, instances)
            counts = {pid: len(patient_groups[pid]) for pid in patient_ids}

            old_groups, parent_sops = _load_parent(conn, parent_id)
            if parent_id is not None:
                # 增补必须沿用原患者分组：父版本的全部患者都应仍在所选数据中
                vanished = sorted(set(old_groups) - set(patient_ids))
                if vanished:
                    raise SplitError(
                        "增补数据缺少父版本中的患者: " + ", ".join(vanished)
                    )
                # 父版本用过的批次必须继续包含，保证旧患者及其实例完整沿用
                dropped = sorted(_parent_batches(conn, parent_id) - set(batch_ids))
                if dropped:
                    raise SplitError(
                        "增补时不能移除父版本已使用的批次: " + ", ".join(dropped)
                    )
                current_sops = {inst.sop_uid for inst in instances}
                if current_sops == parent_sops:
                    raise SplitError("所选数据与父版本完全相同，没有可增补的新实例")
                fixed_groups = dict(old_groups)
            else:
                fixed_groups = {}

            validation_patients = choose_validation_patients(
                patient_ids, counts, target, fixed_groups=fixed_groups
            )

            # 两组都必须有患者（首版由新患者子集保证；增补再显式兜底）
            final_groups = {
                pid: ("validation" if pid in validation_patients
                      else fixed_groups.get(pid, "train"))
                for pid in patient_ids
            }
            if "validation" not in final_groups.values():
                raise SplitError("无法构成验证集：验证集至少需要 1 名患者")
            if "train" not in final_groups.values():
                raise SplitError("无法构成训练集：训练集至少需要 1 名患者")

            # 每版独立的匿名患者号：按原 PatientID 排序后顺序编号
            anon_ids = {
                pid: f"ANON-{idx:04d}" for idx, pid in enumerate(patient_ids, start=1)
            }

            train_pids = {pid for pid, g in final_groups.items() if g == "train"}
            val_pids = set(patient_ids) - train_pids
            train_inst = sum(counts[pid] for pid in train_pids)
            val_inst = sum(counts[pid] for pid in val_pids)

            conn.execute(
                "INSERT INTO split_versions(id, parent_id, target_instances, "
                "patient_count, instance_count, train_patient_count, "
                "val_patient_count, train_instance_count, val_instance_count) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (split_id, parent_id, target, len(patient_ids), len(instances),
                 len(train_pids), len(val_pids), train_inst, val_inst),
            )
            conn.executemany(
                "INSERT INTO split_batches(split_id, batch_id) VALUES(?,?)",
                [(split_id, bid) for bid in batch_ids],
            )
            conn.executemany(
                "INSERT INTO split_patients(split_id, original_patient_id, "
                "anon_patient_id, grp, instance_count) VALUES(?,?,?,?,?)",
                [(split_id, pid, anon_ids[pid], final_groups[pid], counts[pid])
                 for pid in patient_ids],
            )
            # 每版独立的新 SOP UID 清单（按原 SOP 排序，确定性可复现）
            conn.executemany(
                "INSERT INTO split_instances(split_id, sop_uid, new_sop_uid, "
                "original_patient_id, grp, object_path) VALUES(?,?,?,?,?,?)",
                [
                    (
                        split_id,
                        inst.sop_uid,
                        identifiers.derive_split_sop_uid(split_id, inst.sop_uid),
                        inst.patient_id,
                        final_groups[inst.patient_id],
                        inst.object_path,
                    )
                    for inst in instances
                ],
            )
        return split_id
    finally:
        conn.close()


# ---------------------------------------------------------------- 只读查询
def list_splits(limit: int = 50) -> list[sqlite3.Row]:
    conn = get_db()
    try:
        return conn.execute(
            "SELECT * FROM split_versions ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()


def get_split(split_id: str) -> sqlite3.Row | None:
    conn = get_db()
    try:
        return conn.execute(
            "SELECT * FROM split_versions WHERE id=?", (split_id,)
        ).fetchone()
    finally:
        conn.close()


def get_split_patients(split_id: str) -> list[sqlite3.Row]:
    conn = get_db()
    try:
        return conn.execute(
            "SELECT * FROM split_patients WHERE split_id=? "
            "ORDER BY grp, original_patient_id",
            (split_id,),
        ).fetchall()
    finally:
        conn.close()


def get_split_instances(split_id: str) -> list[sqlite3.Row]:
    conn = get_db()
    try:
        return conn.execute(
            "SELECT * FROM split_instances WHERE split_id=? "
            "ORDER BY grp, original_patient_id, sop_uid",
            (split_id,),
        ).fetchall()
    finally:
        conn.close()


def get_split_batches(split_id: str) -> list[sqlite3.Row]:
    conn = get_db()
    try:
        return conn.execute(
            "SELECT sb.batch_id, b.status FROM split_batches sb "
            "JOIN batches b ON b.id = sb.batch_id "
            "WHERE sb.split_id=? ORDER BY sb.batch_id",
            (split_id,),
        ).fetchall()
    finally:
        conn.close()


def list_ready_batches() -> list[sqlite3.Row]:
    """供划分页选择：只列出完整已发布批次。"""
    conn = get_db()
    try:
        return conn.execute(
            "SELECT b.id, b.created_at, b.finished_at, "
            "COUNT(DISTINCT bf.sop_uid) AS instance_count, "
            "COUNT(DISTINCT bf.original_patient_id) AS patient_count "
            "FROM batches b LEFT JOIN batch_files bf ON bf.batch_id = b.id "
            "WHERE b.status='ready' GROUP BY b.id "
            "ORDER BY b.created_at DESC, b.id DESC"
        ).fetchall()
    finally:
        conn.close()


def build_manifest_csv(split_id: str) -> bytes:
    """生成该版本的划分清单（含每版独立的匿名患者号与新 SOP UID）。"""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT si.grp AS grp, sp.anon_patient_id AS anon_patient_id, "
            "si.original_patient_id AS original_patient_id, "
            "si.sop_uid AS original_sop_uid, si.new_sop_uid AS new_sop_uid "
            "FROM split_instances si "
            "JOIN split_patients sp "
            "  ON sp.split_id = si.split_id "
            " AND sp.original_patient_id = si.original_patient_id "
            "WHERE si.split_id=? "
            "ORDER BY si.grp, sp.anon_patient_id, si.sop_uid",
            (split_id,),
        ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "group", "anon_patient_id", "original_patient_id",
            "original_sop_uid", "new_sop_uid",
        ])
        group_label = {"train": "train", "validation": "validation"}
        for row in rows:
            writer.writerow([
                group_label[row["grp"]],
                row["anon_patient_id"],
                row["original_patient_id"],
                row["original_sop_uid"],
                row["new_sop_uid"],
            ])
        return buf.getvalue().encode("utf-8-sig")
    finally:
        conn.close()
