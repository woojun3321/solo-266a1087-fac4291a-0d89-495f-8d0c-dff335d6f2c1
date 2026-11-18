"""训练 / 验证集划分功能测试。

测试数据用最小合法 DICOM 数据集在 tmp_path 现场合成（多患者、多批次、
跨批重复 SOP 等场景），走与生产一致的上传 -> 发布 -> 划分流程。
"""
from __future__ import annotations

from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
from werkzeug.datastructures import MultiDict

from app import splits
from app.db import get_db
from app.splits import SplitError


# --------------------------------------------------------------- 测试 DICOM 合成
def _make_dcm(path: Path, patient_id: str, sop_uid: str, *,
              study_uid: str | None = None, series_uid: str | None = None) -> None:
    # DICOM UI 只允许数字与点；把患者标识映射为纯数字段（去掉前导零）
    pnum = str(int("".join(ch for ch in patient_id if ch.isdigit()) or "9"))
    # study/series/sop 使用不同子树，避免不同患者间的 UID 角色冲突
    study_uid = study_uid or f"1.2.3.10.{pnum}.1"
    series_uid = series_uid or f"1.2.3.20.{pnum}.1"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), Dataset(), file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = f"PATIENT^{patient_id}"
    ds.PatientID = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(str(path), write_like_original=False)


def _upload(client, dcm_dir: Path, names: list[str]):
    data = MultiDict()
    handles = []
    for name in names:
        fh = open(dcm_dir / name, "rb")
        handles.append(fh)
        data.add("dicom_files", (fh, name, "application/dicom"))
    resp = client.post("/upload", data=data, content_type="multipart/form-data")
    for fh in handles:
        fh.close()
    assert resp.status_code == 302
    return resp.headers["Location"].rstrip("/").split("/")[-1]


@pytest.fixture()
def dataset_factory(tmp_path):
    """返回 (dir, 规格列表) 合成器：specs 为 (patient_id, sop_uid) 元组。"""
    dcm_dir = tmp_path / "dcms"
    dcm_dir.mkdir()

    def build(specs):
        names = []
        for idx, (pid, sop) in enumerate(specs):
            name = f"f_{idx:03d}.dcm"
            _make_dcm(dcm_dir / name, pid, sop)
            names.append(name)
        return names

    return dcm_dir, build


def _publish(client, dcm_dir, names):
    bid = _upload(client, dcm_dir, names)
    assert client.get(f"/batches/{bid}/download").status_code == 200
    return bid


def _create_split(client, batch_ids, target, parent_id=None):
    data = MultiDict()
    for bid in batch_ids:
        data.add("batch_ids", bid)
    data.add("target_instances", str(target))
    if parent_id:
        data.add("parent_id", parent_id)
    # 不跟随重定向：flash 保留在会话中，由调用方按 Location 取回页面断言
    return client.post("/splits", data=data, content_type="multipart/form-data",
                       follow_redirects=False)


def _flash_page(client, resp):
    """取回重定向目标页面（flash 在该页渲染一次）。"""
    assert resp.status_code == 302
    return client.get(resp.headers["Location"])


def _split_id(resp):
    assert resp.status_code == 302, resp.data
    return resp.headers["Location"].rstrip("/").split("/")[-1]


def _groups_of(split_id):
    conn = get_db()
    try:
        return {
            row["original_patient_id"]: row["grp"]
            for row in conn.execute(
                "SELECT original_patient_id, grp FROM split_patients WHERE split_id=?",
                (split_id,),
            ).fetchall()
        }
    finally:
        conn.close()


# --------------------------------------------------------------- 基本划分
def test_basic_split_two_groups_and_manifest(client, dataset_factory):
    dcm_dir, build = dataset_factory
    specs = [
        ("P1", "1.2.3.4.101"), ("P1", "1.2.3.4.102"), ("P1", "1.2.3.4.103"),
        ("P2", "1.2.3.4.201"), ("P2", "1.2.3.4.202"),
        ("P3", "1.2.3.4.301"),
    ]
    bid = _publish(client, dcm_dir, build(specs))
    sid = _split_id(_create_split(client, [bid], target=2))
    version = splits.get_split(sid)

    # 两组都有患者
    groups = _groups_of(sid)
    assert set(groups.values()) == {"train", "validation"}
    assert version["patient_count"] == 3
    assert version["instance_count"] == 6
    # 目标 2：P2 恰好 2 实例，应被选为验证集
    assert groups["P2"] == "validation"
    assert version["val_instance_count"] == 2

    # 患者表与实例表分组一致
    patients = splits.get_split_patients(sid)
    p2 = next(p for p in patients if p["original_patient_id"] == "P2")
    assert p2["instance_count"] == 2 and p2["grp"] == "validation"

    # 每版独立的匿名患者号：按原 ID 排序顺序编号
    anon = {p["original_patient_id"]: p["anon_patient_id"] for p in patients}
    assert anon == {"P1": "ANON-0001", "P2": "ANON-0002", "P3": "ANON-0003"}

    # 每版独立的新 SOP UID 清单
    insts = splits.get_split_instances(sid)
    assert len(insts) == 6
    assert all(i["new_sop_uid"].count(".") >= 3 and i["new_sop_uid"] != i["sop_uid"]
               for i in insts)
    # 新 UID 与批次匿名化的新 SOP UID 不同（划分版本独立换号）
    conn = get_db()
    try:
        batch_new = conn.execute(
            "SELECT new_sop_uid FROM instances WHERE sop_uid=?", ("1.2.3.4.101",)
        ).fetchone()["new_sop_uid"]
    finally:
        conn.close()
    split_new = next(i["new_sop_uid"] for i in insts if i["sop_uid"] == "1.2.3.4.101")
    assert split_new != batch_new

    # CSV 清单
    resp = client.get(f"/splits/{sid}/manifest")
    assert resp.status_code == 200
    text = resp.data.decode("utf-8-sig")
    assert "group,anon_patient_id,original_patient_id,original_sop_uid,new_sop_uid" in text
    assert "ANON-0002" in text and "validation" in text and "train" in text


# --------------------------------------------------------------- 确定性
def test_same_input_identical_split(client, dataset_factory):
    dcm_dir, build = dataset_factory
    specs = [(f"P{i:02d}", f"1.2.3.4.{i}.{j}") for i in range(1, 7) for j in range(1, 4)]
    bid = _publish(client, dcm_dir, build(specs))

    sid1 = _split_id(_create_split(client, [bid], target=7))
    sid2 = _split_id(_create_split(client, [bid], target=7))
    # 不同版本各自换号，但分组与匿名患者号必须一致
    assert _groups_of(sid1) == _groups_of(sid2)
    a1 = {p["original_patient_id"]: p["anon_patient_id"]
          for p in splits.get_split_patients(sid1)}
    a2 = {p["original_patient_id"]: p["anon_patient_id"]
          for p in splits.get_split_patients(sid2)}
    assert a1 == a2
    # 新 SOP UID 因版本加盐而不同，但各自内部确定性一致
    i1 = {i["sop_uid"]: i["new_sop_uid"] for i in splits.get_split_instances(sid1)}
    i2 = {i["sop_uid"]: i["new_sop_uid"] for i in splits.get_split_instances(sid2)}
    assert set(i1) == set(i2)
    assert all(i1[k] != i2[k] for k in i1)
    # 同版本重复派生结果稳定
    from app.identifiers import derive_split_sop_uid
    assert derive_split_sop_uid(sid1, "1.2.3.4.1.1") == i1["1.2.3.4.1.1"]


def test_subset_selection_unit():
    # 患者已排序；权重 [1,2,3]，目标 3：{3} 与 {1,2} 都给 3，
    # 取字典序更小的成员元组 ('P1','P2')
    ids = ["P1", "P2", "P3"]
    counts = {"P1": 1, "P2": 2, "P3": 3}
    chosen = splits.choose_validation_patients(ids, counts, 3)
    assert chosen == {"P1", "P2"}
    # 目标 100：全选最接近
    assert splits.choose_validation_patients(ids, counts, 100) == set(ids)
    # 目标 0 距离：空集（首版服务层会因验证集无患者而拒绝，但选择函数本身确定）
    assert splits.choose_validation_patients(ids, counts, 0) == set()
    # 固定分组场景：P1 已在验证集（1 个实例），目标总数 4，
    # 新患者 P2(2)/P3(3) 中选 P3 -> 总数 4
    chosen2 = splits.choose_validation_patients(
        ids, counts, 4, fixed_groups={"P1": "validation"}
    )
    assert chosen2 == {"P3"}


# --------------------------------------------------------------- 跨批重复 SOP
def test_duplicate_sop_across_batches_counted_once(client, dataset_factory):
    dcm_dir, build = dataset_factory
    # 批次 1：P1 两个实例（其中 s1 与批次 2 重复）
    bid1 = _publish(client, dcm_dir, build([("P1", "1.2.3.4.1001"), ("P1", "1.2.3.4.1002")]))
    # 批次 2：同样的 s1（同字节）+ P2 一个实例
    bid2 = _publish(client, dcm_dir, build([("P1", "1.2.3.4.1001"), ("P2", "1.2.3.4.1003")]))

    sid = _split_id(_create_split(client, [bid1, bid2], target=1))
    version = splits.get_split(sid)
    # s1 只计一次 => 总共 3 个不同实例、2 名患者
    assert version["instance_count"] == 3
    assert version["patient_count"] == 2
    conn = get_db()
    try:
        n = conn.execute(
            "SELECT COUNT(*) c FROM split_instances WHERE split_id=? AND sop_uid=?",
            (sid, "1.2.3.4.1001"),
        ).fetchone()["c"]
    finally:
        conn.close()
    assert n == 1


# --------------------------------------------------------------- 容量上限
def test_rejects_over_30_patients(client, dataset_factory):
    dcm_dir, build = dataset_factory
    specs = [(f"P{i:02d}", f"1.2.3.4.{i}.1") for i in range(31)]
    bid = _publish(client, dcm_dir, build(specs))
    resp = _create_split(client, [bid], target=10)
    assert "30 名患者".encode() in _flash_page(client, resp).data
    assert splits.list_splits() == []  # 失败不留版本


def test_rejects_over_200_instances(client, dataset_factory):
    dcm_dir, build = dataset_factory
    # 25 名患者 × 9 实例 = 225（患者不超限，实例超限）
    specs = [(f"P{i:02d}", f"1.2.3.4.{i}.{j}") for i in range(25) for j in range(9)]
    bid = _publish(client, dcm_dir, build(specs))
    resp = _create_split(client, [bid], target=50)
    assert "200 个不同实例".encode() in _flash_page(client, resp).data
    assert splits.list_splits() == []


# --------------------------------------------------------------- 仅 ready 批次
def test_non_ready_batch_rejected(client, dataset_factory, monkeypatch):
    from app import services
    dcm_dir, build = dataset_factory
    bid = _publish(client, dcm_dir, build([("P1", "1.2.3.4.1001"), ("P2", "1.2.3.4.1002")]))

    # 制造一个 failed 批次
    monkeypatch.setattr(services, "_build_zip",
                        lambda batch_id, plan: (_ for _ in ()).throw(RuntimeError("boom")))
    failed_id = _upload(client, dcm_dir, build([("P3", "1.2.3.4.1003")]))
    monkeypatch.undo()
    assert services.get_batch(failed_id)["status"] == "failed"

    resp = _create_split(client, [bid, failed_id], target=1)
    assert "完整已发布".encode() in _flash_page(client, resp).data
    assert splits.list_splits() == []
    # 划分页的可选批次里不出现 failed 批次
    assert failed_id.encode() not in client.get("/splits").data


# --------------------------------------------------------------- PatientID 缺失
def test_missing_patient_id_rejected(client, tmp_path):
    # 直接构造一个无 PatientID 的 DICOM
    no_pid_dir = tmp_path / "npid"
    no_pid_dir.mkdir()
    path = no_pid_dir / "noid.dcm"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = "1.2.3.4.5001"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), Dataset(), file_meta=meta, preamble=b"\0" * 128)
    ds.StudyInstanceUID = "1.2.3.4.5002"
    ds.SeriesInstanceUID = "1.2.3.4.5003"
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = "1.2.3.4.5001"
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(str(path), write_like_original=False)

    bid = _publish(client, no_pid_dir, ["noid.dcm"])
    resp = _create_split(client, [bid], target=1)
    assert "缺少原 PatientID".encode() in _flash_page(client, resp).data
    assert splits.list_splits() == []


# --------------------------------------------------------------- 对象文件缺失
def test_missing_object_file_rejected(client, dataset_factory):
    from app import config
    dcm_dir, build = dataset_factory
    bid = _publish(client, dcm_dir, build([("P1", "1.2.3.4.1001"), ("P2", "1.2.3.4.1002")]))

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT object_path FROM instances WHERE sop_uid=?", ("1.2.3.4.1001",)
        ).fetchone()
    finally:
        conn.close()
    obj = config.get_objects_dir() / row["object_path"]
    obj.unlink()
    try:
        resp = _create_split(client, [bid], target=1)
        assert "对象文件缺失".encode() in _flash_page(client, resp).data
        assert splits.list_splits() == []
    finally:
        # 数据目录随 tmp_path 销毁，无需手工恢复
        pass


# --------------------------------------------------------------- 增补：旧患者随原组
def test_supplement_keeps_old_patients_groups(client, dataset_factory):
    dcm_dir, build = dataset_factory
    # 首版：P1(3 实例)、P2(2 实例)，目标 2 => P2 进验证集
    bid1 = _publish(client, dcm_dir, build([
        ("P1", "1.2.3.4.2001"), ("P1", "1.2.3.4.2002"), ("P1", "1.2.3.4.2003"),
        ("P2", "1.2.3.4.3001"), ("P2", "1.2.3.4.3002"),
    ]))
    v1 = _split_id(_create_split(client, [bid1], target=2))
    assert _groups_of(v1) == {"P1": "train", "P2": "validation"}

    # 增补批次：P1 新实例 + 新患者 P3(2 实例)
    bid2 = _publish(client, dcm_dir, build([
        ("P1", "1.2.3.4.2004"),
        ("P3", "1.2.3.4.4001"), ("P3", "1.2.3.4.4002"),
    ]))
    # 目标验证总数 4：旧验证 P2=2，新患者里 P3=2 恰好补齐
    v2 = _split_id(_create_split(client, [bid1, bid2], target=4, parent_id=v1))

    groups2 = _groups_of(v2)
    assert groups2["P1"] == "train"      # 旧患者随原组
    assert groups2["P2"] == "validation"
    assert groups2["P3"] == "validation"
    ver2 = splits.get_split(v2)
    assert ver2["parent_id"] == v1
    assert ver2["instance_count"] == 8   # 7 个不同实例? 3+2+1+2 = 8
    assert ver2["val_instance_count"] == 4

    # P1 的新实例 a4 随 P1 进 train
    conn = get_db()
    try:
        grp_a4 = conn.execute(
            "SELECT grp FROM split_instances WHERE split_id=? AND sop_uid=?",
            (v2, "1.2.3.4.2004"),
        ).fetchone()["grp"]
    finally:
        conn.close()
    assert grp_a4 == "train"

    # 旧版本不可变：v1 仍只有 5 个实例、不含 a4
    assert splits.get_split(v1)["instance_count"] == 5
    old_sops = {i["sop_uid"] for i in splits.get_split_instances(v1)}
    assert "1.2.3.4.2004" not in old_sops


def test_supplement_requires_parent_batches(client, dataset_factory):
    dcm_dir, build = dataset_factory
    bid1 = _publish(client, dcm_dir, build([("P1", "1.2.3.4.2001"), ("P2", "1.2.3.4.3001")]))
    v1 = _split_id(_create_split(client, [bid1], target=1))
    # 新批次包含父版本的全部患者（避免触发“患者缺失”），外加新患者
    bid2 = _publish(client, dcm_dir, build([
        ("P1", "1.2.3.4.2001"), ("P2", "1.2.3.4.3001"), ("P3", "1.2.3.4.4001"),
    ]))
    # 丢掉父批次 bid1，只提交新批次 => 拒绝
    resp = _create_split(client, [bid2], target=1, parent_id=v1)
    assert "不能移除父版本已使用的批次".encode() in _flash_page(client, resp).data
    assert len(splits.list_splits()) == 1


def test_supplement_identical_data_rejected(client, dataset_factory):
    dcm_dir, build = dataset_factory
    bid1 = _publish(client, dcm_dir, build([("P1", "1.2.3.4.2001"), ("P2", "1.2.3.4.3001")]))
    v1 = _split_id(_create_split(client, [bid1], target=1))
    resp = _create_split(client, [bid1], target=1, parent_id=v1)
    assert "没有可增补的新实例".encode() in _flash_page(client, resp).data
    assert len(splits.list_splits()) == 1


# --------------------------------------------------------------- 后续上传不改旧清单
def test_later_upload_does_not_change_old_split(client, dataset_factory):
    dcm_dir, build = dataset_factory
    bid1 = _publish(client, dcm_dir, build([("P1", "1.2.3.4.2001"), ("P2", "1.2.3.4.3001")]))
    v1 = _split_id(_create_split(client, [bid1], target=1))
    before = [(i["sop_uid"], i["new_sop_uid"], i["grp"])
              for i in splits.get_split_instances(v1)]

    # 之后再上传新批次（含旧患者的新实例与全新患者）
    _publish(client, dcm_dir, build([
        ("P1", "1.2.3.4.2002"), ("P3", "1.2.3.4.4001"),
    ]))
    after = [(i["sop_uid"], i["new_sop_uid"], i["grp"])
             for i in splits.get_split_instances(v1)]
    assert before == after
    assert splits.get_split(v1)["instance_count"] == 2


# --------------------------------------------------------------- 失败不留半份版本
def test_failure_leaves_no_split_rows(client, dataset_factory):
    dcm_dir, build = dataset_factory
    bid = _publish(client, dcm_dir, build([("P1", "1.2.3.4.2001")]))
    conn = get_db()
    try:
        before = {
            t: conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
            for t in ("split_versions", "split_patients", "split_instances", "split_batches")
        }
    finally:
        conn.close()
    # 单患者无法让两组都有患者 => 拒绝
    resp = _create_split(client, [bid], target=1)
    assert "至少需要 1 名患者".encode() in _flash_page(client, resp).data
    conn = get_db()
    try:
        after = {
            t: conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
            for t in ("split_versions", "split_patients", "split_instances", "split_batches")
        }
    finally:
        conn.close()
    assert before == after == {"split_versions": 0, "split_patients": 0,
                               "split_instances": 0, "split_batches": 0}


def test_invalid_target_rejected(client, dataset_factory):
    dcm_dir, build = dataset_factory
    bid = _publish(client, dcm_dir, build([("P1", "1.2.3.4.2001"), ("P2", "1.2.3.4.3001")]))
    for bad in ("0", "-3", "abc", ""):
        data = MultiDict([("batch_ids", bid), ("target_instances", bad)])
        resp = client.post("/splits", data=data, content_type="multipart/form-data")
        assert resp.status_code == 302
    assert splits.list_splits() == []


def test_empty_selection_rejected(client):
    resp = client.post("/splits", data=MultiDict([("target_instances", "5")]),
                       content_type="multipart/form-data")
    assert "请至少选择一个批次".encode() in _flash_page(client, resp).data
    assert splits.list_splits() == []


def test_unknown_split_404(client):
    assert client.get("/splits/deadbeef").status_code == 404
    assert client.get("/splits/deadbeef/manifest").status_code == 404
