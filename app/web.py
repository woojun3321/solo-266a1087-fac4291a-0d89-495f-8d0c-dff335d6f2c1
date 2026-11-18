"""Flask 应用工厂与路由。"""
from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from . import config, services, splits
from .db import get_db, init_db, recover_interrupted_batches
from .splits import SplitError


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-me")

    init_db()
    recover_interrupted_batches()

    @app.get("/")
    def index():
        return render_template("index.html", batches=services.list_batches())

    @app.post("/upload")
    def upload():
        files = request.files.getlist("dicom_files")
        if not files or all(not f.filename for f in files):
            flash("请至少选择一个 DICOM 文件", "error")
            return redirect(url_for("index"))
        try:
            batch_id, saved = services.save_uploads(files)
        except Exception as exc:  # noqa: BLE001
            flash(f"上传暂存失败: {exc}", "error")
            return redirect(url_for("index"))
        try:
            services.run_batch(batch_id, saved)
        except services.BatchError as exc:
            flash(str(exc), "error")
            return redirect(url_for("batch_detail", batch_id=batch_id))
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("批次 %s 处理异常", batch_id)
            flash(f"处理失败: {exc}", "error")
            return redirect(url_for("batch_detail", batch_id=batch_id))
        flash(f"批次 {batch_id} 处理完成", "ok")
        return redirect(url_for("batch_detail", batch_id=batch_id))

    @app.get("/batches/<batch_id>")
    def batch_detail(batch_id: str):
        batch = services.get_batch(batch_id)
        if batch is None:
            abort(404)
        conn = get_db()
        try:
            files = conn.execute(
                "SELECT * FROM batch_files WHERE batch_id=? ORDER BY orig_name",
                (batch_id,),
            ).fetchall()
        finally:
            conn.close()
        return render_template("batch.html", batch=batch, files=files)

    @app.get("/batches/<batch_id>/download")
    def download(batch_id: str):
        batch = services.get_batch(batch_id)
        if batch is None:
            abort(404)
        if batch["status"] != "ready" or not batch["zip_path"]:
            # 半成品绝不提供下载
            abort(409, description="批次尚未处理成功，无可下载文件包")
        zip_path = Path(batch["zip_path"])
        if not zip_path.exists():
            abort(404, description="文件包缺失")
        return send_file(
            zip_path,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"batch_{batch_id}.zip",
        )

    # ------------------------------------------------------------ 训练/验证划分
    @app.get("/splits")
    def split_index():
        return render_template(
            "splits/index.html",
            ready_batches=splits.list_ready_batches(),
            versions=splits.list_splits(),
        )

    @app.post("/splits")
    def split_create():
        form = request.form
        batch_ids = form.getlist("batch_ids")
        target_raw = form.get("target_instances", "").strip()
        parent_id = (form.get("parent_id") or "").strip() or None
        try:
            target = int(target_raw)
        except (TypeError, ValueError):
            flash("验证集目标实例数必须是正整数", "error")
            return redirect(url_for("split_index"))
        try:
            split_id = splits.create_split(batch_ids, target, parent_id)
        except SplitError as exc:
            flash(f"划分被拒绝：{exc}", "error")
            return redirect(url_for("split_index"))
        flash(f"划分版本 {split_id} 已保存", "ok")
        return redirect(url_for("split_detail", split_id=split_id))

    @app.get("/splits/<split_id>")
    def split_detail(split_id: str):
        version = splits.get_split(split_id)
        if version is None:
            abort(404)
        return render_template(
            "splits/detail.html",
            version=version,
            patients=splits.get_split_patients(split_id),
            instances=splits.get_split_instances(split_id),
            used_batches=splits.get_split_batches(split_id),
            ready_batches=splits.list_ready_batches(),
        )

    @app.get("/splits/<split_id>/manifest")
    def split_manifest(split_id: str):
        version = splits.get_split(split_id)
        if version is None:
            abort(404)
        data = splits.build_manifest_csv(split_id)
        return send_file(
            BytesIO(data),
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"split_{split_id}_manifest.csv",
        )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.errorhandler(413)
    def too_large(_err):
        flash("上传内容超过服务端大小限制", "error")
        return redirect(url_for("index"))

    return app
