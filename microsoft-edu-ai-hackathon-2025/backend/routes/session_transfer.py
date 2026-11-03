"""Session transfer endpoints: export/import pipeline checkpoint bundle."""
import glob
import io
import logging
import os
import uuid
import zipfile

from flask import Blueprint, jsonify, request, send_file

from extensions import IMPORT_RATE_LIMIT, limiter

logger = logging.getLogger(__name__)

session_transfer_bp = Blueprint("session_transfer", __name__)

# Model pickles are deliberately NOT importable: unpickling an uploaded file
# would let anyone run arbitrary code on the server. Imported sessions keep
# their extracted data and the user re-runs Phase 3 to rebuild the model.
_ALLOWED_IMPORT_EXT = {".json", ".csv"}


def _reset_pipeline_memory(pipeline) -> None:
    """Reset in-memory pipeline fields to defaults before loading imported state."""
    pipeline.invalidate_from_phase(1)
    pipeline.target_variable = ""
    pipeline.target_mode = "regression"


def _clear_checkpoint_folder(checkpoint_folder: str) -> None:
    for pattern in ("*.json", "*.pkl", "*.csv"):
        for fpath in glob.glob(os.path.join(checkpoint_folder, pattern)):
            try:
                os.remove(fpath)
            except OSError as e:
                logger.warning("Failed to remove %s: %s", fpath, e)


@session_transfer_bp.route("/export-session", methods=["GET"])
def export_session():
    """Export current session checkpoint files as a ZIP archive."""
    from app import get_pipeline

    pipeline = get_pipeline()
    checkpoint_folder = pipeline._checkpoint_folder

    files = []
    for pattern in ("*.json", "*.csv"):
        files.extend(glob.glob(os.path.join(checkpoint_folder, pattern)))

    if not files:
        return jsonify({"error": "No session checkpoint data available to export."}), 400

    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in files:
            zf.write(fpath, arcname=os.path.basename(fpath))

    mem.seek(0)
    return send_file(
        mem,
        mimetype="application/zip",
        as_attachment=True,
        download_name="mfl_session_export.zip",
    )


@session_transfer_bp.route("/import-session", methods=["POST"])
@limiter.limit(IMPORT_RATE_LIMIT)
def import_session():
    """Import a previously exported session ZIP into current session."""
    from app import get_pipeline

    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "No session ZIP was uploaded."}), 400

    pipeline = get_pipeline()

    lock_id = f"import-{uuid.uuid4()}"
    if not pipeline.claim_job(lock_id):
        return jsonify({"error": "A job is still running for this session. Wait for it to finish."}), 409
    try:
        return _import_archive(pipeline, uploaded)
    finally:
        pipeline.release_job(lock_id)


def _import_archive(pipeline, uploaded):
    try:
        archive_bytes = uploaded.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            if not members:
                return jsonify({"error": "Uploaded ZIP is empty."}), 400

            _clear_checkpoint_folder(pipeline._checkpoint_folder)

            imported = []
            for member in members:
                base_name = os.path.basename(member.filename)
                if not base_name:
                    continue
                ext = os.path.splitext(base_name)[1].lower()
                if ext not in _ALLOWED_IMPORT_EXT:
                    continue

                out_path = os.path.join(pipeline._checkpoint_folder, base_name)
                with zf.open(member, "r") as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                imported.append(base_name)

        if not imported:
            return jsonify({"error": "ZIP does not contain supported checkpoint files (.json/.csv)."}), 400

        _reset_pipeline_memory(pipeline)
        loaded = pipeline.load_state()
        if not loaded:
            return jsonify({"error": "Imported files were copied, but pipeline state could not be loaded."}), 400

        needs_retraining = False
        if pipeline.is_trained and pipeline.model is None:
            # Metrics were imported but the model itself was not (see above).
            pipeline.invalidate_from_phase(3)
            pipeline.save_state()
            needs_retraining = True

        return jsonify({"ok": True, "imported_files": imported, "needs_retraining": needs_retraining})
    except zipfile.BadZipFile:
        return jsonify({"error": "Uploaded file is not a valid ZIP archive."}), 400
    except Exception as e:
        logger.exception("Session import failed")
        return jsonify({"error": str(e)}), 500
