"""Phase 2 & 4: /extract and /extract-local endpoints."""
import json
import logging
import os
import shutil
import threading
import uuid

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

import jobs as job_registry
from config import ALLOWED_EXTENSIONS, DATASET_FOLDER, UPLOAD_FOLDER
from extensions import JOB_RATE_LIMIT, limiter
from pipeline.feature_schema import normalize_feature_spec
from utils.csv_utils import load_labels_from_path, load_labels_from_request
from utils.file_utils import allowed_file, extract_zip_contents
from utils.llm_params import InvalidLlmEndpoint, LlmParams, parse_llm_params

logger = logging.getLogger(__name__)

extract_bp = Blueprint("extract", __name__)


# /extract-local reads a ZIP that already sits on the server. It is an
# operator/debug convenience (the SPA uploads via /extract), so it is disabled
# unless explicitly enabled and only reads from the app's own data folders.
_EXTRACT_LOCAL_ENABLED = os.getenv("ENABLE_EXTRACT_LOCAL", "false").strip().lower() in ("1", "true", "yes")
_SAFE_PREFIXES = [
    os.path.realpath(UPLOAD_FOLDER),
    os.path.realpath(DATASET_FOLDER),
]


def _start_extraction(pipeline, media_files, feature_spec, llm: LlmParams,
                       dataset_type, csv_path, labels_df, extract_path,
                       cleanup_paths=None):
    """Create a job and run extraction in a background thread.

    Returns the job ID, or ``None`` when another job already runs for this
    session (the caller then cleans up and answers 409).
    """
    job_id = str(uuid.uuid4())
    if not pipeline.claim_job(job_id):
        return None
    pipeline.invalidate_from_phase(2 if dataset_type == "training" else 4)
    pipeline.save_state()
    job_registry.set_job(job_id, {"progress": 0, "stage": "Starting extraction...", "done": False})

    def _run():
        try:
            pipeline.extract_features_async(
                media_files, feature_spec, job_id, llm.model_name,
                dataset_type, csv_path, labels_df,
                llm_base_url=llm.base_url, llm_api_key=llm.api_key,
                llm_temperature=llm.temperature,
            )
        finally:
            pipeline.release_job(job_id)
            shutil.rmtree(extract_path, ignore_errors=True)
            for p in (cleanup_paths or []):
                try:
                    os.remove(p)
                except OSError:
                    pass

    threading.Thread(target=_run, daemon=True).start()
    return job_id


@extract_bp.route("/extract", methods=["POST"])
@limiter.limit(JOB_RATE_LIMIT)
def api_extract():
    """Phase 2 & 4: Async feature extraction from a ZIP dataset (upload)."""
    from app import get_pipeline
    pipeline = get_pipeline()

    if "file" not in request.files:
        return jsonify({"error": "No ZIP file uploaded"}), 400

    file = request.files["file"]
    if not allowed_file(file.filename, ALLOWED_EXTENSIONS["zip"]):
        return jsonify({"error": "Allowed format: .zip"}), 400

    try:
        llm = parse_llm_params(request.form)
    except InvalidLlmEndpoint as e:
        return jsonify({"error": str(e)}), 400
    try:
        feature_spec = json.loads(request.form.get("feature_spec", "{}"))
    except (json.JSONDecodeError, TypeError):
        return jsonify({"error": "Invalid feature_spec JSON."}), 400
    feature_spec = normalize_feature_spec(feature_spec)
    dataset_type = request.form.get("dataset_type", "training")

    if not feature_spec:
        return jsonify({"error": "Missing feature_spec."}), 400

    labels_df = load_labels_from_request(request, DATASET_FOLDER)

    zip_path = os.path.join(DATASET_FOLDER, f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}")
    file.save(zip_path)

    extract_path = os.path.join(DATASET_FOLDER, f"extract_{uuid.uuid4()}")
    os.makedirs(extract_path, exist_ok=True)

    def _discard_upload():
        shutil.rmtree(extract_path, ignore_errors=True)
        try:
            os.remove(zip_path)
        except OSError:
            pass

    try:
        media_files, csv_path = extract_zip_contents(zip_path, extract_path)
    except Exception as e:
        _discard_upload()
        return jsonify({"error": f"Cannot extract ZIP: {e}"}), 400

    if not media_files:
        _discard_upload()
        return jsonify({"error": "ZIP contains no media files."}), 400

    job_id = _start_extraction(
        pipeline, media_files, feature_spec, llm,
        dataset_type, csv_path, labels_df, extract_path,
        cleanup_paths=[zip_path],
    )
    if job_id is None:
        _discard_upload()
        return jsonify({"error": "Another job is already running for this session. Wait for it to finish."}), 409
    return jsonify({"job_id": job_id, "media_count": len(media_files)})


@extract_bp.route("/extract-local", methods=["POST"])
@limiter.limit(JOB_RATE_LIMIT)
def api_extract_local():
    """Phase 2 & 4: Async feature extraction from a ZIP already on the server."""
    if not _EXTRACT_LOCAL_ENABLED:
        return jsonify({"error": "/extract-local is disabled on this server."}), 404

    from app import get_pipeline
    pipeline = get_pipeline()

    data = request.get_json()
    if not data:
        return jsonify({"error": "Expected a JSON body."}), 400

    zip_path = data.get("zip_path")
    try:
        llm = parse_llm_params(data)
    except InvalidLlmEndpoint as e:
        return jsonify({"error": str(e)}), 400
    feature_spec = data.get("feature_spec", {})
    feature_spec = normalize_feature_spec(feature_spec)
    dataset_type = data.get("dataset_type", "training")

    if not zip_path:
        return jsonify({"error": "Missing zip_path."}), 400

    # Prevent path traversal
    real_path = os.path.realpath(zip_path)
    if not any(real_path == prefix or real_path.startswith(prefix + os.sep) for prefix in _SAFE_PREFIXES):
        return jsonify({"error": "Path not allowed."}), 403

    if not os.path.exists(real_path):
        return jsonify({"error": "File not found."}), 400
    if not feature_spec:
        return jsonify({"error": "Missing feature_spec."}), 400

    raw_labels_path = data.get("labels_path", "")
    if raw_labels_path:
        real_labels = os.path.realpath(raw_labels_path)
        if not any(real_labels == prefix or real_labels.startswith(prefix + os.sep) for prefix in _SAFE_PREFIXES):
            return jsonify({"error": "labels_path not allowed."}), 403
    labels_df = load_labels_from_path(real_labels) if raw_labels_path else None

    extract_path = os.path.join(DATASET_FOLDER, f"extract_{uuid.uuid4()}")
    os.makedirs(extract_path, exist_ok=True)

    try:
        media_files, csv_path = extract_zip_contents(real_path, extract_path)
    except Exception as e:
        shutil.rmtree(extract_path, ignore_errors=True)
        return jsonify({"error": f"Cannot extract ZIP: {e}"}), 400

    if not media_files:
        shutil.rmtree(extract_path, ignore_errors=True)
        return jsonify({"error": "ZIP contains no media files."}), 400

    job_id = _start_extraction(
        pipeline, media_files, feature_spec, llm,
        dataset_type, csv_path, labels_df, extract_path,
    )
    if job_id is None:
        shutil.rmtree(extract_path, ignore_errors=True)
        return jsonify({"error": "Another job is already running for this session. Wait for it to finish."}), 409
    return jsonify({"job_id": job_id, "media_count": len(media_files)})
