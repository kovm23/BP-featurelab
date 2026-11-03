"""Regression tests for the security/robustness fixes from the code review."""
import io
import json
import os
import zipfile

import pytest

import app as app_module
import session_registry
from pipeline.feature_extraction import _checkpoint_fingerprint, _load_checkpoint
from pipeline.model import MachineLearningPipeline
from utils import llm_params
from utils.llm_params import InvalidLlmEndpoint, parse_llm_params, validate_llm_base_url

# --------------------------------------------------------------- session IDs

@pytest.mark.parametrize("bad_id", ["../../etc", "a/b", "..", "x" * 65, "a b", ""])
def test_invalid_session_id_is_rejected(bad_id):
    assert not session_registry.is_valid_session_id(bad_id)
    with pytest.raises(session_registry.InvalidSessionId):
        session_registry.get_pipeline(bad_id)


def test_path_traversal_session_header_returns_400():
    response = app_module.app.test_client().get(
        "/state", headers={"X-Session-ID": "../../.."}
    )
    assert response.status_code == 400
    assert "Session" in response.json["error"]


@pytest.mark.parametrize("good_id", ["default", "route-test", "3f2b8c1e-1d2a-4c55-9a77-0b1c2d3e4f50"])
def test_valid_session_ids(good_id):
    assert session_registry.is_valid_session_id(good_id)


# ------------------------------------------------------------ session import

def test_import_session_ignores_pickles(monkeypatch, tmp_path):
    pipeline = MachineLearningPipeline(checkpoint_folder=str(tmp_path))
    pipeline.feature_spec = {"f1": [0, 1]}
    pipeline.is_trained = True
    pipeline.save_state()
    with open(pipeline._state_json, encoding="utf-8") as f:
        state_json = f.read()

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pipeline_state.json", state_json)
        zf.writestr("model.pkl", b"malicious pickle payload")
    archive.seek(0)

    monkeypatch.setattr(app_module, "get_pipeline", lambda: pipeline)
    response = app_module.app.test_client().post(
        "/import-session",
        data={"file": (archive, "session.zip")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200, response.json
    assert "model.pkl" not in response.json["imported_files"]
    assert not os.path.exists(os.path.join(tmp_path, "model.pkl"))
    assert response.json["needs_retraining"] is True
    assert pipeline.is_trained is False
    assert pipeline.feature_spec == {"f1": [0, 1]}


# ---------------------------------------------------------- job ownership

def test_only_one_job_per_session(tmp_path):
    import jobs

    pipeline = MachineLearningPipeline(checkpoint_folder=str(tmp_path))
    assert pipeline.claim_job("job-a")
    jobs.set_job("job-a", {"done": False})
    assert not pipeline.claim_job("job-b")

    # A job that already reported done no longer blocks (crash safety) ...
    jobs.update_job("job-a", done=True)
    assert pipeline.claim_job("job-b")
    # ... and an explicit release frees the session too.
    pipeline.release_job("job-b")
    assert pipeline.claim_job("job-c")


# --------------------------------------------------------- SSRF protection

@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434",
    "http://10.0.0.5/v1",
    "http://192.168.1.10",
    "http://169.254.169.254/latest/meta-data",
    "http://[::1]:8080",
    "file:///etc/passwd",
    "not a url",
])
def test_private_or_invalid_llm_urls_are_rejected(monkeypatch, url):
    monkeypatch.delenv("LLM_ALLOWED_HOSTS", raising=False)
    with pytest.raises(InvalidLlmEndpoint):
        validate_llm_base_url(url)


def test_public_ip_llm_url_is_accepted(monkeypatch):
    monkeypatch.delenv("LLM_ALLOWED_HOSTS", raising=False)
    validate_llm_base_url("https://8.8.8.8/v1")


def test_allowlist_restricts_hosts(monkeypatch):
    monkeypatch.setenv("LLM_ALLOWED_HOSTS", "litellm.vse.cz")
    validate_llm_base_url("https://litellm.vse.cz")
    with pytest.raises(InvalidLlmEndpoint):
        validate_llm_base_url("https://evil.example.com")


def test_custom_url_ignored_without_opt_in(monkeypatch):
    monkeypatch.delenv("LLM_ALLOWED_HOSTS", raising=False)
    # Without use_custom_llm the URL is dropped before validation.
    params = parse_llm_params({"llm_base_url": "http://127.0.0.1", "llm_api_key": "k"})
    assert params.base_url == "" and params.api_key == ""
    assert params.model_name == llm_params.DEFAULT_MODEL


def test_route_rejects_private_llm_url(monkeypatch):
    monkeypatch.delenv("LLM_ALLOWED_HOSTS", raising=False)
    response = app_module.app.test_client().post(
        "/repeatability-test",
        data={
            "file": (io.BytesIO(b"x"), "clip.mp4"),
            "use_custom_llm": "1",
            "llm_base_url": "http://127.0.0.1:5000",
            "llm_api_key": "k",
        },
        content_type="multipart/form-data",
        headers={"X-Session-ID": "ssrf-test"},
    )
    # Either the missing feature spec or the URL check rejects it — never 200.
    assert response.status_code == 400


# -------------------------------------------------- extraction checkpoints

def test_checkpoint_from_other_run_is_ignored(tmp_path):
    path = tmp_path / "extract_training.json"
    fp_old = _checkpoint_fingerprint(["/x/a.mp4"], "prompt v1", "m")
    fp_new = _checkpoint_fingerprint(["/x/a.mp4"], "prompt v2", "m")
    assert fp_old != fp_new

    path.write_text(json.dumps({"fingerprint": fp_old, "rows": [{"media_name": "a"}]}))
    assert _load_checkpoint(str(path), fp_new) == []
    assert _load_checkpoint(str(path), fp_old) == [{"media_name": "a"}]

    # Legacy list format (no fingerprint) must never be resumed.
    path.write_text(json.dumps([{"media_name": "a"}]))
    assert _load_checkpoint(str(path), fp_old) == []


def test_invalidate_phase1_removes_extraction_checkpoints(tmp_path):
    pipeline = MachineLearningPipeline(checkpoint_folder=str(tmp_path))
    for kind in ("training", "testing"):
        (tmp_path / f"extract_{kind}.json").write_text("{}")
    pipeline.invalidate_from_phase(1)
    assert not (tmp_path / "extract_training.json").exists()
    assert not (tmp_path / "extract_testing.json").exists()
