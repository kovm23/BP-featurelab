"""Per-session pipeline registry.

Each browser session gets its own MachineLearningPipeline instance so that
concurrent users do not overwrite each other's state.
"""
import logging
import os
import re
import threading
import time

from config import CHECKPOINT_FOLDER
from pipeline import MachineLearningPipeline

logger = logging.getLogger(__name__)

_SESSION_TTL = 24 * 3600  # seconds — for testing: evict idle sessions after 24 hours
_registry: dict[str, dict] = {}

# Session IDs come straight from the X-Session-ID header and are used as a
# directory name, so only allow a conservative charset (UUIDs, test IDs).
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class InvalidSessionId(ValueError):
    """Raised when a client-supplied session ID is not a safe identifier."""


def is_valid_session_id(session_id: str) -> bool:
    return bool(session_id) and bool(_SESSION_ID_RE.fullmatch(session_id))
_lock = threading.Lock()


def get_pipeline(session_id: str) -> MachineLearningPipeline:
    """Return (creating if needed) the pipeline for *session_id*."""
    if not is_valid_session_id(session_id):
        raise InvalidSessionId("Invalid X-Session-ID header.")
    with _lock:
        _cleanup_stale()
        if session_id not in _registry:
            folder = os.path.join(CHECKPOINT_FOLDER, "sessions", session_id)
            os.makedirs(folder, exist_ok=True)
            pl = MachineLearningPipeline(checkpoint_folder=folder)
            pl.load_state()
            _registry[session_id] = {"pipeline": pl, "last_used": time.time()}
            logger.info("Created new pipeline for session %s", session_id)
        else:
            _registry[session_id]["last_used"] = time.time()
        return _registry[session_id]["pipeline"]


def delete_session(session_id: str) -> None:
    """Remove a session's pipeline from the in-memory registry."""
    with _lock:
        _registry.pop(session_id, None)


def _cleanup_stale() -> None:
    """Evict sessions that have been idle longer than _SESSION_TTL.

    Must be called with *_lock* held.
    """
    now = time.time()
    stale = [k for k, v in _registry.items() if now - v["last_used"] > _SESSION_TTL]
    for k in stale:
        logger.info("Evicting idle session %s", k)
        del _registry[k]
