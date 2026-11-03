"""Shared parsing/validation of per-request LLM endpoint parameters.

Every job route (discover, extract, extract-local, repeatability) accepts the
same optional fields: ``model``, ``use_custom_llm``, ``llm_base_url``,
``llm_api_key`` and ``llm_temperature``. This module parses them in one place
and validates the custom base URL so the backend cannot be abused to send
requests into the internal network (SSRF).
"""
from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

from services.openai_service import DEFAULT_MODEL

_TRUE_VALUES = {"1", "true", "yes", "on"}


class InvalidLlmEndpoint(ValueError):
    """Raised when a client-supplied LLM base URL is not allowed."""


@dataclass(frozen=True)
class LlmParams:
    model_name: str
    base_url: str
    api_key: str
    temperature: float | None


def _flag(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in _TRUE_VALUES


def _allowed_hosts() -> set[str] | None:
    """Explicit allowlist from LLM_ALLOWED_HOSTS ("*" disables the check)."""
    raw = os.getenv("LLM_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def _is_public_address(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local
        or ip.is_multicast or ip.is_reserved or ip.is_unspecified
    )


def validate_llm_base_url(base_url: str) -> None:
    """Raise InvalidLlmEndpoint unless *base_url* may be contacted.

    With ``LLM_ALLOWED_HOSTS`` set, only the listed hosts are accepted (``*``
    accepts any). Otherwise any http(s) host is accepted as long as all of its
    resolved addresses are public (no localhost / private / link-local ranges).
    """
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise InvalidLlmEndpoint("Custom LLM URL must be an http(s) URL with a host name.")
    host = parsed.hostname.lower()

    allowed = _allowed_hosts()
    if allowed is not None:
        if "*" in allowed or host in allowed:
            return
        raise InvalidLlmEndpoint(f"Custom LLM host '{host}' is not allowed on this server.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise InvalidLlmEndpoint(f"Custom LLM host '{host}' cannot be resolved.") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_public_address(a) for a in addresses):
        raise InvalidLlmEndpoint(
            f"Custom LLM host '{host}' points to a private or local address, which is not allowed."
        )


def parse_llm_params(source) -> LlmParams:
    """Parse LLM params from ``request.form`` or a JSON dict.

    Custom credentials are only honoured when ``use_custom_llm`` is truthy, so
    stale values left in the browser cannot silently redirect a job.
    """
    model_name = str(source.get("model") or DEFAULT_MODEL)
    base_url = str(source.get("llm_base_url") or "").strip()
    api_key = str(source.get("llm_api_key") or "").strip()
    if not _flag(source.get("use_custom_llm")):
        base_url = ""
        api_key = ""
    if base_url:
        validate_llm_base_url(base_url)

    raw_temp = source.get("llm_temperature")
    try:
        temperature = float(raw_temp) if raw_temp not in (None, "") else None
    except (TypeError, ValueError):
        temperature = None
    return LlmParams(model_name=model_name, base_url=base_url, api_key=api_key, temperature=temperature)
