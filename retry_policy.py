"""Classify temporary transport failures that are safe to retry."""

from __future__ import annotations

import errno
import socket
from urllib.error import HTTPError, URLError

RETRYABLE_ERRNOS = {
    getattr(errno, name)
    for name in (
        "EAGAIN",
        "EINTR",
        "ETIMEDOUT",
        "ECONNRESET",
        "ECONNABORTED",
        "ECONNREFUSED",
        "EHOSTUNREACH",
        "ENETUNREACH",
    )
    if hasattr(errno, name)
}
RETRYABLE_NETWORK_ERROR_NAMES = {"ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "TimeoutError"}


def is_retryable_http_status(status: int) -> bool:
    return status in {408, 425, 429} or 500 <= status < 600


def is_retryable_transport_error(error: BaseException) -> bool:
    if isinstance(error, HTTPError):
        return is_retryable_http_status(error.code)
    if isinstance(error, URLError):
        reason = error.reason
        return isinstance(reason, BaseException) and is_retryable_transport_error(reason)
    error_names = {error_type.__name__ for error_type in type(error).__mro__}
    if error_names.intersection(RETRYABLE_NETWORK_ERROR_NAMES):
        return True
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    if isinstance(error, OSError):
        return error.errno in RETRYABLE_ERRNOS
    status = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    return isinstance(status, int) and is_retryable_http_status(status)
