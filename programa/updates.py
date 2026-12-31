"""Check GitHub Releases for a newer GatoMatz version using Windows WinHTTP."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import re

APP_VERSION = "1.5.0"
REPO_HOST = "github.com"
REPO_PATH = "matheusvicente-dev/gatomatz"
LATEST_RELEASE_PATH = f"/{REPO_PATH}/releases/latest"
RELEASES_URL = f"https://{REPO_HOST}{LATEST_RELEASE_PATH}"

_TAG_PREFIXES = (
    f"https://{REPO_HOST}/{REPO_PATH}/releases/tag/",
    f"/{REPO_PATH}/releases/tag/",
)
_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)*)$", re.IGNORECASE)

_WINHTTP_ACCESS_TYPE_DEFAULT_PROXY = 0
_WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY = 4
_INTERNET_DEFAULT_HTTPS_PORT = 443
_WINHTTP_FLAG_SECURE = 0x00800000
_WINHTTP_OPTION_REDIRECT_POLICY = 88
_WINHTTP_OPTION_REDIRECT_POLICY_NEVER = 0
_WINHTTP_QUERY_STATUS_CODE = 19
_WINHTTP_QUERY_LOCATION = 33
_WINHTTP_QUERY_FLAG_NUMBER = 0x20000000
_TIMEOUT_MS = 5000


def _load_winhttp() -> ctypes.WinDLL:
    wh = ctypes.WinDLL("winhttp", use_last_error=True)
    wh.WinHttpOpen.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    wh.WinHttpOpen.restype = wintypes.HANDLE
    wh.WinHttpSetTimeouts.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    wh.WinHttpSetTimeouts.restype = wintypes.BOOL
    wh.WinHttpConnect.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.WORD, wintypes.DWORD]
    wh.WinHttpConnect.restype = wintypes.HANDLE
    wh.WinHttpOpenRequest.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    wh.WinHttpOpenRequest.restype = wintypes.HANDLE
    wh.WinHttpSetOption.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD]
    wh.WinHttpSetOption.restype = wintypes.BOOL
    wh.WinHttpSendRequest.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]
    wh.WinHttpSendRequest.restype = wintypes.BOOL
    wh.WinHttpReceiveResponse.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    wh.WinHttpReceiveResponse.restype = wintypes.BOOL
    wh.WinHttpQueryHeaders.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPVOID,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    wh.WinHttpQueryHeaders.restype = wintypes.BOOL
    wh.WinHttpCloseHandle.argtypes = [wintypes.HANDLE]
    wh.WinHttpCloseHandle.restype = wintypes.BOOL
    return wh


_winhttp: ctypes.WinDLL | None = None


def parse_version(text: str) -> tuple[int, ...] | None:
    """'v1.5.0' or '1.5.0' -> (1, 5, 0); None when not a numeric release version."""
    m = _VERSION_RE.match(text.strip())
    return tuple(int(p) for p in m.group(1).split(".")) if m else None


def is_newer(latest: str, current: str = APP_VERSION) -> bool:
    """True only when ``latest`` is strictly greater than ``current``."""
    a, b = parse_version(latest), parse_version(current)
    if a is None or b is None:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def extract_release_version(location: str) -> str | None:
    """Extract normalized version (e.g. '1.6.0') from GitHub's /releases/latest redirect Location."""
    clean = location.strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
    for prefix in _TAG_PREFIXES:
        if clean.lower().startswith(prefix.lower()):
            tag = clean[len(prefix):]
            parsed = parse_version(tag)
            if parsed is not None:
                return ".".join(str(p) for p in parsed)
    return None


def _fetch_latest_location() -> str | None:
    """HEAD /releases/latest without following redirects, returning the Location header if redirected."""
    global _winhttp
    if _winhttp is None:
        _winhttp = _load_winhttp()
    wh = _winhttp
    agent = f"GatoMatz/{APP_VERSION}"
    session = wh.WinHttpOpen(agent, _WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, None, None, 0)
    if not session:
        session = wh.WinHttpOpen(agent, _WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, None, None, 0)
    if not session:
        return None
    conn = req = None
    try:
        wh.WinHttpSetTimeouts(session, _TIMEOUT_MS, _TIMEOUT_MS, _TIMEOUT_MS, _TIMEOUT_MS)
        conn = wh.WinHttpConnect(session, REPO_HOST, _INTERNET_DEFAULT_HTTPS_PORT, 0)
        if not conn:
            return None
        req = wh.WinHttpOpenRequest(conn, "HEAD", LATEST_RELEASE_PATH, None, None, None, _WINHTTP_FLAG_SECURE)
        if not req:
            return None
        policy = wintypes.DWORD(_WINHTTP_OPTION_REDIRECT_POLICY_NEVER)
        if not wh.WinHttpSetOption(req, _WINHTTP_OPTION_REDIRECT_POLICY, ctypes.byref(policy), ctypes.sizeof(policy)):
            return None
        if not wh.WinHttpSendRequest(req, None, 0, None, 0, 0, 0):
            return None
        if not wh.WinHttpReceiveResponse(req, None):
            return None
        status = wintypes.DWORD(0)
        status_sz = wintypes.DWORD(ctypes.sizeof(status))
        if not wh.WinHttpQueryHeaders(
            req, _WINHTTP_QUERY_STATUS_CODE | _WINHTTP_QUERY_FLAG_NUMBER, None, ctypes.byref(status), ctypes.byref(status_sz), None
        ):
            return None
        if status.value not in (301, 302, 303, 307, 308):
            return None
        buf = ctypes.create_unicode_buffer(512)
        buf_sz = wintypes.DWORD(ctypes.sizeof(buf))
        if not wh.WinHttpQueryHeaders(req, _WINHTTP_QUERY_LOCATION, None, buf, ctypes.byref(buf_sz), None):
            return None
        return buf.value
    finally:
        for handle in (req, conn, session):
            if handle:
                wh.WinHttpCloseHandle(handle)


def check_latest_version() -> str | None:
    """Return latest published version (e.g. '1.6.0'), or None on network/parse error."""
    try:
        location = _fetch_latest_location()
    except OSError:
        return None
    return extract_release_version(location) if location else None


def open_download_page() -> bool:
    """Open the official GitHub Releases page in the user's default browser."""
    try:
        os.startfile(RELEASES_URL)
        return True
    except OSError:
        return False
