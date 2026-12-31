"""Windows screen, work-area, taskbar geometry, and foreground-layer helpers."""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SPI_GETWORKAREA = 48
AUTO_HIDE_LEDGE_HEIGHT = 44

ABM_GETSTATE = 0x00000004
ABS_AUTOHIDE = 0x00000001
DWMWA_CLOAKED = 14
DWMWA_EXTENDED_FRAME_BOUNDS = 9

_DESKTOP_CLASSES = frozenset({"Progman", "WorkerW"})
_SHELL_IGNORE_CLASSES = frozenset(
    {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
)


class _APPBARDATA(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uCallbackMessage", wintypes.UINT),
        ("uEdge", wintypes.UINT),
        ("rc", wintypes.RECT),
        ("lParam", wintypes.LPARAM),
    ]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetSystemMetrics.argtypes = [ctypes.c_int]
_user32.GetSystemMetrics.restype = ctypes.c_int
_user32.SystemParametersInfoW.argtypes = [
    wintypes.UINT,
    wintypes.UINT,
    ctypes.c_void_p,
    wintypes.UINT,
]
_user32.SystemParametersInfoW.restype = wintypes.BOOL
_user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
_user32.FindWindowW.restype = wintypes.HWND
_user32.FindWindowExW.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
]
_user32.FindWindowExW.restype = wintypes.HWND
_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.GetWindowRect.restype = wintypes.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetWindow.restype = wintypes.HWND
_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.GetWindowLongW.restype = ctypes.c_long
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.IsZoomed.argtypes = [wintypes.HWND]
_user32.IsZoomed.restype = wintypes.BOOL
_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
_user32.EnumWindows.restype = wintypes.BOOL
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_oleacc = ctypes.OleDLL("oleacc")
_OWN_PID = ctypes.windll.kernel32.GetCurrentProcessId()

GW_OWNER = 4
GW_HWNDPREV = 3
GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CAPTION = 0x00C00000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

_user32.GetDC.argtypes = [wintypes.HWND]
_user32.GetDC.restype = wintypes.HDC
_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_gdi32 = ctypes.WinDLL("gdi32")
_gdi32.GetDeviceCaps.argtypes = [wintypes.HDC, ctypes.c_int]

_shell32 = ctypes.WinDLL("shell32", use_last_error=True)
_shell32.SHAppBarMessage.argtypes = [wintypes.DWORD, ctypes.POINTER(_APPBARDATA)]
_shell32.SHAppBarMessage.restype = ctypes.c_size_t

try:
    _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
    _dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
except OSError:  # pragma: no cover - older/non-DWM environments
    _dwmapi = None


@dataclass
class ScreenMetrics:
    """Bounds of the primary monitor, usable work area, and Windows taskbar."""

    screen_w: int
    screen_h: int
    work_left: int
    work_top: int
    work_right: int
    work_bottom: int
    taskbar_left: int
    taskbar_top: int
    taskbar_right: int
    taskbar_bottom: int
    taskbar_visible: bool
    taskbar_auto_hidden: bool = False
    live_tray_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    taskbar_icon_zones: tuple[tuple[int, int, int, int], ...] = ()


def _get_window_class(hwnd: int) -> str:
    """Return the Win32 class name for ``hwnd``, or empty string on failure."""
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(256)
    length = _user32.GetClassNameW(wintypes.HWND(hwnd), buf, len(buf))
    if length <= 0:
        return ""
    return buf.value


def _is_window_cloaked(hwnd: int) -> bool:
    """Return True if DWM reports ``hwnd`` as cloaked (hidden UWP/virtual-desktop window)."""
    if _dwmapi is None or not hwnd:
        return False
    cloaked = wintypes.DWORD(0)
    hr = _dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        DWMWA_CLOAKED,
        ctypes.byref(cloaked),
        ctypes.sizeof(cloaked),
    )
    return hr == 0 and cloaked.value != 0


def _query_taskbar_autohide() -> bool:
    """Query Shell appbar state for whether taskbar auto-hide is enabled."""
    abd = _APPBARDATA()
    abd.cbSize = ctypes.sizeof(_APPBARDATA)
    try:
        state = _shell32.SHAppBarMessage(ABM_GETSTATE, ctypes.byref(abd))
        return bool(state & ABS_AUTOHIDE)
    except OSError:
        return False


def get_live_taskbar_rect() -> tuple[int, int, int, int]:
    """Return the live ``Shell_TrayWnd`` window rect ``(left, top, right, bottom)``."""
    tb_hwnd = _user32.FindWindowW("Shell_TrayWnd", None)
    if not tb_hwnd:
        return (0, 0, 0, 0)
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(tb_hwnd, ctypes.byref(rect)):
        return (0, 0, 0, 0)
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def _merge_horizontal_zones(zones: list[tuple[int, int, int, int]]) -> tuple[tuple[int, int, int, int], ...]:
    """Merge zones with the same top that touch or sit within 12px; different heights stay apart."""
    if not zones:
        return ()
    ordered = sorted(zones, key=lambda z: (z[0], z[2]))
    merged: list[tuple[int, int, int, int]] = [ordered[0]]
    for l, t, r, b in ordered[1:]:
        pl, pt, pr, pb = merged[-1]
        if l <= pr + 12 and abs(t - pt) <= 2:
            merged[-1] = (min(pl, l), min(pt, t), max(pr, r), max(pb, b))
        else:
            merged.append((l, t, r, b))
    return tuple(merged)


def _overlay_zones_above_taskbar(
    tb_hwnd: int,
    tb_top: int,
    tb_bottom: int,
    screen_w: int,
) -> list[tuple[int, int, int, int]]:
    """Rects of small topmost windows drawn over the taskbar strip (e.g. a media mini player).

    Walks only the z-order ABOVE ``Shell_TrayWnd`` (what is painted over the taskbar),
    skipping this process, click-through, cloaked and big windows.
    """
    zones: list[tuple[int, int, int, int]] = []
    pid = wintypes.DWORD()
    hwnd = _user32.GetWindow(wintypes.HWND(tb_hwnd), GW_HWNDPREV)
    for _ in range(512):  # guard against z-order churn while walking
        if not hwnd:
            break
        h = int(hwnd)
        hwnd = _user32.GetWindow(wintypes.HWND(h), GW_HWNDPREV)
        if not _user32.IsWindowVisible(h) or _user32.IsIconic(h):
            continue
        ex = _user32.GetWindowLongW(h, GWL_EXSTYLE)
        if not ex & WS_EX_TOPMOST or ex & WS_EX_TRANSPARENT:
            continue
        _user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == _OWN_PID or _is_window_cloaked(h):
            continue
        r = wintypes.RECT()
        if not _user32.GetWindowRect(h, ctypes.byref(r)):
            continue
        l, t, rr, b = max(0, int(r.left)), int(r.top), min(screen_w, int(r.right)), int(r.bottom)
        # Must sit on the strip itself: overlap it, not rise far above it, and not be huge.
        if t >= tb_top - 40 and t < tb_bottom - 8 and b > tb_top + 8 and 16 <= rr - l <= screen_w // 2:
            zones.append((l, max(t, tb_top - 40), rr, tb_bottom))
    return zones


def _guest_zones_inside_taskbar(
    tb_hwnd: int,
    tb_top: int,
    tb_bottom: int,
    screen_w: int,
) -> list[tuple[int, int, int, int]]:
    """Rects of visible windows other programs embedded in the taskbar (e.g. Taskbar Media Player).

    UI Automation only lists Explorer's own buttons, and these are not above the taskbar either.
    """
    zones: list[tuple[int, int, int, int]] = []
    pid, r = wintypes.DWORD(), wintypes.RECT()
    _user32.GetWindowThreadProcessId(tb_hwnd, ctypes.byref(pid))
    shell_pid = pid.value
    h = None
    for _ in range(64):  # guard against siblings changing order while walking
        h = _user32.FindWindowExW(tb_hwnd, h, None, None)
        if not h:
            break
        _user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value in (shell_pid, _OWN_PID) or not _user32.IsWindowVisible(h):
            continue
        if _user32.GetWindowRect(h, ctypes.byref(r)):
            left, right = max(0, int(r.left)), min(screen_w, int(r.right))
            if 16 <= right - left <= screen_w // 2:
                zones.append((left, tb_top, right, tb_bottom))
    return zones


# --- Real taskbar button rects via UI Automation (what screen readers use) -------------------
# Win11's XAML taskbar no longer updates the legacy MSTaskListWClass rect, so app icons are read
# from UIA on a background thread (a scan costs ~20ms; too slow for the 10 Hz UI poll).
_UIA_REFRESH_SEC = 0.5
_uia_lock = threading.Lock()
_uia_spans: tuple[tuple[int, int], ...] = ()
_caret: tuple[int, int, int, int] | None = None
_uia_stamp = 0.0
_uia_thread: threading.Thread | None = None


def _com_call(obj: ctypes.c_void_p, idx: int, *args: object) -> None:
    """Call vtable method ``idx`` of a COM interface pointer (raises OSError on failed HRESULT)."""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, *([ctypes.c_void_p] * len(args)))
    proto(vtbl[idx])(obj, *args)


def _com_release(obj: ctypes.c_void_p) -> None:
    if obj:
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])(obj)


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]


def _display_scale() -> float:
    """App pixels per real pixel: below 1 when Windows enlarges the screen (125%, 150%...)."""
    dc = _user32.GetDC(None)
    try:
        return _gdi32.GetDeviceCaps(dc, 8) / _gdi32.GetDeviceCaps(dc, 118)  # HORZRES / DESKTOPHORZRES
    finally:
        _user32.ReleaseDC(None, dc)


def _scan_taskbar_buttons(automation: ctypes.c_void_p) -> tuple[tuple[int, int], ...]:
    """Return ``(left, right)`` of every button (Start, apps, tray) in the taskbar's XAML content."""
    tb = _user32.FindWindowW("Shell_TrayWnd", None)
    bridge = _user32.FindWindowExW(tb, None, "Windows.UI.Composition.DesktopWindowContentBridge", None) if tb else None
    if not bridge:
        return ()
    el, cond, arr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    spans: list[tuple[int, int]] = []
    scale = _display_scale()  # UI Automation answers in real pixels, every other call here in app pixels
    try:
        _com_call(automation, 6, bridge, ctypes.byref(el))  # IUIAutomation::ElementFromHandle
        _com_call(automation, 21, ctypes.byref(cond))  # CreateTrueCondition
        _com_call(el, 6, 4, cond, ctypes.byref(arr))  # FindAll(TreeScope_Descendants)
        count = ctypes.c_int()
        _com_call(arr, 3, ctypes.byref(count))
        for i in range(min(count.value, 400)):
            item = ctypes.c_void_p()
            _com_call(arr, 4, i, ctypes.byref(item))
            try:
                ctl, rect = ctypes.c_int(), wintypes.RECT()
                _com_call(item, 21, ctypes.byref(ctl))  # CurrentControlType
                _com_call(item, 43, ctypes.byref(rect))  # CurrentBoundingRectangle
                left, right = round(rect.left * scale), round(rect.right * scale)
                if ctl.value == 50000 and 8 < right - left < 300:  # UIA_ButtonControlTypeId
                    spans.append((left, right))
            finally:
                _com_release(item)
    finally:
        for obj in (arr, cond, el):
            _com_release(obj)
    return tuple(spans)


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        *((name, wintypes.HWND) for name in ("active", "focus", "capture", "menu", "move", "caret")),
        ("rcCaret", wintypes.RECT),
    ]


def _scan_caret(iid_accessible: _GUID) -> tuple[int, int, int, int] | None:
    """Text cursor of the program in use as ``(x, top, bottom, window)`` in app pixels, or None.

    Asks only where it is, never for the text, the field or the keys pressed.
    """
    hwnd, pid = _user32.GetForegroundWindow(), wintypes.DWORD()
    thread = _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) if hwnd else 0
    info = _GUITHREADINFO(cbSize=ctypes.sizeof(_GUITHREADINFO))
    if not thread or pid.value == _OWN_PID or not _user32.GetGUIThreadInfo(thread, ctypes.byref(info)):
        return None
    scale, caret = _display_scale(), ctypes.c_void_p()
    x, y, w, h = (ctypes.c_long() for _ in range(4))
    itself = (ctypes.c_longlong * 3)(3)  # VARIANT: VT_I4, CHILDID_SELF
    ours = _user32.SetThreadDpiAwarenessContext(-4)  # per monitor: every program answers in real pixels
    try:
        owner = wintypes.HWND(info.caret or info.focus or hwnd)
        _oleacc.AccessibleObjectFromWindow(
            owner, ctypes.c_ulong(0xFFFFFFF8), ctypes.byref(iid_accessible), ctypes.byref(caret)  # OBJID_CARET
        )
        _com_call(caret, 22, *map(ctypes.byref, (x, y, w, h, itself)))  # IAccessible::accLocation
    except OSError:
        return None  # this program does not tell
    finally:
        _com_release(caret)
        _user32.SetThreadDpiAwarenessContext(ours)
    if h.value <= 0:
        return None
    return round(x.value * scale), round(y.value * scale), round((y.value + h.value) * scale), int(hwnd)


def _uia_worker() -> None:
    global _uia_spans, _caret, _uia_stamp
    ole32 = ctypes.OleDLL("ole32")
    try:
        ole32.CoInitializeEx(None, 0)
        clsid, iid, iid_accessible, automation = _GUID(), _GUID(), _GUID(), ctypes.c_void_p()
        ole32.CLSIDFromString(ctypes.c_wchar_p("{618736e0-3c3d-11cf-810c-00aa00389b71}"), ctypes.byref(iid_accessible))
        ole32.CLSIDFromString(ctypes.c_wchar_p("{ff48dba4-60ef-4201-aa87-54103eef594e}"), ctypes.byref(clsid))
        ole32.CLSIDFromString(ctypes.c_wchar_p("{30cbe57d-d9d0-452a-ab13-7ac5ac4825ee}"), ctypes.byref(iid))
        ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(automation))
    except OSError:
        return  # no UIA: callers keep the legacy-rect fallback
    while True:
        try:
            spans = _scan_taskbar_buttons(automation)
        except (OSError, ZeroDivisionError):
            spans = ()  # explorer restarting, no screen etc.; retry next round
        try:
            caret = _scan_caret(iid_accessible)
        except (OSError, ZeroDivisionError):
            caret = None
        with _uia_lock:
            _uia_spans, _caret, _uia_stamp = spans, caret, time.monotonic()
        time.sleep(_UIA_REFRESH_SEC)


def _live_button_spans() -> tuple[tuple[int, int], ...]:
    """Latest UIA button spans, or ``()`` if the worker is missing or stale (start it lazily)."""
    global _uia_thread
    if _uia_thread is None:
        _uia_thread = threading.Thread(target=_uia_worker, name="taskbar-uia", daemon=True)
        _uia_thread.start()
    with _uia_lock:
        fresh = time.monotonic() - _uia_stamp < 3.0
        return _uia_spans if fresh else ()


def get_text_caret() -> tuple[int, int, int, int] | None:
    """Latest ``(x, top, bottom, window)`` of the text cursor, read by the thread the taskbar poll starts."""
    with _uia_lock:
        return _caret if time.monotonic() - _uia_stamp < 3.0 else None


def get_live_taskbar_icon_zones(
    screen_w: int,
    screen_h: int,
) -> tuple[bool, int, tuple[tuple[int, int, int, int], ...]]:
    """Detect whether a revealed Windows taskbar shows icon clusters and return their rects.

    Returns ``(revealed, taskbar_top, icon_zones)`` where ``icon_zones`` covers ONLY
    the occupied icon strips (Start + app icons, right-corner system tray/clock, and other
    programs' small windows inside or over the strip, such as media mini players), leaving empty
    translucent margins free so the desktop cat walks on the true floor there.
    """
    spans = _live_button_spans()  # also starts the UIA worker before the first reveal
    tb_hwnd = _user32.FindWindowW("Shell_TrayWnd", None)
    if not tb_hwnd:
        return (False, screen_h, ())
    tb_rect = wintypes.RECT()
    if not _user32.GetWindowRect(tb_hwnd, ctypes.byref(tb_rect)):
        return (False, screen_h, ())

    tb_left = max(0, int(tb_rect.left))
    tb_top = int(tb_rect.top)
    tb_right = min(screen_w, int(tb_rect.right))
    tb_bottom = min(screen_h, int(tb_rect.bottom))
    revealed = (
        tb_right > tb_left
        and tb_bottom > tb_top
        and (screen_h - 160) <= tb_top <= (screen_h - 14)
    )
    if not revealed:
        return (False, screen_h, ())

    zones: list[tuple[int, int, int, int]] = []

    # 1. Right-corner system tray / clock area
    tray_hwnd = _user32.FindWindowExW(tb_hwnd, None, "TrayNotifyWnd", None)
    if tray_hwnd:
        tr = wintypes.RECT()
        if _user32.GetWindowRect(tray_hwnd, ctypes.byref(tr)):
            tl = max(0, int(tr.left) - 10)
            tr_r = min(screen_w, int(tr.right))
            if tr_r > tl + 20:
                zones.append((tl, tb_top, tr_r, tb_bottom))

    # 2. Start button + pinned/running app icons: real per-button rects from UIA,
    #    else the legacy child-window rects, else a centered estimate.
    if spans:
        zones.extend((max(0, l), tb_top, min(screen_w, r), tb_bottom) for l, r in spans)
    else:
        rebar = _user32.FindWindowExW(tb_hwnd, None, "ReBarWindow32", None)
        task_sw = _user32.FindWindowExW(rebar, None, "MSTaskSwWClass", None) if rebar else None
        task_list = _user32.FindWindowExW(task_sw, None, "MSTaskListWClass", None) if task_sw else None
        start_btn = _user32.FindWindowExW(tb_hwnd, None, "Start", None)
        center: list[tuple[int, int]] = []
        for candidate_hwnd in (start_btn, task_list or task_sw):
            if candidate_hwnd:
                sr = wintypes.RECT()
                if _user32.GetWindowRect(candidate_hwnd, ctypes.byref(sr)):
                    cl = max(0, int(sr.left))
                    cr = min(screen_w, int(sr.right))
                    if 20 < (cr - cl) <= int(screen_w * 0.60):
                        center.append((cl, cr))
        if center:
            zones.extend((cl, tb_top, cr, tb_bottom) for cl, cr in center)
        else:
            est_w = min(int(screen_w * 0.36), max(280, screen_w // 4))
            est_l = max(0, (screen_w - est_w) // 2)
            zones.append((est_l, tb_top, min(screen_w, est_l + est_w), tb_bottom))

    # 3. Other programs' windows inside the strip or painted over it (mini players, widgets)
    zones.extend(_guest_zones_inside_taskbar(int(tb_hwnd), tb_top, tb_bottom, screen_w))
    zones.extend(_overlay_zones_above_taskbar(int(tb_hwnd), tb_top, tb_bottom, screen_w))

    return (True, tb_top, _merge_horizontal_zones(zones))


def is_desktop_foreground() -> bool:
    """Return True when the Windows desktop shell (Progman/WorkerW) is foreground."""
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return False
    return _get_window_class(int(hwnd)) in _DESKTOP_CLASSES


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def seconds_without_input() -> float:
    """How long ago the mouse or keyboard was last used; Windows only tells the time, never what was typed."""
    info = _LASTINPUTINFO(ctypes.sizeof(_LASTINPUTINFO))
    if not _user32.GetLastInputInfo(ctypes.byref(info)):
        return 0.0
    now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0


def is_busy_fullscreen() -> bool:
    """Whether a game, film or presentation fills the screen: no time for reminders."""
    state = ctypes.c_int(0)
    return ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) == 0 and state.value in (2, 3, 4)


def is_foreground_fullscreen(
    screen_w: int,
    screen_h: int,
    ignore_hwnd: int = 0,
) -> bool:
    """Return True only if a real foreground app covers the entire primary monitor.

    Ignores desktop shell windows (``Progman``, ``WorkerW``), the Windows taskbar
    (``Shell_TrayWnd``, ``Shell_SecondaryTrayWnd``), and ``ignore_hwnd``.
    Does not inspect or track app windows for cat collisions or interactions.
    """
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return False
    hwnd_int = int(hwnd)
    if ignore_hwnd and hwnd_int == int(ignore_hwnd):
        return False
    if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
        return False
    if _get_window_class(hwnd_int) in _SHELL_IGNORE_CLASSES:
        return False
    if _is_window_cloaked(hwnd_int):
        return False

    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    return (
        int(rect.left) <= 0
        and int(rect.top) <= 0
        and int(rect.right) >= int(screen_w)
        and int(rect.bottom) >= int(screen_h)
    )


def get_screen_metrics() -> ScreenMetrics:
    """Query Windows user32/shell32 APIs for screen, work-area, and taskbar bounds.

    When the taskbar is auto-hidden, ``taskbar_auto_hidden`` is True and a safe
    bottom ledge of ``AUTO_HIDE_LEDGE_HEIGHT`` pixels is still returned in
    ``taskbar_top..taskbar_bottom`` while ``live_tray_rect`` reflects the real
    current ``Shell_TrayWnd`` position.
    """
    screen_w = int(_user32.GetSystemMetrics(SM_CXSCREEN))
    screen_h = int(_user32.GetSystemMetrics(SM_CYSCREEN))
    if screen_w <= 0 or screen_h <= 0:
        screen_w = max(screen_w, 1920)
        screen_h = max(screen_h, 1080)

    work_rect = wintypes.RECT()
    if _user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work_rect), 0):
        work_left = max(0, int(work_rect.left))
        work_top = max(0, int(work_rect.top))
        work_right = min(screen_w, int(work_rect.right))
        work_bottom = min(screen_h, int(work_rect.bottom))
    else:
        work_left, work_top, work_right, work_bottom = 0, 0, screen_w, screen_h

    if work_right <= work_left:
        work_left, work_right = 0, screen_w
    if work_bottom <= work_top:
        work_top, work_bottom = 0, screen_h

    live_tray = get_live_taskbar_rect()
    tb_left, tb_top, tb_right, tb_bottom = live_tray

    full_work_area = (
        work_bottom == screen_h
        and work_top == 0
        and work_left == 0
        and work_right == screen_w
    )
    auto_hide_flag = _query_taskbar_autohide()

    tb_valid = (
        tb_right > tb_left
        and tb_bottom > tb_top
        and tb_top < screen_h
        and tb_bottom > 0
        and tb_left < screen_w
        and tb_right > 0
    )
    tray_on_screen = tb_valid and tb_top <= screen_h - 10
    taskbar_auto_hidden = bool(auto_hide_flag or full_work_area or (tb_valid and not tray_on_screen))

    if not tb_valid or not tray_on_screen:
        fallback_top = (
            work_bottom
            if work_bottom < screen_h
            else max(0, screen_h - AUTO_HIDE_LEDGE_HEIGHT)
        )
        return ScreenMetrics(
            screen_w=screen_w,
            screen_h=screen_h,
            work_left=work_left,
            work_top=work_top,
            work_right=work_right,
            work_bottom=work_bottom,
            taskbar_left=0,
            taskbar_top=fallback_top,
            taskbar_right=screen_w,
            taskbar_bottom=screen_h,
            taskbar_visible=False,
            taskbar_auto_hidden=taskbar_auto_hidden,
            live_tray_rect=live_tray,
        )

    revealed, _rtop, icon_zones = get_live_taskbar_icon_zones(screen_w, screen_h)
    return ScreenMetrics(
        screen_w=screen_w,
        screen_h=screen_h,
        work_left=work_left,
        work_top=work_top,
        work_right=work_right,
        work_bottom=work_bottom,
        taskbar_left=max(0, tb_left),
        taskbar_top=max(0, tb_top),
        taskbar_right=min(screen_w, tb_right),
        taskbar_bottom=min(screen_h, tb_bottom),
        taskbar_visible=True if revealed or tray_on_screen else False,
        taskbar_auto_hidden=taskbar_auto_hidden,
        live_tray_rect=live_tray,
        taskbar_icon_zones=icon_zones,
    )


# --- Top edges of open windows the cat can walk on -------------------------------------------
# Reads only rects, class names, styles and flags of other windows: never their titles or
# contents, and never moves, focuses or resizes them.
MIN_LEDGE_WINDOW_W = 120
MIN_LEDGE_SEGMENT_W = 60


def _cut(segs: list[tuple[int, int]], left: int, right: int) -> list[tuple[int, int]]:
    """``segs`` without the part between ``left`` and ``right``."""
    return [p for sl, sr in segs for p in ((sl, min(sr, left)), (max(sl, right), sr)) if p[1] > p[0]]


def _ledges_from_windows(
    windows: list[tuple[int, int, int, int, int]],
    work: tuple[int, int, int, int],
    band_h: int,
    behind: bool = False,
) -> tuple[tuple[int, int, int, int], ...]:
    """Walkable ``(left, right, top, hwnd)`` segments, sorted by top, from window rects in z-order.

    ``windows`` holds ``(left, top, right, bottom, hwnd)``, topmost first; hwnd 0 marks a window
    that only covers others. An edge loses every part a higher window covers, on the edge itself
    or in the ``band_h`` pixels above it where the cat stands; it is clipped to ``work``.
    ``behind``: the cat is drawn behind every window, so lower ones hide it in that band too.
    """
    wl, wt, wr, wb = work
    out: list[tuple[int, int, int, int]] = []
    for i, (l, t, r, _b, hwnd) in enumerate(windows):
        if not hwnd or r - l < MIN_LEDGE_WINDOW_W or t - band_h < wt or t >= wb:
            continue  # the cat must fit between the edge and the top of the work area
        segs = [(max(l, wl), min(r, wr))]
        for ol, ot, or_, ob, _ in windows[:i]:
            if ot <= t and ob > t - band_h:
                segs = _cut(segs, ol, or_)
        for ol, ot, or_, ob, _ in windows[i + 1 :] if behind else ():
            if ot < t and ob > t - band_h:
                segs = _cut(segs, ol, or_)
        out += [(sl, sr, t, hwnd) for sl, sr in segs if sr - sl >= MIN_LEDGE_SEGMENT_W]
    return tuple(sorted(out, key=lambda s: (s[2], s[0])))


def get_window_ledges(metrics: ScreenMetrics, band_h: int, behind: bool = False) -> tuple[tuple[int, int, int, int], ...]:
    """Top edges of open app windows: ``(left, right, top, hwnd)`` in app pixels, sorted by top.

    Ignores this app's windows, hidden/minimized/cloaked ones, click-through overlays and the
    shell. Only real app windows give edges (not tool windows, owned popups or maximized ones),
    but every visible window hides the edges below it, and all of them hide a cat ``behind`` them.
    """
    if _dwmapi is None:
        return ()
    hwnds: list[int] = []

    def collect(hwnd: int, _lparam: int) -> bool:
        hwnds.append(hwnd)
        return True

    _user32.EnumWindows(_WNDENUMPROC(collect), 0)  # z-order, topmost first
    scale = _display_scale()  # DWM frame bounds are real pixels; the app works in app pixels
    pid, rect = wintypes.DWORD(), wintypes.RECT()
    windows: list[tuple[int, int, int, int, int]] = []
    for h in hwnds:
        if not _user32.IsWindowVisible(h) or _user32.IsIconic(h) or _is_window_cloaked(h):
            continue
        ex = _user32.GetWindowLongW(h, GWL_EXSTYLE)
        _user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if ex & WS_EX_TRANSPARENT or pid.value == _OWN_PID or _get_window_class(h) in _SHELL_IGNORE_CLASSES:
            continue
        # The visible frame, without the invisible resize borders GetWindowRect includes.
        if _dwmapi.DwmGetWindowAttribute(h, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)):
            continue
        style = _user32.GetWindowLongW(h, GWL_STYLE)
        app = not ex & (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) and (
            (style & WS_CAPTION) == WS_CAPTION or not _user32.GetWindow(h, GW_OWNER)
        )
        walkable = app and not _user32.IsZoomed(h)
        frame = (round(v * scale) for v in (rect.left, rect.top, rect.right, rect.bottom))
        windows.append((*frame, h if walkable else 0))
    work = (metrics.work_left, metrics.work_top, metrics.work_right, metrics.work_bottom)
    return _ledges_from_windows(windows, work, band_h, behind)
