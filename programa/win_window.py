"""Win32 window style, non-activating movement, and Z-order controller."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import tkinter as tk
from typing import Any

from PIL import Image

from win_screen import (
    is_desktop_foreground,
)

GA_ROOT = 2
GW_HWNDNEXT, GW_HWNDPREV = 2, 3
GWL_EXSTYLE = -20

WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_APPWINDOW = 0x00040000
WS_EX_NOACTIVATE = 0x08000000

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0
BI_RGB = 0

HWND_TOP = 0
HWND_BOTTOM = 1
HWND_TOPMOST = -1
HWND_NOTOPMOST = -2

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_NOOWNERZORDER = 0x0200

DWMWA_CLOAKED = 14
WDA_NONE = 0x00000000


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

_SHELL_BOTTOM_IGNORE = frozenset(
    {
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "tooltips_class32",
        "IME",
        "MSCTFIME UI",
    }
)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetAncestor.restype = wintypes.HWND
_user32.SetWindowPos.argtypes = [
    wintypes.HWND,
    ctypes.c_ssize_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]
_user32.SetWindowPos.restype = wintypes.BOOL
_user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetWindow.restype = wintypes.HWND
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.GetWindowRect.restype = wintypes.BOOL
_user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
_user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.GetDC.argtypes = [wintypes.HWND]
_user32.GetDC.restype = wintypes.HDC
_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_user32.ReleaseDC.restype = ctypes.c_int
_user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND,
    wintypes.HDC,
    ctypes.POINTER(_POINT),
    ctypes.POINTER(_SIZE),
    wintypes.HDC,
    ctypes.POINTER(_POINT),
    wintypes.COLORREF,
    ctypes.POINTER(_BLENDFUNCTION),
    wintypes.DWORD,
]
_user32.UpdateLayeredWindow.restype = wintypes.BOOL

_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi32.CreateCompatibleDC.restype = wintypes.HDC
_gdi32.DeleteDC.argtypes = [wintypes.HDC]
_gdi32.DeleteDC.restype = wintypes.BOOL
_gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC,
    ctypes.POINTER(_BITMAPINFO),
    wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wintypes.HANDLE,
    wintypes.DWORD,
]
_gdi32.CreateDIBSection.restype = wintypes.HBITMAP
_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi32.SelectObject.restype = wintypes.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_gdi32.DeleteObject.restype = wintypes.BOOL

_LONG_PTR = ctypes.c_ssize_t

try:
    _get_window_long_ptr = _user32.GetWindowLongPtrW
    _set_window_long_ptr = _user32.SetWindowLongPtrW
except AttributeError:  # pragma: no cover - 32-bit Windows fallback
    _get_window_long_ptr = _user32.GetWindowLongW
    _set_window_long_ptr = _user32.SetWindowLongW

_get_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int]
_get_window_long_ptr.restype = _LONG_PTR
_set_window_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int, _LONG_PTR]
_set_window_long_ptr.restype = _LONG_PTR

try:
    _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
    _dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
except OSError:  # pragma: no cover
    _dwmapi = None


def _is_cloaked(hwnd: int) -> bool:
    """Return True if DWM marks ``hwnd`` as cloaked."""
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


def _hwnd_arg(value: int) -> int:
    """Pass pseudo-HWND constants (0, 1, -1, -2) safely as pointer-sized signed ints."""
    return int(value)


class WindowController:
    """Controls Win32 styles, flicker-free movement, and layered Z-order for a Tk root."""

    def __init__(self, root: Any) -> None:
        wid = int(root.winfo_id())
        ancestor = _user32.GetAncestor(wintypes.HWND(wid), GA_ROOT)
        self.hwnd: int = int(ancestor) if ancestor else wid
        self._last_pos: tuple[int, int] | None = None
        self._last_size: tuple[int, int] | None = None
        self._z_mode: str | None = None
        self._dib_size: tuple[int, int] | None = None
        self._mem_dc: int = 0
        self._hbmp: int = 0
        self._old_bmp: int = 0
        self._bits_ptr: ctypes.c_void_p = ctypes.c_void_p()

    def get_exstyle(self) -> int:
        """Return current ``GWL_EXSTYLE`` bitmask for ``self.hwnd``."""
        return int(_get_window_long_ptr(wintypes.HWND(self.hwnd), GWL_EXSTYLE))

    def is_topmost(self) -> bool:
        """Return True if ``WS_EX_TOPMOST`` is currently set on ``self.hwnd``."""
        return bool(self.get_exstyle() & WS_EX_TOPMOST)

    def has_no_activate(self) -> bool:
        """Return True if ``WS_EX_NOACTIVATE`` is currently set on ``self.hwnd``."""
        return bool(self.get_exstyle() & WS_EX_NOACTIVATE)

    def is_layered(self) -> bool:
        """Return True if ``WS_EX_LAYERED`` is currently set on ``self.hwnd``."""
        return bool(self.get_exstyle() & WS_EX_LAYERED)

    def get_display_affinity(self) -> int:
        """Return the Win32 display affinity bitmask for ``self.hwnd`` (``0`` = ``WDA_NONE``)."""
        affinity = wintypes.DWORD(0)
        try:
            _user32.GetWindowDisplayAffinity(wintypes.HWND(self.hwnd), ctypes.byref(affinity))
        except Exception:
            return 0
        return int(affinity.value)

    def apply_no_activate_styles(self, layered: bool = True) -> None:
        """Apply ``WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`` (+ ``WS_EX_LAYERED``) and capture affinity."""
        exstyle = self.get_exstyle()
        add_bits = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | (WS_EX_LAYERED if layered else 0)
        new_exstyle = (exstyle | add_bits) & ~(
            WS_EX_APPWINDOW | WS_EX_TOPMOST
        )
        _set_window_long_ptr(wintypes.HWND(self.hwnd), GWL_EXSTYLE, new_exstyle)
        _user32.SetWindowPos(
            wintypes.HWND(self.hwnd),
            _hwnd_arg(0),
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER,
        )
        try:
            _user32.SetWindowDisplayAffinity(wintypes.HWND(self.hwnd), WDA_NONE)
        except Exception:
            pass

    def _ensure_dib(self, w: int, h: int) -> bool:
        if self._dib_size == (w, h) and self._mem_dc and self._hbmp and self._bits_ptr.value:
            return True
        self._release_dib()
        screen_dc = _user32.GetDC(0)
        mem_dc = _gdi32.CreateCompatibleDC(screen_dc)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # Top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        bits_ptr = ctypes.c_void_p()
        hbmp = _gdi32.CreateDIBSection(
            screen_dc,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        _user32.ReleaseDC(0, screen_dc)
        if not mem_dc or not hbmp or not bits_ptr.value:
            if hbmp:
                _gdi32.DeleteObject(hbmp)
            if mem_dc:
                _gdi32.DeleteDC(mem_dc)
            return False
        old_bmp = _gdi32.SelectObject(mem_dc, hbmp)
        self._mem_dc = int(mem_dc)
        self._hbmp = int(hbmp)
        self._old_bmp = int(old_bmp) if old_bmp else 0
        self._bits_ptr = bits_ptr
        self._dib_size = (w, h)
        return True

    def _release_dib(self) -> None:
        if self._mem_dc and self._old_bmp:
            _gdi32.SelectObject(self._mem_dc, self._old_bmp)
            self._old_bmp = 0
        if self._hbmp:
            _gdi32.DeleteObject(self._hbmp)
            self._hbmp = 0
        if self._mem_dc:
            _gdi32.DeleteDC(self._mem_dc)
            self._mem_dc = 0
        self._bits_ptr = ctypes.c_void_p()
        self._dib_size = None

    def cleanup(self) -> None:
        """Release cached GDI DC and DIB handles cleanly."""
        self._release_dib()

    def update_layered_frame(self, rgba_img: Image.Image, x: int, y: int) -> bool:
        """Upload a 32-bit RGBA PIL image atomically via Win32 ``UpdateLayeredWindow``.

        Uses premultiplied BGRA pixels and ``ULW_ALPHA`` with zero focus steal.
        """
        if not self.is_layered():
            self.apply_no_activate_styles(layered=True)
        if rgba_img.mode != "RGBA":
            rgba_img = rgba_img.convert("RGBA")
        w, h = rgba_img.size
        if w <= 0 or h <= 0 or not self._ensure_dib(w, h):
            return False

        bgra_bytes = rgba_img.convert("RGBa").tobytes("raw", "BGRa")  # premultiplied
        ctypes.memmove(self._bits_ptr.value, bgra_bytes, len(bgra_bytes))

        ix = int(x)
        iy = int(y)
        pt_dst = _POINT(ix, iy)
        sz = _SIZE(w, h)
        pt_src = _POINT(0, 0)
        blend = _BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)

        screen_dc = _user32.GetDC(0)
        ok = bool(
            _user32.UpdateLayeredWindow(
                wintypes.HWND(self.hwnd),
                screen_dc,
                ctypes.byref(pt_dst),
                ctypes.byref(sz),
                wintypes.HDC(self._mem_dc),
                ctypes.byref(pt_src),
                0,
                ctypes.byref(blend),
                ULW_ALPHA,
            )
        )
        _user32.ReleaseDC(0, screen_dc)
        self._last_pos = (ix, iy)
        self._last_size = (w, h)
        return ok

    def move_no_activate(
        self,
        x: int,
        y: int,
        w: int | None = None,
        h: int | None = None,
    ) -> bool:
        """Move (and optionally resize) ``self.hwnd`` without activating or stealing focus.

        Calls ``SetWindowPos`` only when position or explicit size actually changed.
        Returns True when ``SetWindowPos`` was invoked, False when skipped as unchanged.
        """
        ix = int(x)
        iy = int(y)
        iw = None if w is None else max(1, int(w))
        ih = None if h is None else max(1, int(h))

        pos_same = self._last_pos == (ix, iy)
        if iw is None or ih is None:
            if pos_same:
                return False
            flags = SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_NOSIZE
            arg_w = 0
            arg_h = 0
        else:
            size_same = self._last_size == (iw, ih)
            if pos_same and size_same:
                return False
            flags = SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER
            arg_w = iw
            arg_h = ih

        _user32.SetWindowPos(
            wintypes.HWND(self.hwnd),
            _hwnd_arg(0),
            ix,
            iy,
            arg_w,
            arg_h,
            flags,
        )
        self._last_pos = (ix, iy)
        if iw is not None and ih is not None:
            self._last_size = (iw, ih)
        return True

    def _drifted_above_non_shell_window(self) -> bool:
        """Return True if any visible, non-shell app window sits below ``self.hwnd``."""
        cur = _user32.GetWindow(wintypes.HWND(self.hwnd), GW_HWNDNEXT)
        steps = 0
        buf = ctypes.create_unicode_buffer(256)
        rc = wintypes.RECT()
        while cur and steps < 128:
            steps += 1
            if _user32.IsWindowVisible(cur) and not _user32.IsIconic(cur):
                length = _user32.GetClassNameW(cur, buf, len(buf))
                cls = buf.value if length > 0 else ""
                if cls not in _SHELL_BOTTOM_IGNORE and not _is_cloaked(int(cur)):
                    if _user32.GetWindowRect(cur, ctypes.byref(rc)):
                        if rc.right > rc.left and rc.bottom > rc.top:
                            return True
            cur = _user32.GetWindow(cur, GW_HWNDNEXT)
        return False

    def sync_z_order(
        self,
        summoned: bool,
        menu_open: bool = False,
    ) -> str:
        """Synchronize the pet's Win32 Z-order layer cleanly without flicker.

        Returns one of ``"summoned_topmost"``, ``"desktop_top"``, or
        ``"desktop_bottom"``.
        """
        if menu_open:
            return self._z_mode or "desktop_bottom"

        if summoned:
            target_mode = "summoned_topmost"
        elif is_desktop_foreground():
            target_mode = "desktop_top"
        else:
            target_mode = "desktop_bottom"

        flags = SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER
        mode_changed = target_mode != self._z_mode
        currently_topmost = self.is_topmost()

        if target_mode == "summoned_topmost":
            if mode_changed or not currently_topmost:
                _user32.SetWindowPos(
                    wintypes.HWND(self.hwnd),
                    _hwnd_arg(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    flags,
                )
        elif target_mode == "desktop_top":
            if mode_changed or currently_topmost:
                if currently_topmost:
                    _user32.SetWindowPos(
                        wintypes.HWND(self.hwnd),
                        _hwnd_arg(HWND_NOTOPMOST),
                        0,
                        0,
                        0,
                        0,
                        flags,
                    )
                _user32.SetWindowPos(
                    wintypes.HWND(self.hwnd),
                    _hwnd_arg(HWND_TOP),
                    0,
                    0,
                    0,
                    0,
                    flags,
                )
        else:
            if (
                mode_changed
                or currently_topmost
                or self._drifted_above_non_shell_window()
            ):
                if currently_topmost:
                    _user32.SetWindowPos(
                        wintypes.HWND(self.hwnd),
                        _hwnd_arg(HWND_NOTOPMOST),
                        0,
                        0,
                        0,
                        0,
                        flags,
                    )
                _user32.SetWindowPos(
                    wintypes.HWND(self.hwnd),
                    _hwnd_arg(HWND_BOTTOM),
                    0,
                    0,
                    0,
                    0,
                    flags,
                )

        self._z_mode = target_mode
        return target_mode


class OverlayWindow:
    """Small transparent window beside the cat's: the bowl, the ball or the laser dot. It never takes the focus."""

    def __init__(self, root: tk.Misc, click_through: bool = False) -> None:
        self.win = tk.Toplevel(root, bd=0, highlightthickness=0)
        self.win.overrideredirect(True)
        self.win.geometry("1x1+0+0")
        self.win.update_idletasks()
        self._ctrl = WindowController(self.win)
        self._ctrl.apply_no_activate_styles(layered=True)
        if click_through:
            _set_window_long_ptr(
                wintypes.HWND(self._ctrl.hwnd), GWL_EXSTYLE, self._ctrl.get_exstyle() | WS_EX_TRANSPARENT
            )
        self._key: Any = None

    def draw(self, image: Image.Image, x: int, y: int, key: Any) -> None:
        """Show ``image`` with its top-left corner at (x, y); ``key`` tells whether it is the one already there."""
        if key != self._key:
            self._key = key
            self._ctrl.update_layered_frame(image, x, y)
        else:
            self._ctrl.move_no_activate(x, y)

    def hide(self) -> None:
        if self._key is not None:
            self._key = None
            self._ctrl.update_layered_frame(Image.new("RGBA", (1, 1)), 0, 0)

    def stack_above(self, other: WindowController) -> None:
        """Right in front of the cat, on whatever layer it is."""
        hwnd, flags = wintypes.HWND(self._ctrl.hwnd), SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER
        if self._ctrl.is_topmost() != other.is_topmost():
            _user32.SetWindowPos(hwnd, _hwnd_arg(HWND_TOPMOST if other.is_topmost() else HWND_NOTOPMOST), 0, 0, 0, 0, flags)
        front = _user32.GetWindow(wintypes.HWND(other.hwnd), GW_HWNDPREV)
        if front != self._ctrl.hwnd:
            _user32.SetWindowPos(hwnd, front or _hwnd_arg(HWND_TOP), 0, 0, 0, 0, flags)

    def keep_on_top(self) -> None:
        if not self._ctrl.is_topmost():
            flags = SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER
            _user32.SetWindowPos(wintypes.HWND(self._ctrl.hwnd), _hwnd_arg(HWND_TOPMOST), 0, 0, 0, 0, flags)

    def close(self) -> None:
        self._ctrl.cleanup()
