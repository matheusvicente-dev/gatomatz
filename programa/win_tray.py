"""Pure-ctypes Windows System Tray icon and native popup menu."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
import threading
from typing import Any, Callable

from sprites import DEFAULT_FPS, FPS_OPTIONS
from updates import APP_VERSION

WM_NULL = 0x0000
WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_LBUTTONUP = 0x0202
WM_RBUTTONUP = 0x0205
WM_APP = 0x8000
WM_TRAYICON = WM_APP + 1
WM_CALL_CAT = WM_APP + 2
TRAY_WINDOW_TITLE = "GatoMatzTrayWindow"
ERROR_ALREADY_EXISTS = 183

WS_OVERLAPPED = 0x00000000

IMAGE_ICON = 1
LR_LOADFROMFILE = 0x00000010
LR_DEFAULTSIZE = 0x00000040
IDI_APPLICATION = 32512

NIM_ADD = 0x00000000
NIM_MODIFY = 0x00000001
NIM_DELETE = 0x00000002

NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004

MF_STRING = 0x00000000
MF_UNCHECKED = 0x00000000
MF_CHECKED = 0x00000008
MF_POPUP = 0x00000010
MF_SEPARATOR = 0x00000800

TPM_RIGHTBUTTON = 0x0002
TPM_NONOTIFY = 0x0080
TPM_RETURNCMD = 0x0100

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT,
    wintypes.HWND,
    wintypes.UINT,
    WPARAM,
    LPARAM,
)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeoutOrVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16),
        ("hBalloonIcon", wintypes.HICON),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE
_kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
_kernel32.CreateMutexW.restype = wintypes.HANDLE

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
_user32.RegisterClassExW.restype = wintypes.ATOM
_user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
_user32.UnregisterClassW.restype = wintypes.BOOL
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    wintypes.LPVOID,
]
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
_user32.FindWindowW.restype = wintypes.HWND
_user32.DestroyWindow.argtypes = [wintypes.HWND]
_user32.DestroyWindow.restype = wintypes.BOOL
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
_user32.DefWindowProcW.restype = LRESULT
_user32.GetMessageW.argtypes = [
    ctypes.POINTER(wintypes.MSG),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
]
_user32.GetMessageW.restype = wintypes.BOOL
_user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.TranslateMessage.restype = wintypes.BOOL
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
_user32.DispatchMessageW.restype = LRESULT
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
_user32.PostMessageW.restype = wintypes.BOOL
_user32.PostQuitMessage.argtypes = [ctypes.c_int]
_user32.PostQuitMessage.restype = None
_user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
_user32.RegisterWindowMessageW.restype = wintypes.UINT
_user32.LoadImageW.argtypes = [
    wintypes.HINSTANCE,
    wintypes.LPCWSTR,
    wintypes.UINT,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]
_user32.LoadImageW.restype = wintypes.HANDLE
_user32.LoadIconW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR]
_user32.LoadIconW.restype = wintypes.HICON
_user32.DestroyIcon.argtypes = [wintypes.HICON]
_user32.DestroyIcon.restype = wintypes.BOOL
_user32.CreatePopupMenu.argtypes = []
_user32.CreatePopupMenu.restype = wintypes.HMENU
_user32.DestroyMenu.argtypes = [wintypes.HMENU]
_user32.DestroyMenu.restype = wintypes.BOOL
_user32.AppendMenuW.argtypes = [
    wintypes.HMENU,
    wintypes.UINT,
    ctypes.c_size_t,
    wintypes.LPCWSTR,
]
_user32.AppendMenuW.restype = wintypes.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.TrackPopupMenu.argtypes = [
    wintypes.HMENU,
    wintypes.UINT,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    ctypes.POINTER(wintypes.RECT),
]
_user32.TrackPopupMenu.restype = wintypes.BOOL

_shell32 = ctypes.WinDLL("shell32", use_last_error=True)
_shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
_shell32.Shell_NotifyIconW.restype = wintypes.BOOL


def claim_single_instance() -> bool:
    """False when a cat is already running; that one is called to the front instead of opening another."""
    _kernel32.CreateMutexW(None, False, "GatoMatz")  # Windows frees it when this process ends
    if ctypes.get_last_error() != ERROR_ALREADY_EXISTS:
        return True
    hwnd = _user32.FindWindowW(None, TRAY_WINDOW_TITLE)
    if hwnd:
        _user32.PostMessageW(hwnd, WM_CALL_CAT, 0, 0)
    return False


@dataclass
class TrayState:
    """Snapshot of application state reflected in the system tray menu."""

    summoned: bool = False
    stationary: bool = False
    mode: str = "roam_all"
    size_name: str = "medium"
    auto_size: bool = True
    show_bubbles: bool = True
    follow_typing: bool = True
    startup_enabled: bool = True
    fps: int = DEFAULT_FPS
    sounds: bool = True
    break_reminder: bool = True
    laser: bool = False
    name: str = "Matz"
    check_updates: bool = True
    available_update: str | None = None


class SystemTrayIcon:
    """Pure-ctypes Win32 notification-area icon running on a background daemon thread."""

    def __init__(
        self,
        icon_path: str,
        tooltip: str,
        on_action: Callable[[str, Any], None],
        get_state: Callable[[], TrayState],
    ) -> None:
        self.icon_path = icon_path
        self.tooltip = tooltip[:127]
        self._on_action = on_action
        self._get_state = get_state

        self._thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._started_ok = False
        self._lock = threading.Lock()

        self._hwnd: int = 0
        self._hicon: int = 0
        self._owns_icon = False
        self._class_name = f"GatoMatzTray_{id(self)}"
        self._hinstance = _kernel32.GetModuleHandleW(None)
        self._taskbar_created_msg = _user32.RegisterWindowMessageW("TaskbarCreated")
        self._wndproc_ref: WNDPROC | None = None

    def _load_icon(self) -> tuple[int, bool]:
        """Load the ``.ico`` file via ``LoadImageW`` or fall back to ``IDI_APPLICATION``."""
        if self.icon_path and os.path.isfile(self.icon_path):
            handle = _user32.LoadImageW(
                None,
                self.icon_path,
                IMAGE_ICON,
                0,
                0,
                LR_LOADFROMFILE | LR_DEFAULTSIZE,
            )
            if handle:
                return int(handle), True
        fallback = _user32.LoadIconW(
            None,
            ctypes.cast(ctypes.c_void_p(IDI_APPLICATION), wintypes.LPCWSTR),
        )
        return (int(fallback) if fallback else 0), False

    def _make_nid(self, hwnd: int, flags: int) -> _NOTIFYICONDATAW:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = wintypes.HWND(hwnd)
        nid.uID = 1
        nid.uFlags = flags
        nid.uCallbackMessage = WM_TRAYICON
        nid.hIcon = wintypes.HICON(self._hicon)
        nid.szTip = self.tooltip
        return nid

    def _add_icon(self, hwnd: int) -> bool:
        nid = self._make_nid(hwnd, NIF_MESSAGE | NIF_ICON | NIF_TIP)
        return bool(_shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)))

    def set_tooltip(self, text: str) -> None:
        self.tooltip = text[:127]
        if self._hwnd:
            _shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(self._make_nid(self._hwnd, NIF_TIP)))

    def _delete_icon(self, hwnd: int) -> None:
        if not hwnd:
            return
        nid = self._make_nid(hwnd, 0)
        _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))

    def _safe_get_state(self) -> TrayState:
        try:
            state = self._get_state()
            if isinstance(state, TrayState):
                return state
        except Exception:
            pass
        return TrayState()

    def _dispatch_action(self, action: str, value: Any) -> None:
        try:
            self._on_action(action, value)
        except Exception:
            pass

    def _show_context_menu(self, hwnd: int) -> None:
        state = self._safe_get_state()
        menu = _user32.CreatePopupMenu()
        if not menu:
            return

        mode_menu = _user32.CreatePopupMenu()
        size_menu = _user32.CreatePopupMenu()
        fps_menu = _user32.CreatePopupMenu()
        actions: dict[int, tuple[str, Any]] = {}

        try:
            summon_label = (
                "Voltar para Área de Trabalho"
                if state.summoned
                else "Chamar gatinho para frente"
            )
            summon_flags = MF_STRING | (MF_CHECKED if state.summoned else MF_UNCHECKED)
            actions[1001] = ("summon", not state.summoned)
            _user32.AppendMenuW(menu, summon_flags, 1001, summon_label)

            stat_flags = MF_STRING | (MF_CHECKED if state.stationary else MF_UNCHECKED)
            actions[1002] = ("toggle_stationary", None)
            _user32.AppendMenuW(menu, stat_flags, 1002, "Ficar Parado")

            for item_id, action, label, checked in (
                (1040, "give_food", "Dar comida", False),
                (1041, "throw_ball", "Jogar a bolinha", False),
                (1042, "toggle_laser", "Laser", state.laser),
            ):
                actions[item_id] = (action, None)
                _user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if checked else MF_UNCHECKED), item_id, label)

            if mode_menu:
                actions[1003] = ("set_mode", "roam_all")
                _user32.AppendMenuW(
                    mode_menu,
                    MF_STRING
                    | (MF_CHECKED if state.mode == "roam_all" else MF_UNCHECKED),
                    1003,
                    "Tela toda (Área de Trabalho)",
                )
                actions[1004] = ("set_mode", "taskbar_only")
                _user32.AppendMenuW(
                    mode_menu,
                    MF_STRING
                    | (MF_CHECKED if state.mode == "taskbar_only" else MF_UNCHECKED),
                    1004,
                    "Só no chão da tela",
                )
                _user32.AppendMenuW(
                    menu,
                    MF_POPUP,
                    ctypes.cast(mode_menu, ctypes.c_void_p).value or 0,
                    "Modo de movimento",
                )

            if size_menu:
                actions[1005] = ("set_size", "auto")
                _user32.AppendMenuW(
                    size_menu,
                    MF_STRING
                    | (MF_CHECKED if state.auto_size else MF_UNCHECKED),
                    1005,
                    "Automático (Grande no Desktop)",
                )
                actions[1006] = ("set_size", "small")
                _user32.AppendMenuW(
                    size_menu,
                    MF_STRING
                    | (
                        MF_CHECKED
                        if (not state.auto_size and state.size_name == "small")
                        else MF_UNCHECKED
                    ),
                    1006,
                    "Pequeno",
                )
                actions[1007] = ("set_size", "medium")
                _user32.AppendMenuW(
                    size_menu,
                    MF_STRING
                    | (
                        MF_CHECKED
                        if (not state.auto_size and state.size_name == "medium")
                        else MF_UNCHECKED
                    ),
                    1007,
                    "Médio (Padrão)",
                )
                actions[1008] = ("set_size", "large")
                _user32.AppendMenuW(
                    size_menu,
                    MF_STRING
                    | (
                        MF_CHECKED
                        if (not state.auto_size and state.size_name == "large")
                        else MF_UNCHECKED
                    ),
                    1008,
                    "Grande",
                )
                _user32.AppendMenuW(
                    menu,
                    MF_POPUP,
                    ctypes.cast(size_menu, ctypes.c_void_p).value or 0,
                    "Tamanho",
                )

            if fps_menu:
                for item_id, fps in enumerate(FPS_OPTIONS, start=1012):
                    actions[item_id] = ("set_fps", fps)
                    _user32.AppendMenuW(
                        fps_menu,
                        MF_STRING
                        | (MF_CHECKED if state.fps == fps else MF_UNCHECKED),
                        item_id,
                        str(fps),
                    )
                _user32.AppendMenuW(
                    menu,
                    MF_POPUP,
                    ctypes.cast(fps_menu, ctypes.c_void_p).value or 0,
                    "Fluidez (FPS)",
                )

            bubbles_flags = MF_STRING | (
                MF_CHECKED if state.show_bubbles else MF_UNCHECKED
            )
            actions[1009] = ("toggle_bubbles", None)
            _user32.AppendMenuW(menu, bubbles_flags, 1009, "Mostrar falas (balões)")

            actions[1030] = ("toggle_typing", None)
            typing_flags = MF_STRING | (MF_CHECKED if state.follow_typing else MF_UNCHECKED)
            _user32.AppendMenuW(menu, typing_flags, 1030, "Companhia ao digitar")

            for item_id, action, label, checked in (
                (1043, "toggle_sounds", "Sons", state.sounds),
                (1044, "toggle_break_reminder", "Lembrete de pausa", state.break_reminder),
            ):
                actions[item_id] = (action, None)
                _user32.AppendMenuW(menu, MF_STRING | (MF_CHECKED if checked else MF_UNCHECKED), item_id, label)

            startup_flags = MF_STRING | (
                MF_CHECKED if state.startup_enabled else MF_UNCHECKED
            )
            actions[1010] = ("toggle_startup", None)
            _user32.AppendMenuW(menu, startup_flags, 1010, "Iniciar com o Windows")

            updates_flags = MF_STRING | (
                MF_CHECKED if state.check_updates else MF_UNCHECKED
            )
            actions[1046] = ("toggle_check_updates", None)
            _user32.AppendMenuW(menu, updates_flags, 1046, "Avisar atualizações")

            actions[1045] = ("edit_profile", None)
            _user32.AppendMenuW(menu, MF_STRING, 1045, "Nome e aniversário...")

            if state.available_update:
                actions[1047] = ("open_update", None)
                _user32.AppendMenuW(
                    menu,
                    MF_STRING,
                    1047,
                    f"Baixar atualização (v{state.available_update})",
                )
            else:
                actions[1047] = ("check_updates", None)
                _user32.AppendMenuW(
                    menu,
                    MF_STRING,
                    1047,
                    f"Verificar atualizações (v{APP_VERSION})",
                )

            _user32.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            actions[1011] = ("quit", None)
            _user32.AppendMenuW(menu, MF_STRING, 1011, f"Fechar {state.name}")

            pt = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            _user32.SetForegroundWindow(wintypes.HWND(hwnd))
            cmd = int(
                _user32.TrackPopupMenu(
                    menu,
                    TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY,
                    pt.x,
                    pt.y,
                    0,
                    wintypes.HWND(hwnd),
                    None,
                )
            )
            _user32.PostMessageW(wintypes.HWND(hwnd), WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(menu)

        if cmd in actions:
            action, value = actions[cmd]
            self._dispatch_action(action, value)

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        hwnd_int = int(hwnd) if hwnd else 0
        if msg == WM_TRAYICON:
            event = int(lparam) & 0xFFFF
            if event == WM_LBUTTONUP:
                self._dispatch_action("summon_toggle", None)
                return 0
            if event == WM_RBUTTONUP:
                self._show_context_menu(hwnd_int)
                return 0
        elif msg == WM_CALL_CAT:
            self._dispatch_action("summon", True)
            return 0
        elif self._taskbar_created_msg and msg == self._taskbar_created_msg:
            self._add_icon(hwnd_int)
            return 0
        elif msg == WM_CLOSE:
            self._delete_icon(hwnd_int)
            _user32.DestroyWindow(wintypes.HWND(hwnd_int))
            return 0
        elif msg == WM_DESTROY:
            self._delete_icon(hwnd_int)
            _user32.PostQuitMessage(0)
            return 0
        return _user32.DefWindowProcW(wintypes.HWND(hwnd_int), msg, wparam, lparam)

    def _run_loop(self) -> None:
        self._wndproc_ref = WNDPROC(self._wndproc)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = self._hinstance
        wc.lpszClassName = self._class_name

        atom = _user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._started_ok = False
            self._ready_event.set()
            return

        hwnd = _user32.CreateWindowExW(
            0,
            self._class_name,
            TRAY_WINDOW_TITLE,
            WS_OVERLAPPED,
            0,
            0,
            0,
            0,
            None,
            None,
            self._hinstance,
            None,
        )
        if not hwnd:
            _user32.UnregisterClassW(self._class_name, self._hinstance)
            self._started_ok = False
            self._ready_event.set()
            return

        with self._lock:
            self._hwnd = int(hwnd)
            self._hicon, self._owns_icon = self._load_icon()

        self._add_icon(self._hwnd)
        self._started_ok = True
        self._ready_event.set()

        msg = wintypes.MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))

        with self._lock:
            self._delete_icon(self._hwnd)
            self._hwnd = 0
            if self._owns_icon and self._hicon:
                _user32.DestroyIcon(wintypes.HICON(self._hicon))
            self._hicon = 0
            self._owns_icon = False
        _user32.UnregisterClassW(self._class_name, self._hinstance)

    def start(self) -> bool:
        """Start the tray message loop on a daemon thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._ready_event.clear()
            self._started_ok = False
            self._thread = threading.Thread(
                target=self._run_loop,
                name="GatoMatzTrayThread",
                daemon=True,
            )
            self._thread.start()

        self._ready_event.wait(timeout=3.0)
        return self._started_ok

    def stop(self) -> None:
        """Remove the tray icon, close the hidden window, and join the thread."""
        with self._lock:
            hwnd = self._hwnd
            thread = self._thread

        if hwnd:
            _user32.PostMessageW(wintypes.HWND(hwnd), WM_CLOSE, 0, 0)

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._lock:
            if self._hwnd:
                self._delete_icon(self._hwnd)
            self._thread = None
