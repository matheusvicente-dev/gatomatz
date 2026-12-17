"""Create the GatoMatz shortcuts (.lnk) in the Start Menu, on the Desktop and in the Windows Startup folder."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys

from sprites import TRAY_ICON_PATH

SHORTCUT_NAME = "GatoMatz.lnk"
PROJECT_DIR = Path(__file__).resolve().parent.parent
# Full path: by name alone, Windows would first run a "powershell.exe" sitting next to GatoMatz.exe.
POWERSHELL = Path(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe")

_shell32 = ctypes.OleDLL("shell32")  # raises OSError when a folder cannot be resolved


def _special_folder(csidl: int) -> Path:
    buf = ctypes.create_unicode_buffer(260)
    _shell32.SHGetFolderPathW(None, csidl, None, 0, buf)
    return Path(buf.value)


def start_menu_dir() -> Path:
    return _special_folder(0x02)  # CSIDL_PROGRAMS


def startup_dir() -> Path:
    return _special_folder(0x07)  # CSIDL_STARTUP


def desktop_dir() -> Path:
    """The real Desktop, also when OneDrive has moved it."""
    return _special_folder(0x10)  # CSIDL_DESKTOPDIRECTORY


def is_startup_enabled() -> bool:
    return (startup_dir() / SHORTCUT_NAME).is_file()


def _launch_target() -> tuple[Path, str, Path]:
    """(program, arguments, icon) of a shortcut: GatoMatz.exe when there is one, else Python running main.py."""
    exe = Path(sys.executable) if getattr(sys, "frozen", False) else PROJECT_DIR / "GatoMatz.exe"
    if exe.is_file():
        return exe, "", exe
    pythonw = Path(sys.executable).with_name("pythonw.exe")  # no console window
    python = pythonw if pythonw.is_file() else Path(sys.executable)
    return python, f'"{PROJECT_DIR / "programa" / "main.py"}"', TRAY_ICON_PATH


def _ps_quote(value: object) -> str:
    """PowerShell single-quoted string literal (PowerShell takes curly quotes for quotes too)."""
    return "'" + re.sub("(['\u2018-\u201b])", r"\1\1", str(value)) + "'"


def create_shortcut(lnk_path: Path) -> Path:
    """Create a .lnk through the WScript.Shell COM object."""
    target, arguments, icon = _launch_target()
    script = "; ".join(
        (
            "$ErrorActionPreference = 'Stop'",
            f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({_ps_quote(lnk_path)})",
            f"$s.TargetPath = {_ps_quote(target)}",
            f"$s.Arguments = {_ps_quote(arguments)}",
            f"$s.WorkingDirectory = {_ps_quote(target.parent)}",
            f"$s.IconLocation = {_ps_quote(f'{icon},0')}",
            "$s.Description = 'GatoMatz'",
            "$s.Save()",
        )
    )
    subprocess.run(
        [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return lnk_path


def set_startup_enabled(enabled: bool) -> None:
    """Turn the automatic start with Windows on or off."""
    lnk = startup_dir() / SHORTCUT_NAME
    if enabled:
        create_shortcut(lnk)
    else:
        lnk.unlink(missing_ok=True)


if __name__ == "__main__":
    for folder in (start_menu_dir(), desktop_dir(), startup_dir()):
        print("Atalho criado:", create_shortcut(folder / SHORTCUT_NAME))
