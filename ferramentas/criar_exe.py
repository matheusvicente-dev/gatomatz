"""Build GatoMatz.exe, a single file that runs without Python, in the project folder.

    pip install pillow pyinstaller
    python ferramentas/criar_exe.py
"""

from pathlib import Path
import sys
import tempfile

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent

with tempfile.TemporaryDirectory() as tmp:
    PyInstaller.__main__.run(
        [
            str(ROOT / "programa" / "main.py"),
            "--name=GatoMatz",
            "--onefile",
            "--windowed",
            f"--icon={ROOT / 'imagens' / 'icone' / 'gato.ico'}",
            f"--add-data={ROOT / 'imagens'}:imagens",
            f"--add-data={ROOT / 'sons'}:sons",
            *(f"--exclude-module={m}" for m in ("PIL._avif", "_ssl", "_hashlib")),  # big and never used
            "--copy-metadata=pillow",  # its licence, and Python's, must travel with the .exe
            f"--add-data={Path(sys.base_prefix, 'LICENSE.txt')}:licencas/python",
            f"--distpath={ROOT}",
            f"--workpath={tmp}",
            f"--specpath={tmp}",
        ]
    )
