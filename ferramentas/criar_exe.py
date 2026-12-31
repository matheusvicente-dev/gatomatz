"""Build GatoMatz.exe, a single file that runs without Python, in the project folder.

    pip install pillow pyinstaller
    python ferramentas/criar_exe.py
"""

from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "programa"))

from updates import APP_VERSION


def _check_version_tag() -> None:
    """Block building a new release .exe if APP_VERSION still matches an older published tag."""
    if "--allow-existing-tag" in sys.argv[1:]:
        return
    tag = f"v{APP_VERSION}"
    try:
        tagged = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if tagged.returncode != 0:
            return
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return
    if tagged.stdout.strip() != head.stdout.strip() or dirty.stdout.strip():
        raise SystemExit(
            f"Erro: a tag {tag} já existe para outra versão. "
            f"Atualize APP_VERSION em programa/updates.py antes de gerar o novo GatoMatz.exe."
        )


def build() -> None:
    _check_version_tag()
    import PyInstaller.__main__

    print(f"Gerando GatoMatz.exe v{APP_VERSION}...")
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
                *(f"--exclude-module={m}" for m in ("PIL._avif", "_ssl", "_hashlib", "numpy")),  # big and never used
                "--copy-metadata=pillow",  # its licence, and Python's, must travel with the .exe
                f"--add-data={Path(sys.base_prefix, 'LICENSE.txt')}:licencas/python",
                f"--distpath={ROOT}",
                f"--workpath={tmp}",
                f"--specpath={tmp}",
            ]
        )
    print(f"Pronto: {ROOT / 'GatoMatz.exe'} (v{APP_VERSION}). Publique com a tag v{APP_VERSION}.")


if __name__ == "__main__":
    build()
