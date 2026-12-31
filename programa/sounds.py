"""The cat's voice. It only answers the user: nothing here plays because of something the cat decided to do."""

from __future__ import annotations

from pathlib import Path
import queue
import random
import sys
import threading
import winsound

SOUNDS_DIR: Path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "sons"
MEOWS = ("miau1", "miau2", "miau3")
LOOPS = {"hover_purr": "ronronar", "click_belly_roll": "ronronar", "eat": "comer"}  # for as long as the pose lasts


class Sounds:
    """Plays one sound at a time, from a thread of its own: opening the audio device may take a while."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._pose: str | None = None
        self._loop = False
        self._queue: queue.Queue[tuple[str | None, int]] = queue.Queue()
        threading.Thread(target=self._play, daemon=True).start()

    def follow(self, pose: str | None) -> None:
        """``pose``: the one the cat is answering the user with, or None."""
        if not self.enabled:
            pose = None
        if pose == self._pose:
            return
        self._pose = pose
        if pose == "click_meow":
            self._loop = False
            self._queue.put((random.choice(MEOWS), 0))
        elif pose in LOOPS:
            self._loop = True
            self._queue.put((LOOPS[pose], winsound.SND_LOOP))
        elif self._loop:
            self.stop()

    def once(self, name: str) -> None:
        if self.enabled and not self._loop:
            self._queue.put((name, 0))

    def stop(self) -> None:
        self._loop = False
        self._queue.put((None, 0))

    def _play(self) -> None:
        while True:
            name, flags = self._queue.get()
            try:
                if name is None:
                    winsound.PlaySound(None, 0)
                else:
                    path = str(SOUNDS_DIR / f"{name}.wav")
                    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT | flags)
            except RuntimeError:
                pass  # no sound card, or it is taken
