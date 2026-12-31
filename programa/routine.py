"""What time of day, the calendar and the hours in front of the screen mean to the cat."""

from __future__ import annotations

from datetime import date, datetime

NIGHT_FROM, MORNING_FROM, MORNING_TO = 22, 5, 11  # hours
BREAK_AFTER_SEC = 50 * 60.0  # of use without a pause until the cat suggests one
BREAK_IDLE_SEC = 5 * 60.0  # hands off mouse and keyboard for this long is a pause
BREAK_TIPS = ("Hora de beber água!", "Que tal uma pausa?", "Vamos esticar as pernas?")


def parse_birthday(text: str) -> str | None:
    """'7/3' or '07/03' -> '07/03'; '' (no birthday) stays ''; None when it is not a day of the year."""
    text = text.strip()
    if not text:
        return ""
    try:
        return datetime.strptime(f"{text}/2000", "%d/%m/%Y").strftime("%d/%m")  # 2000 had a 29 February
    except ValueError:
        return None


def is_night(now: datetime) -> bool:
    return now.hour >= NIGHT_FROM or now.hour < MORNING_FROM


def special_day(day: date, birthday: str = "") -> str | None:
    """What the cat says on the user's birthday, Christmas and New Year's Day."""
    leap = day.year % 4 == 0 and (day.year % 100 != 0 or day.year % 400 == 0)
    if birthday and day.strftime("%d/%m") == ("28/02" if birthday == "29/02" and not leap else birthday):
        return "Feliz aniversário!"
    return {(25, 12): "Feliz Natal!", (1, 1): "Feliz Ano Novo!"}.get((day.day, day.month))


class Routine:
    """Decides when the cat has something to say on its own: each greeting once a day, and break reminders."""

    def __init__(self, greeted: list[str] | None = None) -> None:
        self.greeted = [str(g) for g in greeted or ()]  # "2027-01-01 dia": kept in the settings, so restarting does not repeat it
        self._in_use = 0.0
        self._tips = 0

    def due(self, now: datetime, elapsed: float, idle_sec: float, birthday: str, remind: bool) -> list[tuple[str, str]]:
        """``(kind, text)`` of what to say now; ``elapsed`` is the time since the last call."""
        today = now.date().isoformat()
        self.greeted = [g for g in self.greeted if g.startswith(today)]
        hellos = [("festa", special_day(now.date(), birthday))]
        if MORNING_FROM <= now.hour < MORNING_TO:
            hellos.append(("dia", "Bom dia!"))
        news = []
        for kind, text in hellos:
            if text and f"{today} {kind}" not in self.greeted:
                self.greeted.append(f"{today} {kind}")
                news.append((kind, text))

        self._in_use = 0.0 if idle_sec >= BREAK_IDLE_SEC else self._in_use + elapsed
        if self._in_use >= BREAK_AFTER_SEC:
            self._in_use = 0.0
            if remind:
                news.append(("pausa", BREAK_TIPS[self._tips % len(BREAK_TIPS)]))
                self._tips += 1
        return news
