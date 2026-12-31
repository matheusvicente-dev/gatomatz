"""Keeps the cat's body continuous: plays the 3D in-between clips while the brain waits for the pose to be reached.

Every animation belongs to one rest pose (standing, sitting or lying). To go from one animation to the next the cat
leaves the current one, moves or turns between rest poses, and only then enters the new one.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from brain import GAITS, CatBrain, CatRenderState
from sprites import ANIM_FRAME_COUNTS, MASTER_FPS, TRANSITION_FRAME_COUNTS

Frame = tuple[str, int, str]  # animation, frame, facing

STAND, SIT, LIE = "stand", "sit", "lie"
_HOME: dict[str, str] = {
    **dict.fromkeys(ANIM_FRAME_COUNTS, SIT),
    **dict.fromkeys(("sleep", "taskbar_rest", "click_belly_roll", "wake_yawn"), LIE),
    **dict.fromkeys(
        (
            "walk", "trot_run", "climb_edge", "jump", "dragged", "drag_lift", "edge_peek", "corner_stretch",
            "edge_react", "scratch_edge", "play_yarn", "hover_stretch", "click_happy_hop", "hunt_wiggle", "edge_hide",
            "fall_twist", "dizzy", "hang_top", "box_sit", "eat",
        ),
        STAND,
    ),
}
_STILL = frozenset({"idle_sit", "taskbar_rest"})  # never far from their rest pose, so they can be left at any frame
_HELD = frozenset({"drag_lift", "dragged"})  # one pose axis the brain moves along with the cursor
_DIRECT = {  # goes on from the end of the first animation's loop to the second one, without a rest pose between them
    ("climb_edge", "hang_top"): "hang_top_in",
    ("hunt_wiggle", "jump"): "hunt_pounce_in",
    ("sleep", "wake_yawn"): None,
}
_FALL_LEADS = {"dragged_out": 88, "hang_top_out": 90}  # clips played while already falling, and the jump frame they end at
CUT_FADE_SEC = 0.12
SEAM_FADE_SEC = 0.025  # between nearly equal poses: both nose-on halves of a turn, or any two moments of dangling
_HURRY = 1.6  # speed-up when the user is waiting for an answer to a click or hover


@dataclass
class _Clip:
    frames: list[Frame]
    home: str  # rest pose and side it leaves the cat in
    facing: str
    kind: str = "move"  # "leave" may be cut short by the user, "enter" is undone by playing it backwards


def _clip_frames(name: str, facing: str, backwards: bool = False) -> list[Frame]:
    count = TRANSITION_FRAME_COUNTS.get(name) or ANIM_FRAME_COUNTS[name]
    frames = [(name, i, facing) for i in range(count)]
    return frames[::-1] if backwards else frames


def _rest_of_loop(anim: str, idx: int, side: str) -> list[Frame]:
    """From frame ``idx`` to the loop's seam; a loop that has just restarted steps back."""
    loop = _clip_frames(anim, side)
    return loop[idx + 1 :] if idx > 8 else loop[:idx][::-1]


class Transitions:
    """Drop-in for ``CatBrain.tick`` that returns what to draw instead of what the brain is aiming at."""

    def __init__(self, brain: CatBrain) -> None:
        self.brain = brain
        self._goal = (brain.anim, brain.facing, brain.airborne)
        self._shown: Frame = (brain.anim, 0, brain.facing)
        self._clips: deque[_Clip] = deque()
        self._pos = 0.5  # frames already played of the first clip; the half keeps timing jitter off the frame borders
        self._cut = False  # the next frame does not follow from the last one: dissolve

    def tick(self, dt: float) -> CatRenderState:
        self._replan()  # clicks, drags and menu actions arrive between ticks
        state = self.brain.tick(dt, hold=bool(self._clips) and not self.brain.airborne)
        self._replan()

        frame = self._next_frame(dt)
        if self._clips and not self.brain.reacting:
            state.bubble_text = None  # it belongs to the action the cat is still on its way to
        shown, idx, side = self._shown
        let_go = shown == "dragged" and frame[0] == "dragged_out"
        if shown in _FALL_LEADS:
            shown, idx = "jump", _FALL_LEADS[shown]
        landed_early = shown == frame[0] == "jump" and abs(frame[1] - idx) > max(8.0, 2.2 * dt * MASTER_FPS)
        cut_dive = shown == "jump" and self._shown[0] in _FALL_LEADS and frame[0] not in (self._shown[0], "jump")
        if (self._cut or landed_early or cut_dive) and not let_go:
            state.dissolve = CUT_FADE_SEC
        elif let_go or frame[2] != side:
            state.dissolve = SEAM_FADE_SEC
        state.anim, state.frame_idx, state.facing = self._shown = frame
        self._cut = False
        return state

    def _next_frame(self, dt: float) -> Frame:
        brain = self.brain
        self._pos += dt * MASTER_FPS * (_HURRY if brain.reacting else 1.0)
        while self._clips:
            if self._pos < len(self._clips[0].frames):
                return self._clips[0].frames[int(self._pos)]
            self._pos -= len(self._clips.popleft().frames)
        self._pos = 0.5

        if brain.anim in GAITS:  # the first and last steps of a walk happen while moving
            step, total = brain.gait
            lead = TRANSITION_FRAME_COUNTS[f"{brain.anim}_in"]
            if step < lead:
                return f"{brain.anim}_in", int(step), brain.facing
            if step >= total - lead:
                return f"{brain.anim}_out", min(lead - 1, int(step - (total - lead))), brain.facing
        return brain.anim, brain.frame_idx, brain.facing

    def _replan(self) -> None:
        brain = self.brain
        goal = (brain.anim, brain.facing, brain.airborne)
        if goal == self._goal:
            return
        (old_anim, side, _), self._goal = self._goal, goal
        anim, facing, airborne = goal

        if airborne:  # grabbed or falling: the body answers at once
            if old_anim in _HELD and anim in _HELD:
                return
            if old_anim == "fall_twist" and anim == "jump" and self._shown[1] >= ANIM_FRAME_COUNTS[old_anim] - 4:
                return  # turned over in the air: the fall goes on from the same pose
            self._clips.clear()
            self._pos = 0.5
            self._cut = True  # grabbed: dissolves into drag_lift wherever the lift is
            if old_anim == "dragged" and anim == "jump":
                self._clips.append(_Clip(_clip_frames("dragged_out", facing), STAND, facing))
            elif old_anim == "hang_top" and anim == "jump":
                self._cut = 8 < self._shown[1] < ANIM_FRAME_COUNTS[old_anim] - 8  # lets go as a swing ends, if it can
                self._clips.append(_Clip(_clip_frames("hang_top_out", facing), STAND, facing))
            return
        if (old_anim, anim) in _DIRECT and side == facing and not self._clips:
            lead = _DIRECT[old_anim, anim]
            self._pos = 0.5
            frames = _rest_of_loop(old_anim, self._shown[1], side) + (_clip_frames(lead, side) if lead else [])
            if frames:
                self._clips.append(_Clip(frames, _HOME[anim], side))
            return

        if self._clips:
            home, side = self._interrupt()
        else:
            home = _HOME[old_anim]
            self._pos = 0.5
            self._leave(old_anim, side)

        target = _HOME[anim]
        while side != facing or home != target:
            if side != facing and home != LIE:
                name = f"turn_{home}"
                frames = _clip_frames(name, side) + _clip_frames(name, facing, backwards=True)
                side = facing
            else:
                step = SIT if home != SIT else target
                if STAND in (home, step):
                    frames = _clip_frames("sit_transition", side, backwards=step == STAND)
                else:
                    frames = _clip_frames("lie_down", side, backwards=home == LIE)
                home = step
            self._clips.append(_Clip(frames, home, side))
        if anim not in GAITS and f"{anim}_in" in TRANSITION_FRAME_COUNTS:
            self._clips.append(_Clip(_clip_frames(f"{anim}_in", side), home, side, "enter"))

    def _interrupt(self) -> tuple[str, str]:
        """Plans changed on the way: keep only what gets the cat to a rest pose."""
        clip = self._clips[0]
        self._clips.clear()
        if clip.frames[0][0] in _FALL_LEADS:
            self._pos = 0.5
            self._cut = True
            return STAND, clip.facing
        if clip.kind == "leave" and self.brain.reacting:
            self._pos = 0.5
            self._cut = True
            return clip.home, clip.facing
        if clip.kind == "enter":
            clip = _Clip(clip.frames[: int(self._pos) + 1][::-1], clip.home, clip.facing)
            self._pos = 0.5
        self._clips.append(clip)
        return clip.home, clip.facing

    def _leave(self, anim: str, side: str) -> None:
        """From wherever the animation is to its rest pose; a loop is first played to its end, where its exit starts."""
        shown, idx, _ = self._shown
        if shown == f"{anim}_out":
            frames = _clip_frames(shown, side)[idx + 1 :]
        elif anim in ("jump", "wake_yawn") and idx >= ANIM_FRAME_COUNTS[anim] - 8:  # they end in a rest pose
            return
        elif anim in _HELD:  # set down: the lift played back from where it is, two frames a tick like brain.LIFT_SEC
            self._cut = shown != "drag_lift"  # legs still trailing on the "dragged" axis
            start = idx if shown == "drag_lift" else ANIM_FRAME_COUNTS["drag_lift"] - 1
            frames = _clip_frames("drag_lift", side)[start::-2]
        elif anim in GAITS or anim in _STILL or f"{anim}_in" not in TRANSITION_FRAME_COUNTS:
            self._cut = True
            return
        else:
            rest = _rest_of_loop(anim, idx, side)
            if self.brain.reacting and len(rest) > 20:
                self._cut = True
                return
            way_out = f"{anim}_out" in TRANSITION_FRAME_COUNTS
            frames = rest + _clip_frames(f"{anim}_out" if way_out else f"{anim}_in", side, backwards=not way_out)
        if frames:
            self._clips.append(_Clip(frames, _HOME[anim], side, "leave"))
