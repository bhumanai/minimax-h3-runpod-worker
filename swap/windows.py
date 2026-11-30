"""Split a source into H3 render windows: each shot that shows the subject becomes windows of at most
124 frames (17k + 5), neighbouring windows share a few frames for a crossfade, and short tails are padded
up to the model grid. Shots without the subject pass through untouched."""
from __future__ import annotations

from dataclasses import dataclass

from .recipe import MAX_WINDOW, OVERLAP


def grid_up(n: int) -> int:
    """Smallest valid H3 length (17k + 5, at least 5) that holds n frames."""
    if n <= 5:
        return 5
    return 5 + 17 * -(-(n - 5) // 17)


@dataclass(frozen=True)
class Window:
    start: int        # first source frame (inclusive)
    end: int          # last source frame + 1
    length: int       # frames sent to H3 (end - start, padded up to the grid)
    shot: int

    @property
    def padding(self) -> int:
        return self.length - (self.end - self.start)


@dataclass(frozen=True)
class Passthrough:
    start: int
    end: int
    shot: int


def plan(shots: list[tuple[int, int]], subject_present: list[bool], *, max_window: int = MAX_WINDOW,
         overlap: int = OVERLAP) -> list[Window | Passthrough]:
    """shots: [(start, end)) frame ranges covering the clip in order."""
    if len(shots) != len(subject_present):
        raise ValueError('one presence flag per shot')
    if max_window % 17 != 5 or max_window <= overlap:
        raise ValueError('max_window must be 17k + 5 and larger than the overlap')
    out: list[Window | Passthrough] = []
    prev_end = 0
    for i, ((s, e), present) in enumerate(zip(shots, subject_present)):
        if s != prev_end or e <= s:
            raise ValueError('shots must be contiguous, non-empty and ordered')
        prev_end = e
        if not present:
            out.append(Passthrough(s, e, i))
            continue
        start = s
        while True:
            if e - start <= max_window and e - s >= max_window:
                start = e - max_window          # a short tail costs a full render anyway: start it earlier, full length
            end = min(e, start + max_window)
            out.append(Window(start, end, grid_up(end - start), i))
            if end >= e:
                break
            start = end - overlap
    return out
