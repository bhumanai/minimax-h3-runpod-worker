"""Quality gates and the retry ladder. A window passes only if it looks like the target, no longer looks
like the original person, and never snaps back to the original for a run of frames. The final video must
also pass lip sync. Failures are reported with the best attempt; nothing is shipped as a silent pass."""
from __future__ import annotations

from dataclasses import dataclass, field

SNAPBACK_RUN = 12            # frames (0.5 s) in a row that look more like the original than the target
MAX_ORIGINAL_SIMILARITY = 0.30
LIKENESS_MARGIN = 0.30       # allowed drop below the identity's own photo-to-photo similarity
MIN_LIKENESS = 0.35
MIN_LIPSYNC = 5.0
# The second AI pass on the mouth (LatentSync) smears lips and beard (25-35% less fine detail, a cheek smudge;
# runs 7 and 8, 2026-12-01), which Don saw as over-edited skin. So it only repairs lips that are clearly off:
# real camera footage scores about 7, the swap model alone scored 7.6 and 6.0 on the office reel.
NATURAL_LIPSYNC = 5.5            # SyncNet confidence; real phone footage scored ~7 in our tests
MAX_MISSING_FACE = 0.25      # share of sampled frames where no face is found
MAX_LEFTOVER_OVERLAY = 0.10  # share of frames with text or a stray face where on-screen graphics were erased
MAX_BACKGROUND_CHANGE = 45.0 # mean abs difference (0-255) outside the person: above this the scene was replaced


@dataclass
class Thresholds:
    likeness: float
    original: float = MAX_ORIGINAL_SIMILARITY
    snapback_run: int = SNAPBACK_RUN
    lipsync: float = MIN_LIPSYNC
    missing_face: float = MAX_MISSING_FACE


def thresholds_for(identity_self_similarity: float) -> Thresholds:
    """Likeness bar scales with how consistent the identity's own photos are."""
    return Thresholds(likeness=max(MIN_LIKENESS, identity_self_similarity - LIKENESS_MARGIN))


@dataclass
class WindowScore:
    target: list[float | None]          # per sampled frame: similarity to the identity, None = no face
    original: list[float | None]        # per sampled frame: similarity to the original performer
    sample_step: int = 1
    background: list[float] = field(default_factory=list)   # per sampled frame: change outside the person
    reasons: list[str] = field(default_factory=list)

    @property
    def mean_target(self) -> float:
        xs = [x for x in self.target if x is not None]
        return sum(xs) / len(xs) if xs else 0.0

    @property
    def mean_original(self) -> float:
        xs = [x for x in self.original if x is not None]
        return sum(xs) / len(xs) if xs else 0.0

    @property
    def missing(self) -> float:
        return sum(x is None for x in self.target) / len(self.target) if self.target else 1.0

    def longest_snapback(self) -> int:
        """Longest run (in source frames) where the face is closer to the original than to the target."""
        run = best = 0
        for t, o in zip(self.target, self.original):
            run = run + 1 if (t is not None and o is not None and o > t) else 0
            best = max(best, run)
        return best * self.sample_step

    def longest_scene_change(self, limit: float = MAX_BACKGROUND_CHANGE) -> int:
        """Longest run (in source frames) where the background no longer matches the source scene."""
        run = best = 0
        for b in self.background:
            run = run + 1 if b > limit else 0
            best = max(best, run)
        return best * self.sample_step

    @property
    def score(self) -> float:
        """Ranking among failed attempts: likeness minus leakage, penalising snapback and missing faces."""
        return (self.mean_target - self.mean_original - 0.02 * self.longest_snapback() - self.missing
                - 0.02 * self.longest_scene_change())


def judge_window(s: WindowScore, th: Thresholds) -> bool:
    s.reasons = []
    if s.missing > th.missing_face:
        s.reasons.append(f'face missing in {s.missing:.0%} of frames')
    if s.mean_target < th.likeness:
        s.reasons.append(f'likeness {s.mean_target:.2f} < {th.likeness:.2f}')
    if s.mean_original > th.original:
        s.reasons.append(f'original person still visible ({s.mean_original:.2f} > {th.original:.2f})')
    if s.longest_snapback() >= th.snapback_run:
        s.reasons.append(f'snapped back to the original for {s.longest_snapback()} frames')
    if s.longest_scene_change() >= th.snapback_run:
        s.reasons.append(f'background replaced for {s.longest_scene_change()} frames (reference scene leaked)')
    return not s.reasons


@dataclass(frozen=True)
class Attempt:
    seed_offset: int
    swap_strength: float


# New seed first (cheapest fix for random drift), then a stronger swap.
LADDER = (Attempt(0, 1.0), Attempt(1, 1.0), Attempt(2, 1.3))


def judge_lipsync(confidence: float | None, th: Thresholds) -> list[str]:
    if confidence is None:
        return ['lip sync could not be measured']
    return [] if confidence >= th.lipsync else [f'lip sync {confidence:.1f} < {th.lipsync:.1f}']
