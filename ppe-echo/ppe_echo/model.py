"""Input schema and conservative person-to-PPE association."""
from dataclasses import dataclass
from math import isfinite

NAMES = ("person", "hardhat", "hardhat_wrong", "no_hardhat", "vest",
         "vest_wrong", "no_vest", "gloves", "no_gloves")
GEAR = ("hardhat", "vest", "gloves")
LABELS = {
    "hardhat": ("hardhat", "hardhat_wrong", "no_hardhat"),
    "vest": ("vest", "vest_wrong", "no_vest"),
    "gloves": ("gloves", "no_gloves"),
}
VIOLATIONS = frozenset({"hardhat_wrong", "no_hardhat", "vest_wrong", "no_vest", "no_gloves"})


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    track_id: int | None = None

    def __post_init__(self):
        if self.label not in NAMES:
            raise ValueError(f"Unsupported class: {self.label}")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        x1, y1, x2, y2 = self.box
        if not all(isfinite(x) for x in self.box) or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Box must be a valid normalized xyxy rectangle")

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def feet(self):
        return (self.center[0], self.box[3])


@dataclass(frozen=True)
class Observation:
    label: str
    confidence: float | None

    @property
    def is_violation(self):
        return self.label in VIOLATIONS


def gear_for(label):
    return next((g for g, labels in LABELS.items() if label in labels), None)


def associate(detections, confidence=0.55, ambiguity_margin=0.10):
    """Assign PPE only to a sufficiently unambiguous tracked person.

    A missing detection is unknown, not a violation. Contradictory labels for
    one person's gear are unknown. Hand detections are combined conservatively.
    """
    people = [d for d in detections if d.label == "person" and
              d.track_id is not None and d.confidence >= confidence]
    ids = [p.track_id for p in people]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate person track ID in frame")
    votes = {p.track_id: {g: [] for g in GEAR} for p in people}
    for d in detections:
        gear = gear_for(d.label)
        if gear is None or d.confidence < confidence:
            continue
        cx, cy = d.center
        candidates = []
        for p in people:
            x1, y1, x2, y2 = p.box
            w, h = x2 - x1, y2 - y1
            rx, ry = (cx - x1) / w, (cy - y1) / h
            if gear == "hardhat":
                valid = -0.10 <= rx <= 1.10 and -0.15 <= ry <= 0.38
                target = 0.12
            elif gear == "vest":
                valid = -0.08 <= rx <= 1.08 and 0.16 <= ry <= 0.73
                target = 0.40
            else:
                valid = -0.25 <= rx <= 1.25 and 0.15 <= ry <= 0.90
                target = 0.50
            if valid:
                score = abs(rx - .5) + abs(ry - target)
                candidates.append((score, p.track_id))
        candidates.sort()
        if candidates and (len(candidates) == 1 or
                           candidates[1][0] - candidates[0][0] > ambiguity_margin):
            votes[candidates[0][1]][gear].append(d)
    result = {}
    for p in people:
        observations = {}
        for gear, ds in votes[p.track_id].items():
            if not ds:
                observations[gear] = Observation("unknown", None)
            else:
                labels = {d.label for d in ds}
                if len(labels) > 1:
                    observations[gear] = Observation("unknown", None)
                else:
                    d = max(ds, key=lambda b: b.confidence)
                    observations[gear] = Observation(d.label, d.confidence)
        result[p.track_id] = (p.feet, observations)
    return result
