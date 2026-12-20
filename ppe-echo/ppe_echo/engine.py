"""Time-based episode state machine. No images or identity data are stored."""
from dataclasses import dataclass, field
from collections import Counter
from pathlib import Path
import json
import math
from .model import associate, GEAR


@dataclass
class Config:
    confidence: float
    ambiguity_margin: float
    confirm_seconds: float
    recovery_seconds: float
    unknown_timeout_seconds: float
    max_sample_gap_seconds: float
    min_samples: int
    camera: str
    zones: list

    def __post_init__(self):
        for key in ("confirm_seconds", "recovery_seconds", "unknown_timeout_seconds",
                    "max_sample_gap_seconds"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive")
        if (not 0 <= self.confidence <= 1 or not 0 <= self.ambiguity_margin <= 1
                or not isinstance(self.min_samples, int) or self.min_samples < 2):
            raise ValueError("Invalid thresholds")
        names = set()
        for zone in self.zones:
            x1, y1, x2, y2 = zone["rect"]
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("Invalid zone rectangle")
            if zone["name"] in names or not zone["required"] or not set(zone["required"]) <= set(GEAR):
                raise ValueError("Invalid zone name or required PPE")
            if len(zone["required"]) != len(set(zone["required"])):
                raise ValueError("Duplicate required PPE")
            if zone["priority"] not in ("high", "standard"):
                raise ValueError("Invalid zone priority")
            names.add(zone["name"])

    def zone_at(self, point):
        x, y = point
        for z in self.zones:
            x1, y1, x2, y2 = z["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return z
        return None


def load_config(path):
    return Config(**json.loads(Path(path).read_text()))


@dataclass
class State:
    candidate_at: float | None = None
    candidate_conf: list = field(default_factory=list)
    candidate_labels: Counter = field(default_factory=Counter)
    recovery_at: float | None = None
    recovery_samples: int = 0
    unknown_at: float | None = None
    event: dict | None = None

    def clear_candidate(self):
        self.candidate_at = None
        self.candidate_conf.clear()
        self.candidate_labels.clear()

    def clear_recovery(self):
        self.recovery_at = None
        self.recovery_samples = 0


class Engine:
    def __init__(self, config):
        self.config = config
        self.states = {}
        self.events = []
        self.counts = Counter()
        self.by_zone = {}
        self.last_time = None
        self.first_time = None
        self.frames = 0
        self.finished = False

    def _close(self, key, state, t, reason):
        if state.event:
            event = state.event
            event["closed_at_s"] = round(t, 3)
            event["observed_span_s"] = round(
                event["last_violation_s"] - event["first_violation_s"], 3)
            event["mean_violation_confidence"] = round(event.pop("_confidence_sum") /
                                                       event["violation_samples"], 4)
            event["closure_reason"] = reason
            self.events.append(event)
        self.states.pop(key, None)

    def step(self, timestamp, detections):
        if self.finished:
            raise ValueError("Engine has already finished")
        if not math.isfinite(timestamp) or timestamp < 0 or (
                self.last_time is not None and timestamp <= self.last_time):
            raise ValueError("Timestamps must be finite, nonnegative and strictly increasing")
        timestamp = float(timestamp)
        if self.first_time is None:
            self.first_time = timestamp
        if self.last_time is not None and timestamp - self.last_time > self.config.max_sample_gap_seconds:
            for key, state in list(self.states.items()):
                self._close(key, state, self.last_time, "sample_gap")
        self.last_time = timestamp
        self.frames += 1
        people = associate(detections, self.config.confidence, self.config.ambiguity_margin)
        active = {}
        placed = {}
        for track, (feet, observations) in people.items():
            zone = self.config.zone_at(feet)
            placed[track] = zone["name"] if zone else None
            if zone:
                for gear in zone["required"]:
                    active[(track, zone["name"], gear)] = (zone, observations[gear])
        for key, state in list(self.states.items()):
            if key not in active:
                if key[0] in placed:
                    self._close(key, state, timestamp, "zone_exit")
                else:
                    self._unknown(key, state, timestamp)
        for key, (zone, obs) in active.items():
            status = ("unknown" if obs.label == "unknown" else
                      "violation" if obs.is_violation else "positive")
            self.counts[status] += 1
            self.by_zone.setdefault(zone["name"], Counter())[status] += 1
            state = self.states.setdefault(key, State())
            if status == "unknown":
                self._unknown(key, state, timestamp)
                continue
            state.unknown_at = None
            if status == "violation":
                state.clear_recovery()
                if state.event:
                    state.event["last_violation_s"] = round(timestamp, 3)
                    state.event["violation_samples"] += 1
                    state.event["_confidence_sum"] += obs.confidence
                    state.event["labels"][obs.label] = state.event["labels"].get(obs.label, 0) + 1
                else:
                    if state.candidate_at is None:
                        state.candidate_at = timestamp
                    state.candidate_conf.append(obs.confidence)
                    state.candidate_labels[obs.label] += 1
                    if (timestamp - state.candidate_at >= self.config.confirm_seconds and
                            len(state.candidate_conf) >= self.config.min_samples):
                        state.event = {
                            "track_id": key[0], "zone": key[1], "gear": key[2],
                            "priority": zone["priority"], "first_violation_s": round(state.candidate_at, 3),
                            "confirmed_at_s": round(timestamp, 3), "last_violation_s": round(timestamp, 3),
                            "violation_samples": len(state.candidate_conf),
                            "_confidence_sum": sum(state.candidate_conf),
                            "labels": dict(state.candidate_labels),
                            "review_status": "pending_human_review",
                        }
                        state.clear_candidate()
            else:
                state.clear_candidate()
                if state.event:
                    if state.recovery_at is None:
                        state.recovery_at = timestamp
                    state.recovery_samples += 1
                    if (timestamp - state.recovery_at >= self.config.recovery_seconds and
                            state.recovery_samples >= self.config.min_samples):
                        self._close(key, state, timestamp, "positive_recovery")

    def _unknown(self, key, state, timestamp):
        state.clear_candidate()
        state.clear_recovery()
        if state.unknown_at is None:
            state.unknown_at = timestamp
        if timestamp - state.unknown_at >= self.config.unknown_timeout_seconds:
            self._close(key, state, timestamp, "evidence_lost")

    def finish(self):
        if not self.finished:
            for key, state in list(self.states.items()):
                self._close(key, state, self.last_time, "stream_ended")
            self.finished = True
        events = sorted(self.events, key=lambda e: (e["first_violation_s"], e["track_id"], e["gear"]))
        for i, event in enumerate(events, 1):
            event["episode_id"] = f"E{i:03d}"
        total = sum(self.counts.values())
        return {
            "camera": self.config.camera,
            "frames": self.frames,
            "start_s": self.first_time if self.frames else 0,
            "duration_s": round(self.last_time - self.first_time, 3) if self.frames else 0,
            "observations": {k: self.counts[k] for k in ("positive", "violation", "unknown")},
            "unknown_share": round(self.counts["unknown"] / total, 4) if total else None,
            "zone_observations": {z: dict(c) for z, c in sorted(self.by_zone.items())},
            "episode_count": len(events),
            "episodes": events,
        }
