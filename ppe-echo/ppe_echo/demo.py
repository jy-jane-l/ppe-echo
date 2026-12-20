"""Invented detection stream. These are not real model predictions."""
from .model import Detection


def worker(track, cx, helmet="hardhat", vest="vest", gloves="gloves"):
    y1, y2 = .13, .93
    boxes = [
        Detection("person", .95, (cx-.09, y1, cx+.09, y2), track),
    ]
    for label, box in [
        (helmet, (cx-.062, .15, cx+.062, .24)),
        (vest, (cx-.075, .33, cx+.075, .48)),
        (gloves, (cx-.087, .48, cx-.045, .55)),
    ]:
        if label:
            boxes.append(Detection(label, .89, box))
    return boxes


def frames():
    for i in range(37):
        t = i / 2
        a = worker(101, .67,
                   helmet="no_hardhat" if 2 <= t < 7 else "hardhat",
                   gloves=None if 9 <= t < 13 else "gloves")
        # Brief detection glitch, then a persistent incorrectly worn vest.
        # A leaves at t=16; B remains on the walkway.
        b = worker(202, .25, vest="vest_wrong" if t == .5 or 10 <= t < 15 else "vest")
        yield t, (a if t < 16 else []) + b
