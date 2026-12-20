# Data contract

Every detection has a label, confidence from 0 to 1, normalized `[x1, y1, x2, y2]` bounding box and an optional temporary integer track ID. Only tracked `person` detections are used as association anchors. Input times are nonnegative, finite and strictly increasing seconds.

The expected nine-class input is:

| Index | Label |
| --- | --- |
| 0 | person |
| 1 | hardhat |
| 2 | hardhat_wrong |
| 3 | no_hardhat |
| 4 | vest |
| 5 | vest_wrong |
| 6 | no_vest |
| 7 | gloves |
| 8 | no_gloves |

## Output files

- `summary.json`: stream metadata, observed status counts, zone counts, unknown share and episode details.
- `episodes.csv`: one row per human-review candidate, including temporary track ID, zone, gear, priority, timing, observed sample count, mean confidence and closure reason.
- `report.html`: local, offline representation of the review queue and evidence mix.

Priority is a configured zone label so it cannot predict injury risk. `pending_human_review` is not an adjudicated finding and `closed_at_s` is the time the state machine closed the episode which may not necessarily be the time the PPE condition changed.
