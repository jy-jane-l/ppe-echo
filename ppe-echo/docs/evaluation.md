# Evaluation design

## Hypothesis

Temporal consolidation of explicit PPE violation observations can reduce duplicate review items compared with one item per violating frame, while maintaining useful episode recall. Howeverly, this is merely a hypothesis which has not demonstrated results on real videos.

## Baselines

1. Frame alert: Emit every explicit violation detection.
2. Consecutive sample threshold: Confirm after a fixed number of violating samples, without zone policy.
3. PPE Echo: timestamp-based confirmation, conservative attribution, uncertainty, zone policy, and separate closure reasons

## Labeling and split

The original sample contains synthetic images without annotated temporal CCTV benchmark. Keep its provided train/validation split for initial detector development. For episode evaluation, use independently reviewed, appropriately authorized video from held-out sites or cameras. Label the visible person track, gear, zone, first/last observable violation, uncertainty and any occluded segment. Avoid splitting adjacent frames or repeated source scenes between train and test and freeze thresholds before examining test results.

## Metrics to report

| Level | Metric | Interpretation |
| --- | --- | --- |
| Detection | Per-class precision, recall, AP50, mAP50-95 | Object-detection quality |
| Association | Correct person attribution among assessed matches | Wrong-person assignment risk |
| Episode | Precision and recall after one-to-one matching by track, PPE, zone and temporal overlap | Human review quality |
| Episode | Temporal IoU and confirmation delay | Localization and timeliness |
| Workload | Review episodes per video hour and false review episodes per hour | Effort required |
| Evidence | Unknown share, track coverage, results by visibility and camera | What the system cannot observe |

Report sample counts, camera-level results and intervals together. Unknown and missing-track periods must not be treated as compliant. Match episode predictions to human annotations with a predefined temporal IoU threshold (e.g., 0.5), document unmatched predictions and missed annotations, and separately report unavailable evidence.

## Known limitations

1) The detector, association heuristic and ByteTrack IDs can fail in crowding, occlusion, poor lighting and unusual camera angles and Track IDs can be lost or switched so therefore they are not identities.
2) The input categories approximate visual PPE conditions so they are not a legally binding determination. For instance, gloves are especially small and so a positive glove detection does not prove that both hands are protected.
3) Confidence scores are uncalibrated and hence mean score is merely a descriptive detection statistic. It does not indicate the episode is correct.
4) Unknown share measures only required gear for detected, associated persons in configured zones. It excludes fully invisible or untracked people and cannot establish total coverage.
5) The zone logic is an image-plane approximation using a person's box bottom center which cannot estimate real-world position.
6) An unknown sample interrupts candidate confirmation and an already-open episode may span brief unknown intervals. Observed span therefore measures first to last violating observation. 
7) A long sample gap ends open episodes. Hence, validate sampling intervals against the configured maximum gap.
8) No real dataset, trained weights, footage or performance figures are included. The demo is deterministic and does not serve as a model benchmark.
