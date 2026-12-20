# PPE Echo

**A CCTV safety prototype**

Object detection answers what a camera sees in a single frame. Is there enough persistent evidence to put an episode in a human review queue?

The project extends a YOLO11 PPE detector into a privacy-conscious, zone-aware temporal inference system. It consolidates repeated observations, handles uncertainty explicitly and exports a portable safety review report rather than generating a new alert for every bounding box.

## See it in action

No camera footage, dataset, pretrained weights, GPU or third-party packages are needed for the deterministic demo.

```bash
git clone YOUR_REPOSITORY_URL
cd ppe-echo
python -m ppe_echo --config configs/zones.json --output output/demo demo
```

Open `output/demo/report.html` in your browser. An example report is already included at [examples/demo/report.html](examples/demo/report.html) (download it to view the rendered version).

### Synthetic demonstration

| Scenario | What PPE Echo does |
| --- | --- |
| Hardhat absent in a high-priority work bay for 5 seconds | Creates one review episode after 2 seconds of continuous observed violation |
| Incorrect vest detected in one isolated frame | Suppresses it as an unconfirmed candidate |
| Gloves not detected for 4 seconds | Marks those observations unknown, without inventing a violation |
| Incorrect vest persists in the walkway | Creates one standard-priority review episode |

**37 samples, 21 violating observations, 8 unknown observations, 2 review episodes.**

These figures are generated from an invented input stream, so they demonstrate state-machine behavior and do not represent detection accuracy or performance on actual CCTV footage.

## Highlights

1) Missing PPE detections are unknown and an explicit high-confidence violation class is required to create an episode.
2) Different camera regions can require different PPE and carry different human review priorities.
3) An episode is confirmed only after a configurable duration and minimum sample count. Positive recovery, exit and evidence loss have separate closure reasons.
4) Anatomical regions and ambiguity checks link PPE observations to temporary person tracks. Overlapping or contradictory detections can be withheld.
5) Offline HTML, JSON and CSV retain timing, evidence labels, confidence summary and review status. No images or biometric identities are written by the pipeline.

## Architecture

```mermaid
flowchart LR
    A[YOLO11 or synthetic detections] --> B[Temporary person tracks]
    B --> C[Conservative gear association]
    C --> D[Zone policy]
    D --> E[Temporal episode state machine]
    E --> F[Human review queue]
    F --> G[HTML report]
    F --> H[CSV and JSON]
```

Frame-level states: positive, explicit violation, unknown.

Episode closure reasons: sustained positive observations, zone exit, evidence loss, sample gap or stream end. The observed span does not provide proof of continuous non-compliance. Rather, it is the first to last violating sample. 

## Real-video workflow (optional)

Python 3.10 or later is required. A supported GPU is recommended for training, but the demonstration and tests use only the standard library.

Install optional vision dependencies:

```bash
python -m pip install -e ".[vision]"
```

Use the [Simuletic CCTV PPE Compliance Detection Dataset](https://www.kaggle.com/datasets/simuletic/cctv-ppe-compliance-detection-dataset). Download it separately under the dataset provider's terms; images, labels and weights are not distributed here.

Provide the directory containing `data.yaml`, `images/train`, `images/val`, `labels/train` and `labels/val`. The training module preserves the supplied split and makes a separate detection-only copy of labels, dropping any additional pose coordinates.

```bash
python -m ppe_echo.train --source data/raw --prepared data/prepared --epochs 50 --device 0
```

For CPU, use `--device cpu` (reduce image size and batch as needed). The Ultralytics training run reports its output directory. Replace the example weights path with its actual `best.pt`. A pretrained COCO-only detector is not a substitute for the nine PPE-specific classes.

Configure normalized rectangular zones in [configs/zones.json](configs/zones.json) for the input camera, then process a local video:

```bash
python -m ppe_echo --config configs/zones.json --output output/video video --video data/site.mp4 --weights runs/ppe_echo/weights/best.pt --device cpu
```

The supplied config is for the synthetic scenario only. Camera-specific zones and thresholds need calibration. Use a camera alias appropriate for your video. The first matching zone takes priority at overlapping boundaries. The video adapter uses nominal FPS timestamps and variable-frame-rate footage needs a timestamp-aware adapter.

## Interactive notebook

Open [notebooks/PPE_Echo_Demo.ipynb](notebooks/PPE_Echo_Demo.ipynb). It imports the package from the repository root (or its immediate parent when launched in the notebooks directory), generates a synthetic report and inspects review episodes. The optional vision workflow is documented above.

For local notebook support:

```bash
python -m pip install -e ".[notebook]"
jupyter lab
```

## Repository

```text
ppe-echo/
  ppe_echo/           Detection association, temporal inference, training and CLI
  configs/            Camera-zone policy and thresholds
  notebooks/          Reproducible demonstration
  examples/demo/      Sample HTML, JSON and CSV outputs
  tests/              Unit tests for the inference pipeline
  docs/               Design, limitations and evaluation plan
  .github/workflows/  Automated checks
  pyproject.toml      Optional installation and dependency groups
```

Run the tests locally:

```bash
python -m unittest discover -s tests -v
```

## Evaluation and responsible use

The episode layer is tested against synthetic scenarios and has not been validated on operational footage. The optional YOLO11 training and video-tracking path require the separately downloaded dataset, model weights and suitable runtime. 

See the [evaluation plan](docs/evaluation.md) for how real-world performance could be measured without confusing frame-level accuracy with episode-level usefulness.

This is a research and portfolio prototype. It is not a certified safety system. It does not establish actual compliance, identify people, issue disciplinary decisions or replace physical safety controls. It should not be deployed in a workplace without appropriate permissions, privacy review, site validation and accountable human oversight.

## Credits

The upstream CCTV PPE notebook and nine-class dataset concept are by [Simuletic](https://simuletic.com/). The original quick-start notebook supplied with this project was used as reference for the label schema and model-training workflow. The zone-policy, association, temporal episode engine, synthetic scenarios and reporting layer are separate implementations for PPE Echo. The optional detector uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).

The source dataset, upstream notebook, model weights and Ultralytics software are not included. Their own licenses and usage terms apply.

No open-source license is granted for this repository. Third-party software, datasets and model weights remain subject to their respective licensing terms.