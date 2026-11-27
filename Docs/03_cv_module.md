# CV Module — Runway Obstruction Detector ("the eyes")

**Job:** take the latest runway camera frame, split the runway into 4 segments (**threshold, touchdown zone, mid, far end**) with a fixed polygon, classify each segment as **clear / aircraft / ground vehicle / debris**, and report runway status. Output contract: see `01_interfaces.md`.

## Inputs
| Input | Notes |
|---|---|
| Camera frame | RGB (JPEG/PNG/video frame), any resolution; one per update; uploaded/selected in Streamlit |
| Runway polygon + segment map | JSON; 4 corner points + 4 segment boundaries; fixed per camera |
| Frame timestamp | HH:MM:SS; for persistence count and blocked window |
| Model weights | PyTorch `.pt` produced offline |

## Status logic
- `CLEAR`: all segments clear. `BLOCKED`: non-clear segment(s) confirmed. `UNKNOWN`: bad/frozen frame.
- A block counts only after **>= 3 consecutive frames** (`frames_blocked`).

## Model (custom CNN, from scratch)
- Input 3×160×160 (128–224 supported).
- 4 conv blocks: 3×3 conv -> BatchNorm -> ReLU -> 2×2 maxpool; filters 32/64/128/256.
- Global avg pool -> dropout 0.3 -> FC -> 4-way softmax. ~0.4 M params.
- **Comparison baseline:** fine-tuned pretrained ResNet18 / MobileNetV2 on the same data.

## Training
PyTorch + AMP (batch 64 fits a 4 GB GPU); AdamW; class-weighted cross-entropy; augmentation: flip, brightness, blur, rain/fog, night; early stopping on **validation recall**.

## Datasets -> training patches
| Dataset | Class(es) | How |
|---|---|---|
| FOD-A | debris, clear | crop labelled debris boxes; clear patches from box-free regions |
| LARD v2 | clear | crop empty runway regions from approach images |
| COCO 2017 (airplane, truck, car) | aircraft, ground vehicle | crop objects, **compose onto runway backgrounds** |
| Roboflow "Run Way" (optional) | aircraft, vehicle | only if class balance needs it |

## Domain-shift risk
COCO objects are mostly not on runways; FOD-A/LARD/COCO differ in angle/lighting, so the CNN may learn the **source** instead of the object. Mitigation: compose onto runway backgrounds, heavy augmentation, report metrics **per source** and on a **held-out set of real runway images**.

## Metrics
Per-class precision/recall/F1, confusion matrix, and **recall on the not-clear decision (target > 95 %)**; compared against the pretrained baseline.

## Use inside the closed-loop simulation
- Keep a **held-out image pool** of segment patches per class (clear, aircraft, ground vehicle, debris) plus some bad/frozen frames for `UNKNOWN`.
- Run the trained CNN on every pool patch **offline** and save `patch_id -> class, confidence`.
- The simulator builds each frame from 4 patches (one per segment) matching the injected situation and looks up the stored predictions, so CNN mistakes reach the decision module realistically. Details: `06_simulation.md` section 4.
- Fallback if this is not ready: the simulator injects the CV result directly with simulated misclassification noise.
- The Streamlit module-demo tab still supports uploading a single runway image.
