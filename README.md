# SWIMSAFE AI
## AI-Based Swimming and Drowning Detection System Using YOLOv8

SWIMSAFE AI is a local, CPU-first computer-vision prototype for identifying **Drowning**, **Person out of water**, and **Swimming** in uploaded images and video. Its Streamlit dashboard presents predictions, saves detection records in SQLite, and can raise review-required alerts during video analysis.

> **Safety disclaimer:** SWIMSAFE AI is an experimental AI-assisted monitoring prototype. It is not a certified drowning-detection or emergency-response system. It cannot guarantee that an emergency will be detected and must never replace trained lifeguards, direct supervision, or emergency services. Every alert needs immediate human verification.

## Project overview

Drowning can happen quickly and may be difficult to notice in busy pools or recorded footage. Human supervision remains essential, but reviewing visual information can be demanding. This project explores how object detection can assist a person monitoring aquatic environments by highlighting patterns that resemble its three trained categories.

The application accepts a still image, an uploaded video, or a manually captured webcam frame. YOLOv8 predicts bounding boxes, class labels, and confidence scores. The dashboard can display annotated media, save detection metadata, show history and analytics, and report a possible-drowning alert when matching detections persist across video frames. A prediction is not proof that someone is drowning.

## Problem statement

Manually observing every swimmer, in every part of a pool, is challenging—particularly when visibility, crowding, lighting, or camera angles are poor. An AI-assisted visual system can help draw attention to selected frames or regions, but it can also miss events or generate false alarms. SWIMSAFE AI is a prototype for exploring that assistance; it does **not** completely prevent drowning or replace direct human supervision.

## Proposed solution

The project uses a YOLOv8 object-detection model to locate and classify instances of:

| Class ID | Class |
|---:|---|
| 0 | Drowning |
| 1 | Person out of water |
| 2 | Swimming |

Detections are filtered by a configurable confidence threshold and shown with boxes and scores. Video analysis can raise a **possible drowning** alert when a Drowning detection persists across configured consecutive processed frames and overlaps a simple box-based track. Alerts are prompts for human review, not diagnoses or confirmed emergencies.

## Features and implementation status

| Dashboard page / feature | What is implemented |
|---|---|
| Overview | Detection and alert totals from SQLite, selected-model availability, training status, recent activity, and a human-verification notice. Empty states are shown when there is no history. |
| Image Detection | JPG/JPEG/PNG upload, preview, explicit inference action, original/annotated comparison, class counts, confidence and bounding-box details, and annotated-image download. Requires compatible custom weights. |
| Video Analysis | MP4/MOV/AVI/MKV upload and preview, frame-skipped OpenCV processing, progress, annotated MP4 output, detection summary, persistence, and possible-drowning alerts. Requires compatible custom weights. |
| Live Monitoring | Checks a configured camera and can capture and analyse **one frame when requested**. Continuous live streaming/monitoring is not implemented. Camera access may be unavailable. |
| Detection History | SQLite-backed detections, source/time/class/confidence/box fields, search and class filtering, CSV export, possible-alert acknowledgement, and a user-confirmed clear-history action. Media files are not retained as history records. |
| Analytics | Plotly class distribution, confidence distribution, and daily activity charts from persisted records; informative empty state when there are none. |
| Model Performance | Reads an evaluation report when one exists. Precision, recall, mAP50, mAP50-95, per-class results, and evaluation plots remain **Pending / Not Available** until a held-out test evaluation completes. |
| Settings | Validated confidence, alert, frame-skip, image-size, camera-index, and video-output settings saved locally. Model weights are selected in the sidebar. |
| SQLite persistence | Stores detection and alert metadata in `outputs/swimsafe.db`; uploaded images/videos themselves are not stored in the database. |
| Training and evaluation | Dataset validation, YOLOv8 training, separate smoke-test run, resumable training support, and held-out test evaluation scripts are present. Current run/evaluation status is recorded below. |

## Technologies

The project requirements include Python, Ultralytics YOLO, PyTorch, OpenCV, Streamlit, NumPy, Pandas, Plotly, Matplotlib, Pillow, and PyYAML. SQLite is provided by Python's standard library. The application uses Pillow/NumPy and OpenCV for image handling, Ultralytics/PyTorch for YOLO inference/training, Streamlit for the dashboard, Plotly for charts, and SQLite for local persistence.

## Dataset information

The project configuration is [`dataset/swimming_drowning.roboflow.yaml`](dataset/swimming_drowning.roboflow.yaml). It references the existing dataset directory `Swimming and Drowning Detection.v1i.yolov8 (1)` in place; the project does not copy or modify its images or labels.

The recorded dataset audit reports **12,365 images**:

| Split | Images | Label files | Annotations |
|---|---:|---:|---:|
| Training | 10,140 | 10,140 | 18,752 |
| Validation | 1,478 | 1,478 | 2,748 |
| Test | 747 | 747 | 1,521 |
| **Total** | **12,365** | **12,365** | **23,021** |

The training split is used to fit model weights, validation is used during training, and the test split is reserved for final evaluation. The audited class mapping is `0 = Drowning`, `1 = Person out of water`, and `2 = Swimming`. The dataset export identifies Roboflow Universe as its source and lists **CC BY 4.0**; it is third-party content and is not claimed as project-owned. Follow the source license and attribution terms when redistributing it.

The audit report is `outputs/reports/dataset_inspection.json`. To re-check the files without changing them:

```powershell
.\.venv\Scripts\python.exe training\validate_dataset.py --data dataset\swimming_drowning.roboflow.yaml
```

## System architecture

```mermaid
flowchart LR
    A[Uploaded image / video / manual camera frame] --> B[Streamlit input]
    B --> C[OpenCV and Pillow decoding / preprocessing]
    C --> D[YOLOv8 inference]
    D --> E[Confidence filtering and class / box results]
    E --> F[Annotated image or video in dashboard]
    E --> G[SQLite detection history]
    E --> H[Video-only temporal alert checks]
    H --> I[Possible-drowning alert for human review]
    G --> J[History, CSV export, and Plotly analytics]
```

Image and video inputs are processed locally. Video processing writes an annotated MP4 under `outputs/detections/`; uploaded source media is temporarily staged for processing and is not saved as a history attachment. The live page only checks camera availability or captures a single frame on demand; it is not a continuous CCTV service.

## Project structure

The following is the inspected project layout (generated contents and virtual-environment packages are omitted):

```text
mini_project/
├── app.py
├── README.md
├── DEMONSTRATION_GUIDE.md
├── requirements.txt
├── dataset/
│   ├── .gitkeep
│   └── swimming_drowning.roboflow.yaml
├── Swimming and Drowning Detection.v1i.yolov8 (1)/
│   ├── train/images/ and train/labels/
│   ├── valid/images/ and valid/labels/
│   ├── test/images/ and test/labels/
│   ├── data.yaml
│   └── dataset attribution/readme files
├── models/
│   └── runs/
│       ├── logs/
│       ├── swimming_drowning/
│       ├── swimming_drowning_full_20261116/
│       └── swimming_drowning_smoke_test/weights/
├── outputs/
│   ├── alerts/
│   ├── detections/
│   ├── reports/
│   └── swimsafe.db
├── src/
│   ├── alert_system.py
│   ├── analytics.py
│   ├── database.py
│   ├── detector.py
│   ├── model_artifacts.py
│   ├── settings.py
│   ├── utils.py
│   └── video_processor.py
├── tests/
│   ├── test_core.py
│   └── test_persistence.py
└── training/
    ├── evaluate.py
    ├── monitor_full_training.ps1
    ├── train.py
    └── validate_dataset.py
```

Large model weights, dataset contents, and generated outputs are intentionally not included in source control. The local `.venv` is retained for this installation.
`outputs/settings.json` is created when settings are first saved and may not exist yet.

## Installation and startup (Windows 11 / PowerShell)

Open PowerShell in the project directory:

```powershell
cd C:\Users\Lenovo\Desktop\mini_project
.\.venv\Scripts\Activate.ps1
```

The project virtual environment already exists. Install dependencies only if they are missing or need to be restored:

```powershell
pip install -r requirements.txt
```

If PowerShell blocks activation, use a session-only policy change rather than weakening the machine-wide policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, do not activate the environment and call its interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Start the dashboard:

```powershell
python -m streamlit run app.py
```

The local dashboard is served at **http://localhost:8501**. Stop only the Streamlit process you started when finished; do not stop an active training process.

## How to use the dashboard

1. **Overview:** review real persisted totals, model availability, training status, and the safety notice.
2. **Image Detection:** in the sidebar choose a compatible model file. Smoke-test weights must be explicitly enabled and are only for a functionality demonstration. Upload a JPG, JPEG, or PNG, review the preview, and select **Detect objects**. Compare the original with the annotated image, inspect class counts/confidence/bounding boxes, then download the annotated result.
3. **Video Analysis:** choose a compatible model, upload MP4/MOV/AVI/MKV, review the video, then select **Start analysis**. Progress and the processed-frame summary are shown; the app can play/download an annotated MP4. Frame skipping is configurable. Possible alerts are generated only by the implemented temporal video logic.
4. **Live Monitoring:** select **Check camera availability** or **Capture and analyse one frame**. This is not a continuous live stream. If no camera is available, check the selected camera index and OS permissions.
5. **Detection History:** search or filter SQLite records, export them as CSV, and acknowledge possible-drowning alerts. Clearing detections requires checking the confirmation box first.
6. **Analytics:** review charts built from stored records. Empty charts are not replaced with sample or fabricated data.
7. **Model Performance:** review the run/checkpoint status. Evaluation metrics and plots appear only after `training/evaluate.py` successfully evaluates weights on the held-out test split.
8. **Settings:** configure detection and video parameters, then save them. The chosen model path is shown in the sidebar and summarized on this page.

Image detections and one-frame webcam detections are saved as records. Video detections and generated alerts are also saved. Uploaded source media is not stored as a history attachment.

## Model training

[`training/train.py`](training/train.py) uses the pretrained **YOLOv8n** checkpoint (`yolov8n.pt`) as the starting point for transfer learning. The inspected full-training run was configured with:

- Dataset: `dataset/swimming_drowning.roboflow.yaml`
- Epochs: 10
- Image size: 416
- Batch size: 4
- Device: CPU
- Workers: 0; cache disabled
- Training-time validation: validation split
- Run name: `swimming_drowning_full_20261116`

The training script normally runs a separate one-epoch, 2%-fraction smoke test first. The current full run used `--skip-smoke-test`, so it does not overwrite the smoke-test checkpoint. The smoke-test weights are in `models/runs/swimming_drowning_smoke_test/weights/`; they are not final weights and must not be reported as a completed model.

Training outputs go under `models/runs/<run-name>/`, including Ultralytics configuration, logs, plots, and (once an epoch saves them) `weights/best.pt` and `weights/last.pt`. On successful completion the training script publishes the full run's best and last checkpoints to `models/best.pt` and `models/last.pt`. It does not publish smoke-test weights there.

To start a new validated run after the current run is finished:

```powershell
python training\train.py --data dataset\swimming_drowning.roboflow.yaml --weights yolov8n.pt --epochs 10 --batch-size 4 --image-size 416 --device cpu
```

The script supports resuming from a saved `last.pt`; do not launch a second training command while a run is already active. For example, after the current process has stopped and its checkpoint exists:

```powershell
python training\train.py --resume --project models\runs --name swimming_drowning_full_20261116
```

The active run status at the time of this handover is shown in the **Project status** section below. Check the log and output directory again before claiming completion.

## Model evaluation

[`training/evaluate.py`](training/evaluate.py) validates the dataset, loads the selected weights, and evaluates only the `test` split. It can write aggregate and per-class **precision**, **recall**, **mAP50**, and **mAP50-95**, plus a confusion matrix and other Ultralytics plots when available. The output is stored in a new directory under `outputs/reports/`.

- **Precision:** among the model's positive predictions, the fraction that are correct.
- **Recall:** among the ground-truth objects, the fraction the model detects.
- **mAP50:** mean average precision using an IoU threshold of 0.50.
- **mAP50-95:** mean AP averaged across IoU thresholds from 0.50 through 0.95.
- **Confusion matrix:** summarizes correct and confused class predictions.
- **Per-class results:** show how metrics differ across Drowning, Person out of water, and Swimming.

No evaluation report was present during this inspection. Therefore all these project metrics are **Pending / Not Available**; no values are estimated or invented.

## Database

The app uses Python's built-in `sqlite3` module and the local database `outputs/swimsafe.db`. The inspected schema is:

- `detections`: `id`, UTC `timestamp`, `source`, `class_id`, `class_name`, `confidence`, JSON-encoded `bbox`, and optional `alert_id`.
- `alerts`: `id`, `timestamp`, `class_id`, `class_name`, `confidence`, JSON-encoded `bbox`, `status`, and `acknowledged`.

The current database contained **0 detection rows and 0 alert rows** at inspection time. Indexes exist on detection timestamp and class. Alert acknowledgement updates the persisted alert row. CSV export includes detection metadata, not image/video content.

## TEACHER DEMONSTRATION GUIDE

### Suggested 5–7 minute sequence

1. Introduce SWIMSAFE AI and its goal: explore AI-assisted visual monitoring, not replace lifeguards.
2. Describe the difficulty of monitoring swimmers and the risks of relying on a model alone.
3. Explain that YOLOv8 detects boxes for three categories: Drowning, Person out of water, and Swimming.
4. Show Overview, explain that counts come from SQLite, and point out current model/training status.
5. On Image Detection, upload an authorized swimming-related image and run actual inference with the selected checkpoint.
6. Explain each bounding box, predicted class, and confidence score; compare original and annotated images.
7. Download the annotated image and show Detection History/Analytics if the demonstration has produced real records.
8. Explain training and evaluation status honestly. Do not present smoke-test weights as a final model or claim metrics before evaluation.
9. State limitations and future improvements, ending with the safety disclaimer.

### Short presentation script

> “This is SWIMSAFE AI, an experimental computer-vision project that explores how object detection could assist aquatic-safety monitoring. It uses YOLOv8 to locate and classify Swimming, Person out of water, and Drowning in an image or processed video. Here I’m uploading an image and running the selected local model. The boxes show predicted locations, and each label has a confidence score; these are model predictions, not proof of an emergency. Video analysis can record detections and raise a possible-drowning alert when a matching prediction persists across frames. The dashboard stores metadata for history and analytics. Our current model-training and evaluation status is shown here, and we do not claim unmeasured accuracy. This prototype can make mistakes and is not a substitute for lifeguards, direct supervision, or emergency services.”

### Likely viva questions

**What is YOLOv8?**  
YOLOv8 is Ultralytics' family of computer-vision models. Its detection variants predict object classes and bounding boxes in an image.

**What is object detection?**  
Object detection identifies what objects appear and where they are, usually using class labels and rectangular boxes.

**How is classification different from object detection?**  
Classification assigns labels to an image (or crop) without locating each object. Object detection predicts both labels and locations.

**What is a confidence score?**  
It is the model's score for a prediction under its learned scoring scheme. It is not a guaranteed probability that an emergency is real.

**What are precision and recall?**  
Precision measures the fraction of positive predictions that are correct. Recall measures the fraction of ground-truth objects found.

**What is mAP?**  
Mean average precision summarizes a detector's precision-recall performance over classes at a specified box-overlap threshold. mAP50 uses 0.50 IoU; mAP50-95 averages thresholds from 0.50 to 0.95.

**Why YOLOv8n?**  
The nano model is a relatively small YOLOv8 variant, which is a practical starting point for CPU-first experimentation. Its smaller size does not guarantee adequate safety performance.

**Why use OpenCV?**  
OpenCV decodes and processes images, video frames, and camera captures, and writes annotated video output.

**Why use Streamlit?**  
Streamlit provides a local Python dashboard for file upload, controls, status, results, and data visualizations without a separate frontend build.

**What is the purpose of the dataset?**  
Its labeled images provide examples used to train and validate the model and a held-out test split for final evaluation.

**What are the limitations?**  
The model may produce false positives or miss an event. Results depend on the dataset, camera angle, lighting, visibility, occlusion, and domain. CPU processing can be slow, and the live page is not continuous monitoring.

**How could the system be improved?**  
Use larger, more diverse and independently reviewed data; evaluate on representative footage; improve temporal tracking; measure alert quality; and only then explore real-time, multi-camera, edge, cloud, or notification deployments with human oversight.

## Limitations

- CPU inference and training can be slow, especially for long or high-resolution videos.
- Dataset coverage, class balance, label quality, and domain shift limit generalization.
- False positives and false negatives are possible; confidence thresholds do not eliminate them.
- Water glare, lighting, occlusion, camera angle, and crowded scenes can degrade detections.
- The lightweight box-overlap alert logic is not a validated person tracker or emergency classifier.
- Camera availability depends on the local device, operating-system permissions, and OpenCV support.
- Continuous live camera monitoring and multi-camera/CCTV integration are not implemented.
- Training and final held-out evaluation may be incomplete; performance must not be assumed.
- Human verification is required; the system cannot guarantee emergency detection.

## Future scope

Potential future enhancements—not completed features—include more diverse datasets and rigorous evaluation, improved temporal action recognition and tracking, real-time CCTV and multi-camera integration, edge deployment, cloud-based monitoring, and carefully designed notification integrations.

## Troubleshooting

| Problem | Suggested check |
|---|---|
| `ModuleNotFoundError` | Activate the project environment and install the listed requirements if needed: `pip install -r requirements.txt`. |
| PyTorch import or DLL error | Confirm the virtual environment's Python and PyTorch wheel are compatible with Windows. Install the Microsoft Visual C++ x64 runtime if the error indicates it is missing. Do not replace the active training environment while training is running. |
| Missing model checkpoint | Check the selected path in the sidebar. A smoke checkpoint is opt-in only; otherwise wait for full training to publish `models\best.pt` or choose an existing compatible full-training checkpoint. |
| Model loads but inference is unavailable | The detector verifies the three expected class categories when loading. Select compatible custom weights and read the displayed error; pretrained COCO weights are not a substitute. |
| Streamlit port conflict | Stop only a Streamlit instance you own, or launch on another port: `python -m streamlit run app.py --server.port 8502`. |
| Camera unavailable | Check OS privacy permissions, close other camera apps, and select the correct camera index in Settings. Camera capture is optional. |
| Video processing error | Try a short MP4 encoded with a codec OpenCV supports. Check that the input can be decoded and that there is disk space for the annotated output. |
| Dataset path error | Run the validator with `dataset\swimming_drowning.roboflow.yaml` and confirm the referenced sibling dataset directory still exists with `train`, `valid`, and `test` image/label folders. |
| PowerShell activation blocked | Use the session-only policy command above or run `.venv\Scripts\python.exe` directly; do not permanently lower execution policy. |

## Project status

Status observed during this handover:

- **Dashboard:** Streamlit is running locally and returned HTTP 200 at `http://localhost:8501`.
- **Regression tests:** all 10 tests passed, including model-artifact priority and explicit smoke-test selection.
- **Dataset:** audit report is valid for 10,140 training, 1,478 validation, and 747 test images.
- **Full training:** a CPU training process is active for `models/runs/swimming_drowning_full_20261116`, configured for 10 epochs, batch 4, and image size 416. At the latest check it was in epoch 2/10 and had produced run-local `weights/best.pt` and `weights/last.pt`. The dashboard prefers this full-run checkpoint to the smoke-test weights. Training was not stopped, restarted, or duplicated.
- **Smoke test:** `models/runs/swimming_drowning_smoke_test/weights/best.pt` and `last.pt` exist. They are smoke-test weights only, not a final model.
- **Inference check:** an actual test-split image was run through the active full-run checkpoint at confidence 0.35 and image size 416. It loaded with the expected classes and returned 2 `Swimming` detections. This checks checkpoint loading and the inference path only; the run is incomplete, and these predictions are not a quality measure or held-out metric.
- **Final model/evaluation:** no completed, published final checkpoint (`models/best.pt`) or held-out test evaluation report was present at inspection. Precision, recall, mAP, confusion matrix, and per-class evaluation remain **Pending / Not Available**.
- **SQLite:** 0 detections and 0 alerts were present at inspection.

Training may advance after this snapshot. Inspect the active run's log and checkpoint files again before describing its final state.

## Quick commands

```powershell
cd C:\Users\Lenovo\Desktop\mini_project
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
python -m unittest discover -s tests -v
python training\validate_dataset.py --data dataset\swimming_drowning.roboflow.yaml
```
