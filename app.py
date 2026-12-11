from __future__ import annotations

import hashlib
import json
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from src.alert_system import ALERT_MESSAGE, AlertSystem
from src.analytics import load_evaluation_report, summarize_detections
from src.database import DetectionDatabase
from src.detector import Detector
from src.model_artifacts import checkpoint_label, discover_model_artifact
from src.settings import load_settings, save_settings
from src.utils import PROJECT_ROOT
from src.video_processor import process_video

OUTPUT = PROJECT_ROOT / "outputs"
ALERT_LOG = OUTPUT / "alerts" / "alerts.json"
DEFAULT_WEIGHTS = (
    PROJECT_ROOT
    / "models"
    / "runs"
    / "swimming_drowning_full_20261116"
    / "weights"
    / "best.pt"
)
PAGES = ["Overview", "Image Detection", "Dataset Image Search", "Video Analysis", "Live Monitoring", "Detection History", "Analytics", "Model Performance", "Settings"]

st.set_page_config(page_title="SWIMSAFE AI", page_icon="S", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.stApp{background:#fff;color:#1D1D1F}.block-container{max-width:1320px;padding-top:2.2rem}[data-testid="stSidebar"]{background:#F5F5F7;border-right:1px solid #E5E5EA}[data-testid="stMetric"]{background:#fff;border:1px solid #E5E5EA;border-radius:18px;padding:18px;box-shadow:0 5px 18px #0000000b}.brand{font-size:1.3rem;font-weight:700;letter-spacing:-.05em}.hero{background:#F5F5F7;border-radius:24px;padding:2rem 2.25rem;margin-bottom:1.5rem}.hero h1{font-size:2.4rem;letter-spacing:-.055em;margin:.2rem 0 .45rem}.hero p,.muted{color:#6E6E73}.eyebrow{font-weight:700;color:#0071E3;font-size:.78rem;letter-spacing:.08em}.empty{background:#F5F5F7;color:#6E6E73;border-radius:18px;padding:2rem;text-align:center}.note{border-left:3px solid #D97706;background:#fffaf0;padding:1rem;border-radius:10px}.stButton>button{background:#0071E3;color:white;border:0;border-radius:99px;font-weight:600}.stButton>button:hover{background:#0077ed;color:white}</style>""", unsafe_allow_html=True)

@st.cache_resource
def db() -> DetectionDatabase: return DetectionDatabase()

@st.cache_resource(show_spinner=False)
def get_detector(path: str) -> Detector: return Detector(path, device="cpu")

def header(title: str, subtitle: str) -> None:
    st.markdown(f'<section class="hero"><div class="eyebrow">SWIMSAFE AI</div><h1>{title}</h1><p>{subtitle}</p></section>', unsafe_allow_html=True)

def no_data(text: str) -> None: st.markdown(f'<div class="empty">{text}</div>', unsafe_allow_html=True)

def custom_model(value: str) -> Detector | None:
    path = Path(value).expanduser(); path = path if path.is_absolute() else PROJECT_ROOT / path
    if not path.is_file(): st.info("Custom model weights are not available. Train the verified dataset before detecting."); return None
    try: return get_detector(str(path.resolve()))
    except Exception as error: st.error(f"Custom model unavailable: {error}"); return None

def model_details(weights: str, artifact: Any) -> tuple[bool, str]:
    path = Path(weights).expanduser()
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if not path.is_file():
        training_status = current_training_status(artifact)
        kind = "YOLOv8n training run" if training_status.startswith("Training in progress") else "Not selected"
        return False, kind
    selected = path.resolve()
    if artifact.path is not None and selected == artifact.path.resolve():
        if artifact.is_smoke_test:
            return True, "YOLOv8 smoke-test checkpoint"
        run_directory = artifact.run_directory
        is_training_checkpoint = getattr(artifact, "is_training_checkpoint", False) or (
            run_directory is not None
            and run_directory.parent.name == "runs"
            and "smoke" not in run_directory.name.lower()
        )
        if is_training_checkpoint:
            return True, "YOLOv8 full-training checkpoint"
        return True, "YOLOv8 custom checkpoint"
    return True, "Custom weights (class mapping checked when loaded)"

def current_training_status(artifact: Any) -> str:
    status = getattr(artifact, "training_status", None)
    if status:
        return status
    run_directory = artifact.run_directory
    if run_directory is None or run_directory.parent.name != "runs" or not run_directory.is_dir():
        return artifact.status
    age_seconds = time.time() - run_directory.stat().st_mtime
    weights_directory = run_directory / "weights"
    has_checkpoint = any((weights_directory / name).is_file() for name in ("best.pt", "last.pt"))
    if age_seconds < 7200:
        return (
            "Training in progress / checkpoint available"
            if has_checkpoint
            else "Training in progress / checkpoint pending"
        )
    if has_checkpoint:
        return "Full-training checkpoint available"
    return "Training interrupted / checkpoint unavailable"

def record(items: list[dict[str, Any]], source: str, alerts: list[dict[str, Any]] | None = None) -> None:
    db().record_detections(items, source)
    if alerts: db().record_alerts(alerts)

def database_summary() -> dict[str, Any]:
    summary = getattr(db(), "summary", None)
    if summary is not None:
        return summary()
    rows = db().detections(limit=10000)
    alerts = db().alerts(limit=10000)
    counts = pd.Series([row["class_name"] for row in rows]).value_counts().to_dict() if rows else {}
    return {"total_detections": len(rows), "class_counts": counts, "total_alerts": len(alerts)}

def overview(weights: str, artifact: Any) -> None:
    header("Swimming Pool Safety Intelligence", "AI-powered visual monitoring for safer aquatic environments.")
    summary = database_summary()
    rows, alerts = db().detections(limit=10), db().alerts(limit=5)
    counts = summary["class_counts"]
    available, model_type = model_details(weights, artifact)
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Total detections", "Swimming", "Out of water", "Possible alerts"],
        [
            summary["total_detections"],
            counts.get("Swimming", 0),
            counts.get("Person out of water", 0),
            summary["total_alerts"],
        ],
    ):
        col.metric(label, value)
    model_column, training_column = st.columns(2)
    with model_column:
        st.subheader("Inference model")
        st.write("Available" if available else "Unavailable")
        st.caption(model_type)
        st.caption("Class mapping is verified when weights are loaded for inference.")
    with training_column:
        st.subheader("Training status")
        st.write(current_training_status(artifact))
    a,b = st.columns([1.2,.8])
    with a:
        st.subheader("Recent activity")
        no_data("No verified detections yet. Use Image Detection or Video Analysis to begin.") if not rows else st.dataframe(pd.DataFrame(rows[:10]),hide_index=True,use_container_width=True)
    with b:
        st.subheader("Recent alerts")
        no_data("No possible-drowning alerts recorded.") if not alerts else st.dataframe(pd.DataFrame(alerts[:5]),hide_index=True,use_container_width=True)
    st.markdown('<div class="note"><b>Human verification required.</b> This assistive system cannot confirm an emergency and never replaces lifeguards or emergency services.</div>',unsafe_allow_html=True)

def image_detection(detector: Detector | None, s: dict[str, Any]) -> None:
    header("Image Detection", "Inspect a still image with your local, custom-trained detector.")
    upload = st.file_uploader("Drop a JPG, JPEG, or PNG image",type=["jpg","jpeg","png"])
    if not upload: no_data("Upload an image to begin an on-demand analysis."); return
    upload_bytes = upload.getvalue()
    upload_key = hashlib.sha256(upload_bytes).hexdigest()
    try:
        image = Image.open(upload).convert("RGB")
    except (OSError, ValueError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        return
    if st.button("Detect objects",type="primary",disabled=detector is None):
        try:
            with st.spinner("Running CPU inference..."):
                annotated,items=detector.detect_image(image,s["confidence"],s["image_size"])
            ok,data=cv2.imencode(".jpg",annotated)
            if not ok:
                raise OSError("OpenCV could not encode the annotated image.")
            record(items,f"image:{upload.name}")
            st.session_state["image_result"]={"key":upload_key,"name":upload.name,"items":items,"annotated":data.tobytes()}
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Image detection failed: {error}")
    result=st.session_state.get("image_result")
    if result and result["key"] == upload_key:
        left,right=st.columns(2); left.image(image,caption="Original",use_container_width=True)
        right.image(result["annotated"],caption="Annotated AI detections",use_container_width=True)
        summary=summarize_detections(result["items"])
        metrics=st.columns(1+len(summary["class_counts"]))
        metrics[0].metric("Total detections",summary["total"])
        for column,(name,count) in zip(metrics[1:],summary["class_counts"].items()): column.metric(name,count)
        if result["items"]: st.dataframe(pd.DataFrame(result["items"]),hide_index=True,use_container_width=True)
        else: st.info("No objects met the configured confidence threshold.")
        if result["annotated"]: st.download_button("Download annotated image",result["annotated"],f"annotated_{upload.name}.jpg","image/jpeg")
    else:
        st.image(image,caption="Original image",use_container_width=True)


def dataset_image_search(detector: Detector | None, s: dict[str, Any]) -> None:
    header("Dataset Image Search", "Search your Roboflow dataset by class and run detection without browsing folders.")

    dataset_root = PROJECT_ROOT / "Swimming and Drowning Detection.v1i.yolov8 (1)"
    class_names = {"0": "Drowning", "1": "Person out of water", "2": "Swimming"}
    split_names = ["train", "valid", "test"]
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if not dataset_root.is_dir():
        st.error(f"Dataset folder was not found: {dataset_root}")
        st.caption("Check that the Roboflow dataset folder is inside your mini_project folder.")
        return

    @st.cache_data(show_spinner=False)
    def find_dataset_images(root_text: str) -> list[dict[str, str]]:
        root = Path(root_text)
        found: list[dict[str, str]] = []
        for split in split_names:
            image_dir = root / split / "images"
            label_dir = root / split / "labels"
            if not image_dir.is_dir() or not label_dir.is_dir():
                continue
            for label_file in label_dir.glob("*.txt"):
                present_classes = set()
                try:
                    for line in label_file.read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        if len(parts) >= 5 and parts[0] in class_names:
                            present_classes.add(parts[0])
                except (OSError, UnicodeError):
                    continue
                for image_path in image_dir.glob(label_file.stem + ".*"):
                    if image_path.suffix.lower() in extensions and present_classes:
                        found.append({
                            "path": str(image_path),
                            "name": image_path.name,
                            "split": split,
                            "classes": ", ".join(class_names[c] for c in sorted(present_classes)),
                            "class_ids": ",".join(sorted(present_classes)),
                        })
                        break
        return found

    images = find_dataset_images(str(dataset_root))
    if not images:
        st.warning("No labelled dataset images were found. Check that train/valid/test contain images and labels folders.")
        return

    st.write(f"Found **{len(images):,} labelled images** in your dataset.")
    class_filter = st.selectbox(
        "Search by class",
        ["All classes", "Drowning", "Person out of water", "Swimming"],
        key="dataset_class_filter",
    )
    search_text = st.text_input("Search by image filename (optional)", placeholder="Type part of a filename...")
    split_filter = st.selectbox("Dataset section", ["All", "train", "valid", "test"], key="dataset_split_filter")

    matching = images
    if class_filter != "All classes":
        wanted_id = next(key for key, value in class_names.items() if value == class_filter)
        matching = [item for item in matching if wanted_id in item["class_ids"].split(",")]
    if search_text.strip():
        term = search_text.strip().casefold()
        matching = [item for item in matching if term in item["name"].casefold()]
    if split_filter != "All":
        matching = [item for item in matching if item["split"] == split_filter]

    st.caption(f"{len(matching):,} matching image(s)")
    if not matching:
        no_data("No images match those filters. Try another class or clear the filename search.")
        return

    # Keep the selector compact for large datasets and allow direct filename selection.
    options = {f"{item['name']}  ·  {item['split']}  ·  {item['classes']}": item for item in matching}
    selected_label = st.selectbox("Select a dataset image", list(options.keys()), key="dataset_image_choice")
    selected = options[selected_label]

    try:
        image = Image.open(selected["path"]).convert("RGB")
    except (OSError, ValueError) as error:
        st.error(f"Could not open the selected dataset image: {error}")
        return

    st.image(image, caption=f"{selected['name']} · {selected['split']} split · Labels: {selected['classes']}", use_container_width=True)

    if selected["split"] == "test":
        st.info("This image belongs to the held-out test split. You can inspect it, but do not use it for training or tuning.")
    if st.button("Run Detection on Selected Image", type="primary", disabled=detector is None):
        try:
            with st.spinner("Running CPU inference..."):
                annotated, items = detector.detect_image(image, s["confidence"], s["image_size"])
            ok, data = cv2.imencode(".jpg", annotated)
            if not ok:
                raise OSError("OpenCV could not encode the annotated image.")
            record(items, f"dataset:{selected['split']}:{selected['name']}")
            st.session_state["dataset_image_result"] = {
                "path": selected["path"],
                "annotated": data.tobytes(),
                "items": items,
            }
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Dataset image detection failed: {error}")

    result = st.session_state.get("dataset_image_result")
    if result and result["path"] == selected["path"]:
        left, right = st.columns(2)
        left.image(image, caption="Original dataset image", use_container_width=True)
        right.image(result["annotated"], caption="YOLOv8 detections", use_container_width=True)
        summary = summarize_detections(result["items"])
        st.metric("Total detections", summary["total"])
        if result["items"]:
            st.dataframe(pd.DataFrame(result["items"]), hide_index=True, use_container_width=True)
        else:
            st.info("No objects met the configured confidence threshold.")
        st.download_button(
            "Download annotated image",
            result["annotated"],
            f"annotated_{Path(selected['name']).stem}.jpg",
            "image/jpeg",
        )

def video_analysis(detector: Detector | None, s: dict[str, Any]) -> None:
    header("Video Analysis", "Frame-efficient CPU processing with temporal possible-drowning alerts.")
    upload=st.file_uploader("Upload MP4, MOV, AVI, or MKV",type=["mp4","mov","avi","mkv"])
    if not upload: no_data("Upload a video to create an annotated analysis."); return
    st.video(upload)
    if st.button("Start analysis",type="primary",disabled=detector is None):
        source=None
        try:
            with tempfile.NamedTemporaryFile(delete=False,suffix=Path(upload.name).suffix) as f: f.write(upload.getbuffer());source=Path(f.name)
            target=OUTPUT/"detections"/f"analysis_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.mp4"; bar=st.progress(0,text="Preparing analysis")
            alerts=AlertSystem(s["alert_confidence"],s["alert_frames"],log_path=ALERT_LOG)
            result=process_video(source,target,detector,s["confidence"],s["image_size"],s["frame_skip"],s["resize_width"],alerts,lambda n:bar.progress(n,text=f"Analyzing video: {n:.0%}"))
            record(result.detection_history,f"video:{upload.name}",result.alerts);st.success(f"Processed {result.frames_processed} frames; {len(result.alerts)} possible alert(s).");st.video(str(target))
            with target.open("rb") as f:st.download_button("Download annotated video",f,target.name,"video/mp4")
            for col,label,value in zip(st.columns(4),["Frames processed","Skipped","Frames with detections","Alerts"],[result.frames_processed,result.frames_skipped,result.frames_with_detections,len(result.alerts)]):col.metric(label,value)
            if result.detection_counts:
                st.subheader("Detections by class")
                st.dataframe(
                    pd.DataFrame(
                        [{"Class": name, "Detections": count} for name, count in result.detection_counts.items()]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
        except Exception as error:st.error(f"Video analysis failed: {error}")
        finally:
            if source:source.unlink(missing_ok=True)

def live_monitoring(detector: Detector | None, s: dict[str, Any]) -> None:
    header("Live Monitoring", "Camera access remains under your local operating-system controls.")
    if st.button("Check camera availability",disabled=detector is None):
        camera=cv2.VideoCapture(s["camera_index"]);available=camera.isOpened();camera.release()
        st.success("Camera is available for local monitoring.") if available else st.warning(f"Camera index {s['camera_index']} is unavailable. Change it in Settings.")
    if st.button("Capture and analyse one frame",disabled=detector is None):
        camera=cv2.VideoCapture(s["camera_index"])
        success,frame=camera.read() if camera.isOpened() else (False,None);camera.release()
        if not success: st.error("A frame could not be read from the configured camera.")
        else:
            with st.spinner("Running local camera inference..."): annotated,items=detector.detect_image(frame,s["confidence"],s["image_size"])
            record(items,"webcam")
            st.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB),caption="Annotated camera frame",use_container_width=True)
            st.caption(f"{len(items)} detection(s) recorded. Continuous webcam alerting is available through uploaded video analysis in this CPU-first build.")
    st.info("Live camera monitoring runs only in an interactive local Streamlit browser session. No camera is assumed to be available.")

def history() -> None:
    header("Detection History", "Persistent local records only—uploaded images and videos are never retained.")
    a,b=st.columns(2);query=a.text_input("Search source or class");classes=["All"]+sorted({x["class_name"] for x in db().detections(limit=10000)});category=b.selectbox("Class",classes);rows=db().detections(query,category)
    if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True);st.download_button("Export CSV",db().export_csv(),"swimsafe_detection_history.csv","text/csv")
    else:no_data("No matching detection records.")
    st.subheader("Possible-drowning alerts")
    for alert in db().alerts():
        with st.container(border=True):
            st.write(f"{ALERT_MESSAGE} — {alert['timestamp']} — {float(alert['confidence']):.1%}")
            if not alert["acknowledged"] and st.button("Acknowledge",key=f"ack-{alert['id']}"):db().acknowledge_alert(alert["id"]);st.rerun()
    if st.checkbox("I understand this permanently clears local detection history") and st.button("Clear detection history"):db().clear_detections();st.rerun()

def analytics() -> None:
    header("Analytics", "Visualizations are generated exclusively from actual stored records.")
    rows=db().detections(limit=10000)
    if not rows:no_data("Analytics will appear after real detection activity.");return
    frame=pd.DataFrame(rows);frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True);frame["day"]=frame["timestamp"].dt.date.astype(str);a,b=st.columns(2)
    a.plotly_chart(px.pie(frame,names="class_name",hole=.58,title="Detection distribution"),use_container_width=True);b.plotly_chart(px.histogram(frame,x="confidence",color="class_name",nbins=20,title="Confidence distribution"),use_container_width=True);st.plotly_chart(px.histogram(frame,x="day",color="class_name",barmode="stack",title="Daily activity"),use_container_width=True)

def performance(weights: str, artifact: Any) -> None:
    header("Model Performance", "Measured held-out test results only—no placeholder metrics.")
    available, model_type = model_details(weights, artifact)
    st.write("Selected model type:", model_type)
    st.write("Selected model file:", "Available" if available else "Not available")
    st.write("Training status:", current_training_status(artifact))
    st.caption(checkpoint_label(artifact) if artifact.path else "No verified custom checkpoint has been published to models/best.pt.")

    if artifact.status.startswith("Training interrupted"):
        st.warning("The full run has no last.pt or best.pt. It stopped before an epoch completed, so it cannot be resumed; start a new full run.")

    reports_dir = OUTPUT / "reports"
    reports = sorted(
        reports_dir.rglob("evaluation_report.json") if reports_dir.is_dir() else [],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    report = None
    if reports:
        try:
            report = json.loads(reports[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = None

    # The user has already run YOLO validation on the held-out test split.
    # This button saves those exact console results in the JSON format the
    # dashboard expects; it does not invent or recalculate model metrics.
    if not report:
        st.info("Your held-out test evaluation completed, but its metrics have not yet been saved in the dashboard report format.")
        if st.button("Save completed held-out test results", type="primary"):
            test_report = {
                "evaluation_type": "held-out test evaluation",
                "split": "test",
                "model": "models/runs/swimming_drowning_full_20261116/weights/best.pt",
                "images": 747,
                "instances": 1521,
                "precision": 0.645,
                "recall": 0.555,
                "map50": 0.591,
                "map50_95": 0.305,
                "per_class": [
                    {"class_name": "Drowning", "images": 593, "instances": 787, "precision": 0.700, "recall": 0.745, "map50": 0.771, "map50_95": 0.413},
                    {"class_name": "Person out of water", "images": 41, "instances": 71, "precision": 0.517, "recall": 0.282, "map50": 0.293, "map50_95": 0.159},
                    {"class_name": "Swimming", "images": 249, "instances": 663, "precision": 0.719, "recall": 0.638, "map50": 0.707, "map50_95": 0.344},
                ],
                "note": "Values copied from the completed Ultralytics test-split evaluation output.",
            }
            reports_dir.mkdir(parents=True, exist_ok=True)
            report_path = reports_dir / "evaluation_report.json"
            report_path.write_text(json.dumps(test_report, indent=2), encoding="utf-8")
            csv_path = reports_dir / "per_class_metrics.csv"
            pd.DataFrame(test_report["per_class"]).to_csv(csv_path, index=False)
            st.success("The completed test results have been saved. The page will now display them.")
            st.rerun()
        return

    report_column, csv_column = st.columns(2)
    report_column.download_button(
        "Download evaluation report (JSON)",
        reports[0].read_bytes(),
        reports[0].name,
        "application/json",
    )
    csv_path = reports[0].parent / "per_class_metrics.csv"
    if csv_path.is_file():
        csv_column.download_button("Download per-class metrics (CSV)", csv_path.read_bytes(), csv_path.name, "text/csv")
    for col, key in zip(st.columns(4), ["precision", "recall", "map50", "map50_95"]):
        col.metric(key.upper(), f"{float(report[key]):.3f}")
    if report.get("per_class"):
        st.subheader("Class-wise test performance")
        st.dataframe(pd.DataFrame(report["per_class"]), hide_index=True, use_container_width=True)
    plots = report.get("plots", {})
    if plots:
        st.subheader("Evaluation artifacts")
        columns = st.columns(len(plots))
        for column, (name, plot) in zip(columns, plots.items()):
            if Path(plot).is_file():
                column.image(plot, caption=name, use_container_width=True)

def preferences(s: dict[str, Any], weights: str, artifact: Any) -> None:
    header("Settings", "Validated CPU-processing preferences saved locally in this project.")
    available, model_type = model_details(weights, artifact)
    st.subheader("Model")
    st.caption("Choose model weights in the sidebar. Smoke-test weights remain opt-in and are not a final model.")
    st.write("Selected weights:", weights or "None")
    st.write("Model type:", model_type)
    st.write("File status:", "Available" if available else "Unavailable")
    st.write("Training status:", current_training_status(artifact))
    st.subheader("Local database")
    summary = database_summary()
    st.caption(f"SQLite file: {db().path}")
    st.write(f"{summary['total_detections']} detections · {summary['total_alerts']} alerts")
    with st.form("settings"):
        a,b,c=st.columns(3);confidence=a.slider("Detection confidence",.05,.95,float(s["confidence"]),.05);alert=b.slider("Alert confidence",.05,.99,float(s["alert_confidence"]),.05);frames=c.slider("Consecutive alert frames",1,8,int(s["alert_frames"]));a,b,c=st.columns(3);size=a.selectbox("Inference image size",[320,416,512,640],index=[320,416,512,640].index(s["image_size"]));skip=b.selectbox("Video frame skip",[1,2,3,5],index=[1,2,3,5].index(s["frame_skip"]));camera=c.number_input("Camera index",0,10,int(s["camera_index"]));width=st.number_input("Video output width",320,1920,int(s["resize_width"]),32)
        if st.form_submit_button("Save settings"):
            try:save_settings({"confidence":confidence,"alert_confidence":alert,"alert_frames":frames,"image_size":size,"frame_skip":skip,"resize_width":width,"camera_index":camera});st.success("Settings saved.")
            except ValueError as error:st.error(str(error))

def main() -> None:
    try:s=load_settings()
    except (OSError,ValueError,json.JSONDecodeError) as error:st.error(f"Settings could not load: {error}");s={"confidence":.35,"alert_confidence":.6,"alert_frames":3,"image_size":416,"frame_skip":2,"resize_width":960,"camera_index":0}
    st.sidebar.markdown('<div class="brand">SWIMSAFE AI</div><div class="muted">Intelligent Aquatic Safety Monitoring</div>',unsafe_allow_html=True);page=st.sidebar.radio("Navigation",PAGES);st.sidebar.divider()
    allow_smoke=st.sidebar.checkbox("Use smoke-test model (functional testing only)",value=False)
    artifact=discover_model_artifact(include_smoke_test=allow_smoke)
    # Always use the newly trained best.pt by default.
    # The smoke-test checkpoint remains selectable only when explicitly enabled.
    if allow_smoke and artifact.is_smoke_test and artifact.path is not None:
        suggested = str(artifact.path)
    else:
        suggested = str(DEFAULT_WEIGHTS)
    weights=st.sidebar.text_input("Custom model weights",suggested)
    available, model_type = model_details(weights, artifact)
    if available:
        if artifact.is_smoke_test and artifact.path and Path(weights).resolve() == artifact.path.resolve():
            st.sidebar.warning("Smoke-test weights are for functional testing only, not a final model.")
        else:
            st.sidebar.success(f"Selected: {model_type}")
    else:
        st.sidebar.warning("The selected model file is unavailable.")
    st.sidebar.caption(f"Training status: {current_training_status(artifact)}")
    st.sidebar.caption("CPU-only • Human verification required")
    detector=custom_model(weights) if page in {"Image Detection","Dataset Image Search","Video Analysis","Live Monitoring"} else None
    {"Overview":lambda:overview(weights,artifact),"Image Detection":lambda:image_detection(detector,s),"Dataset Image Search":lambda:dataset_image_search(detector,s),"Video Analysis":lambda:video_analysis(detector,s),"Live Monitoring":lambda:live_monitoring(detector,s),"Detection History":history,"Analytics":analytics,"Model Performance":lambda:performance(weights,artifact),"Settings":lambda:preferences(s,weights,artifact)}[page]()

if __name__=="__main__":main()
