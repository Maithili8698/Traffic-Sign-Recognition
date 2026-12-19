"""SignSight web app for training a GTSRB traffic sign classifier."""
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
import queue
import sys
import threading
from uuid import uuid4

import streamlit as st
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import image_transform
from model import TrafficSignCNN
from train import train_model

CHECKPOINT = ROOT / "models" / "traffic_sign_cnn.pth"
GALLERY = ROOT / "outputs" / "gallery" / "local"
MASCOT = ROOT / "assets" / "signsight_mascot.svg"
TRAIN_IMAGES = ROOT / "dataset" / "raw" / "GTSRB_Final_Training_Images" / "GTSRB" / "Final_Training" / "Images"
CLASSES = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 tons", "Right-of-way at the next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing", "Beware of ice/snow",
    "Wild animals crossing", "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing", "End of no passing for vehicles over 3.5 tons",
]
SAMPLES = {"Stop": 14, "Yield": 13, "Speed limit - 30 km/h": 1, "No entry": 17, "Road work": 25}


def gallery_records():
    rows = []
    if not GALLERY.is_dir():
        return rows
    for path in GALLERY.glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            image = GALLERY / Path(row["image_file"]).name
            if image.is_file():
                row["image_path"] = image
                rows.append(row)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(rows, key=lambda r: r.get("created_at", ""), reverse=True)


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = TrafficSignCNN(num_classes=checkpoint.get("num_classes", 43)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


def predict(image, source, save_name=None):
    model, device = get_model()
    tensor = image_transform()(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0]
    scores, indices = probs.topk(5)
    result = {"source": source, "scores": scores.cpu().tolist(), "classes": indices.cpu().tolist()}
    if save_name:
        GALLERY.mkdir(parents=True, exist_ok=True)
        item_id = uuid4().hex
        filename = item_id + ".jpg"
        saved = image.copy().convert("RGB")
        saved.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        saved.save(GALLERY / filename, "JPEG", quality=88, optimize=True)
        row = {
            "id": item_id,
            "image_file": filename,
            "original_name": Path(save_name).name,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "predicted_class": int(result["classes"][0]),
            "confidence": float(result["scores"][0]),
            "top_predictions": [
                {"class_id": int(c), "score": float(s)}
                for c, s in zip(result["classes"], result["scores"])
            ],
        }
        temp = GALLERY / (item_id + ".tmp")
        temp.write_text(json.dumps(row, indent=2), encoding="utf-8")
        temp.replace(GALLERY / (item_id + ".json"))
        result["saved"] = True
    st.session_state.prediction_result = result


def show_result(key):
    result = st.session_state.get("prediction_result", {})
    if result.get("source") != key:
        return
    top = result["classes"][0]
    with st.container(border=True):
        col, conf = st.columns([1.5, 1], vertical_alignment="center")
        with col:
            st.caption("THE MODEL PREDICTS")
            st.subheader(CLASSES[top], icon=":material/check_circle:")
        with conf:
            st.metric("Confidence", f"{result['scores'][0]:.1%}")
        if result.get("saved"):
            st.success("Saved to your prediction gallery.", icon=":material/photo_library:")
            st.page_link(PAGES["gallery"], label="Open gallery", icon=":material/arrow_forward:")
        st.write("Other likely matches")
        for cid, score in zip(result["classes"][1:], result["scores"][1:]):
            st.progress(score, text=f"{CLASSES[cid]} - {score:.1%}")
        st.caption("Confidence is the model's estimate and does not guarantee correctness.")


def start_training(epochs, batch, rate):
    events = queue.Queue()
    state = {"events": events, "running": True, "error": None, "last": None}

    def work():
        try:
            train_model(epochs=epochs, batch_size=batch, learning_rate=rate, callback=events.put)
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            state["running"] = False

    state["thread"] = threading.Thread(target=work, daemon=True)
    st.session_state.training_state = state
    state["thread"].start()


def sample_path(class_id):
    folder = TRAIN_IMAGES / f"{class_id:05d}"
    files = sorted(folder.glob("*.ppm")) if folder.is_dir() else []
    return files[len(files) // 2] if files else None


def render_home():
    with st.container(key="home_content"):
        with st.container(border=True, key="home_hero"):
            text, art = st.columns([1.35, 0.85], vertical_alignment="center")
            with text:
                st.caption("COMPUTER VISION  |  GTSRB")
                st.title("Understand every sign on the road.")
                st.write("Explore a hands-on project that turns a traffic sign image into a clear CNN prediction.")
                st.badge("43 traffic sign classes", icon=":material/category:", color="blue")
                st.page_link(PAGES["try"], label="Give it a try", icon=":material/arrow_forward:")
            with art:
                if MASCOT.is_file():
                    st.image(str(MASCOT), width="stretch", alt="SignSight traffic sign mascot")

    st.space("medium")
    st.header("How SignSight works")
    st.write("A simple path from an image to an understandable result.")
    cols = st.columns(3, gap="medium")
    cards = [
        ("01  Choose an image", ":material/add_photo_alternate:", "Upload a clear sign photo or start with one of the GTSRB examples."),
        ("02  Get a prediction", ":material/neurology:", "The CNN estimates a category and shows its confidence and other likely matches."),
        ("03  Review the result", ":material/photo_library:", "Uploaded predictions are saved in your local gallery for later."),
    ]
    for col, (title, icon, description) in zip(cols, cards):
        with col, st.container(border=True, key=f"home_step_{title[:2]}"):
            st.subheader(title, icon=icon)
            st.write(description)

    st.space("medium")
    with st.container(border=True, key="home_about_panel"):
        story, facts = st.columns([1.55, 0.85], gap="large", vertical_alignment="center")
        with story:
            st.caption("THE IDEA")
            st.header("Why this project exists")
            st.write("Computer vision can feel abstract when it is only equations and training logs. SignSight makes it tangible: an image goes in, a CNN extracts visual patterns, and a traffic sign prediction comes out.")
            st.write("Along the way, explore image preprocessing, convolution, model evaluation, and deployment.")
            st.page_link(PAGES["project"], label="Read the project story", icon=":material/menu_book:")
        with facts:
            st.metric("Recognized categories", "43")
            st.metric("Dataset", "GTSRB")
            st.caption("This classifier labels an image containing a sign. It does not locate signs in a full road scene.")

    st.space("medium")
    st.header("Your recent predictions")
    st.write("A quick look at the images you have classified.")
    recent = gallery_records()[:3]
    if recent:
        cols = st.columns(3, gap="medium")
        for col, row in zip(cols, recent):
            cid = row.get("predicted_class", -1)
            if 0 <= cid < len(CLASSES):
                with col:
                    st.image(str(row["image_path"]), width="stretch", alt=CLASSES[cid])
                    st.subheader(CLASSES[cid])
        st.page_link(PAGES["gallery"], label="View all predictions", icon=":material/arrow_forward:")
    else:
        with st.container(border=True, key="home_empty_gallery"):
            empty_copy, empty_action = st.columns([2, 1], vertical_alignment="center")
            with empty_copy:
                st.subheader("Your gallery is ready for its first sign")
                st.write("Upload an image and run a prediction. Your saved result will appear here.")
            with empty_action:
                st.page_link(PAGES["try"], label="Classify an image", icon=":material/arrow_forward:")


def render_try():
    upload, sample = st.columns([1.15, 0.85], vertical_alignment="top")
    with upload, st.container(border=True):
        st.subheader("Upload your image", icon=":material/add_photo_alternate:")
        st.caption("Best results come from a clear, close-up photo of one sign.")
        file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "ppm"])
        if file:
            try:
                data = file.getvalue()
                key = hashlib.sha256(data).hexdigest()
                image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
                st.image(image, width="stretch", alt="Uploaded traffic sign")
                if CHECKPOINT.is_file():
                    if st.button("Predict this sign", type="primary", icon=":material/search:"):
                        with st.spinner("Reading the sign..."):
                            predict(image, key, file.name)
                    show_result(key)
                else:
                    st.info("Train the model before classifying an image.")
            except Exception as exc:
                st.error(f"Could not read or classify this image: {exc}")
    with sample, st.container(border=True):
        st.subheader("Try a sample", icon=":material/auto_awesome:")
        name = st.selectbox("Sample sign", list(SAMPLES))
        path = sample_path(SAMPLES[name])
        if path:
            with Image.open(path) as fp:
                image = fp.convert("RGB")
            st.image(image, caption=name, width="stretch", alt=f"GTSRB sample: {name}")
            key = f"sample:{SAMPLES[name]}"
            if CHECKPOINT.is_file() and st.button("Predict this sample", icon=":material/arrow_forward:"):
                with st.spinner("Reading the sign..."):
                    predict(image, key)
            elif not CHECKPOINT.is_file():
                st.info("Train the model to try a sample prediction.")
            show_result(key)
        else:
            st.warning("Sample images were not found under dataset/raw.")


def render_gallery():
    st.header("Your prediction gallery", icon=":material/photo_library:")
    rows = gallery_records()
    st.caption("Uploaded images and predictions stay on this computer.")
    if not rows:
        st.info("Your gallery is ready for its first prediction.")
        return
    options = sorted({CLASSES[r["predicted_class"]] for r in rows if 0 <= r.get("predicted_class", -1) < len(CLASSES)})
    filt, search = st.columns([1, 2])
    with filt:
        chosen = st.selectbox("Filter by prediction", ["All signs"] + options)
    with search:
        term = st.text_input("Search saved images", placeholder="Image name or sign")
    if chosen != "All signs":
        rows = [r for r in rows if CLASSES[r.get("predicted_class", 0)] == chosen]
    if term:
        q = term.casefold()
        rows = [r for r in rows if q in r.get("original_name", "").casefold() or q in CLASSES[r.get("predicted_class", 0)].casefold()]
    st.caption(f"Showing {len(rows)} saved predictions")
    cols = st.columns(3, gap="medium")
    for i, row in enumerate(rows):
        cid = row.get("predicted_class", -1)
        if not 0 <= cid < len(CLASSES):
            continue
        with cols[i % 3], st.container(border=True):
            st.image(str(row["image_path"]), width="stretch", alt=CLASSES[cid])
            st.subheader(CLASSES[cid])
            st.metric("Confidence", f"{row.get('confidence', 0):.1%}")
            st.caption(row.get("original_name", "Uploaded image"))
            with st.expander("View top predictions"):
                for item in row.get("top_predictions", []):
                    c = item.get("class_id", -1)
                    if 0 <= c < len(CLASSES):
                        st.progress(item.get("score", 0), text=f"{CLASSES[c]} - {item.get('score', 0):.1%}")


def render_project():
    st.caption("THE PROJECT")
    st.title("Why we made SignSight")
    st.write("SignSight makes computer vision easier to explore. A CNN learns image patterns and chooses one of 43 traffic sign categories.")
    st.space("small")
    cols = st.columns(3, gap="medium")
    cards = [
        ("Learn by seeing", ":material/school:", "Connect image preprocessing and convolution layers with real predictions."),
        ("Try real examples", ":material/photo_camera:", "Upload a sign image, inspect likely matches, and save results to your gallery."),
        ("Understand the limits", ":material/info:", "This model classifies sign images; it does not locate signs in a full road scene."),
    ]
    for col, (title, icon, copy) in zip(cols, cards):
        with col, st.container(border=True, key=f"project_card_{title.lower().replace(' ', '_')}"):
            st.subheader(title, icon=icon)
            st.write(copy)
    st.space("medium")
    with st.container(border=True, key="project_pipeline"):
        st.subheader("From pixels to a prediction")
        st.write("The app resizes and normalizes an image, passes it through a convolutional neural network, and ranks the 43 learned sign categories.")
        steps = st.columns(4, gap="small")
        for col, (icon, label) in zip(steps, [
            (":material/image:", "Input image"),
            (":material/tune:", "Preprocess"),
            (":material/neurology:", "CNN features"),
            (":material/analytics:", "Ranked result"),
        ]):
            with col:
                st.badge(label, icon=icon, color="blue")
    st.space("small")
    st.warning("This is an educational GTSRB project, not a road-safety or driving system.", icon=":material/traffic:")


def render_training():
    st.header("Train the model", icon=":material/model_training:")
    with st.container(border=True):
        st.caption("Training device: " + ("CUDA GPU" if torch.cuda.is_available() else "CPU"))
        with st.form("training_options"):
            a, b, c = st.columns(3)
            with a:
                epochs = st.number_input("Epochs", min_value=1, max_value=100, value=10)
            with b:
                batch = st.select_slider("Batch size", options=[32, 64, 128, 256], value=128)
            with c:
                rate = st.number_input("Learning rate", min_value=0.00001, max_value=0.1, value=0.001, step=0.001, format="%.5f")
            submitted = st.form_submit_button("Start training", type="primary", icon=":material/play_arrow:")
    state = st.session_state.get("training_state")
    if submitted:
        if state and state["running"]:
            st.warning("Training is already running.")
        else:
            start_training(int(epochs), int(batch), float(rate))
            state = st.session_state.training_state
    if state:
        while not state["events"].empty():
            state["last"] = state["events"].get()
        event = state["last"]
        if event and event.get("status") == "training":
            st.progress(event["epoch"] / event["epochs"], text=f"Epoch {event['epoch']} of {event['epochs']} - {event['device']}")
            cols = st.columns(4)
            cols[0].metric("Train loss", f"{event['train_loss']:.4f}")
            cols[1].metric("Train accuracy", f"{event['train_accuracy']:.1%}")
            cols[2].metric("Validation loss", f"{event['validation_loss']:.4f}")
            cols[3].metric("Validation accuracy", f"{event['validation_accuracy']:.1%}")
        elif event and event.get("status") == "completed":
            st.success("Training and test evaluation complete.")
            cols = st.columns(3)
            cols[0].metric("Best validation accuracy", f"{event['best_validation_accuracy']:.1%}")
            cols[1].metric("Test accuracy", f"{event['test_accuracy']:.1%}")
            cols[2].metric("Test loss", f"{event['test_loss']:.4f}")
        if state["error"]:
            st.error(f"Training failed: {state['error']}")
        elif state["running"]:
            st.caption("Training continues in the background.")
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=3000, key="training_refresh")


def render(which):
    {"home": render_home, "try": render_try, "gallery": render_gallery, "project": render_project, "training": render_training}[which]()


PAGES = {}


def main():
    st.set_page_config(page_title="SignSight | Traffic sign recognition", page_icon=":material/traffic:", layout="wide")
    st.html("""
    <style>
    .st-key-home_hero {
      border-top: 4px solid #EC8EB6;
      box-shadow: 0 12px 34px rgba(49, 95, 232, 0.10);
    }
    .st-key-home_about_panel {
      border-left: 4px solid #EC8EB6;
      box-shadow: 0 8px 25px rgba(49, 95, 232, 0.07);
    }
    .st-key-home_step_01, .st-key-home_step_02, .st-key-home_step_03,
    .st-key-project_card_learn_by_seeing,
    .st-key-project_card_try_real_examples,
    .st-key-project_card_understand_the_limits,
    .st-key-project_pipeline, .st-key-home_empty_gallery {
      box-shadow: 0 6px 20px rgba(49, 95, 232, 0.055);
    }
    </style>
    """)
    definitions = [
        ("home", "Home", ":material/home:"),
        ("try", "Try it", ":material/photo_camera:"),
        ("gallery", "Gallery", ":material/photo_library:"),
        ("project", "Project", ":material/info:"),
        ("training", "Training", ":material/model_training:"),
    ]
    pages = []
    for key, title, icon in definitions:
        page = st.Page(
            lambda key=key: render(key),
            title=title,
            icon=icon,
            url_path=None if key == "home" else key,
            default=(key == "home"),
        )
        PAGES[key] = page
        pages.append(page)
    if MASCOT.is_file():
        st.logo(str(MASCOT), size="small")
    st.navigation(pages, position="top").run()
    st.space("large")
    st.caption("SignSight - German Traffic Sign Recognition Benchmark - 43 classes")


if __name__ == "__main__":
    main()
