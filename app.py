"""Gradio demo for GTSRB traffic sign recognition."""

from pathlib import Path
import urllib.request

import gradio as gr
import numpy as np
import tensorflow as tf

from classes import classes


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "model.keras"
DEMO_DIR = ROOT_DIR / "demo_images"
MODEL_URL = (
    "https://github.com/srijohnvikomanapalli/"
    "Traffic-Sign-Recognition-Using-CNN/releases/download/v1.0/model.keras"
)
IMG_SIZE = 128
CONFIDENCE_THRESHOLD = 0.60
_model = None


def ensure_model(model_path: Path = MODEL_PATH, model_url: str = MODEL_URL) -> Path:
    """Download the published model when it is not already available locally."""
    model_path = Path(model_path)
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    request = urllib.request.Request(model_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response, temp_path.open("wb") as output:
            while chunk := response.read(256 * 1024):
                output.write(chunk)
        temp_path.replace(model_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return model_path


def get_model():
    """Load the Keras model once and reuse it for predictions."""
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(ensure_model())
    return _model


def predict(image):
    """Return the top three predictions or the unknown-sign rejection label."""
    if image is None:
        raise gr.Error("Upload or select a traffic sign image to get predictions.")
    image = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)[..., :3]
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE)).numpy()
    probabilities = get_model().predict(image[None], verbose=0)[0]
    if probabilities.max() < CONFIDENCE_THRESHOLD:
        return {"Unknown / not in dataset": 1.0}
    top_indices = np.argsort(probabilities)[-3:][::-1]
    return {classes[index]: float(probabilities[index]) for index in top_indices}


def build_demo() -> gr.Interface:
    """Build the Gradio interface and attach repository demo images."""
    examples = [
        [str(path)]
        for path in sorted(DEMO_DIR.iterdir())
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ] if DEMO_DIR.is_dir() else None
    description = (
        "Classify a cropped German traffic sign with MobileNetV2 across 43 GTSRB classes. "
        "The recorded official test accuracy is 99.06%.\n\n"
        f"**Unknown-sign threshold:** predictions with maximum confidence below "
        f"{CONFIDENCE_THRESHOLD:.2f} are returned as unknown. This fixed threshold "
        "does not guarantee detection of every unfamiliar image."
    )
    return gr.Interface(
        fn=predict,
        inputs=gr.Image(type="numpy", label="Traffic sign image"),
        outputs=gr.Label(num_top_classes=3, label="Top 3 predictions"),
        title="🚦 Traffic Sign Recognition",
        description=description,
        article=("The trained model is downloaded from the project's "
                 "[GitHub Release](https://github.com/srijohnvikomanapalli/"
                 "Traffic-Sign-Recognition-Using-CNN/releases/tag/v1.0)."),
        examples=examples,
    )


if __name__ == "__main__":
    get_model()
    build_demo().launch()
