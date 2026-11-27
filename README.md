<div align="center">

# 🚦 Traffic Sign Recognition with MobileNetV2

**A 43-class GTSRB traffic sign classifier with a Gradio demo and unknown-sign rejection.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316)](https://www.gradio.app/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/srijohnvikomanapalli/Traffic-Sign-Recognition-Using-CNN/blob/main/notebooks/Traffic_Sign_Recognition_Using_CNN.ipynb)

</div>

## Demo

![Traffic sign recognition Gradio demo](screenshots/demo_ui.png)

The interface returns the top three class predictions. Predictions whose highest confidence is below **0.60** are rejected as unknown.

## At a glance

| Metric | Result |
|---|---:|
| GTSRB test accuracy | 99.06% |
| Macro F1 | 0.9883368796845602 |
| Parameters | 2,313,067 |
| Single-image latency | 109.41081523895264 ms |
| Model file size | TODO (not recorded in `results/ours.json`) |

Metrics are from [`results/ours.json`](results/ours.json). Latency depends on hardware and runtime.

## Problem and relevance

Traffic sign recognition supports road-scene understanding in driver assistance and autonomous vehicle systems. Correctly identifying speed limits, stop signs, and warnings can inform safer driving decisions. This project is a single-image classifier research/demo; it does not detect signs in full road scenes or control a vehicle.

## Dataset

The [German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_dataset.html) contains **39,209 training images**, **12,630 official test images**, and **43 classes**. Training data is split into training and validation subsets by the training script. Place the extracted dataset at `data/gtsrb/` with `Train/` and `Test.csv` paths expected by the scripts.

## Pipeline

```mermaid
flowchart LR
    A[GTSRB images] --> B[Resize and split]
    B --> C[Training augmentation<br/>no horizontal flips]
    C --> D[MobileNetV2 preprocessing]
    D --> E[ImageNet MobileNetV2]
    E --> F[Stage 1: frozen backbone, train head]
    F --> G[Stage 2: fine-tune with cosine decay]
    G --> H[Official test evaluation]
    H --> I[Gradio demo and top-3 output]
```

## Results

| Model | Test accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| Original GitHub model | TODO | TODO | Baseline not measured here |
| Simple CNN | TODO | TODO | Baseline not measured here |
| This project | 99.06% | 0.9883368796845602 | Values from `results/ours.json` |

### Confusion matrix

![GTSRB test confusion matrix](results/confusion_matrix.png)

### Demo predictions

![Example predictions](screenshots/demo_predictions.png)

Training curves: TODO (not available in the repository).

## What I improved over the base project

1. Added a two-stage MobileNetV2 transfer-learning pipeline with cosine-decay fine-tuning.
2. Put MobileNetV2 preprocessing inside the model so the serving path accepts RGB pixel values directly.
3. Added top-3 predictions and low-confidence unknown-sign rejection to the Gradio demo.
4. Added an evaluation script and saved test metrics and a confusion matrix.

| Ablation | Accuracy | Macro F1 |
|---|---:|---:|
| Without augmentation | TODO | TODO |
| With horizontal flips | TODO | TODO |
| Without in-model preprocessing | TODO | TODO |

## Design notes

- **Unknown-sign rejection:** the app returns an unknown label if maximum softmax confidence is below **0.60**. This is a simple threshold, not calibrated open-set recognition.
- **No horizontal flip augmentation:** left/right sign meanings can change under mirroring.
- **Preprocessing in the model:** the app supplies resized RGB pixels; the model graph applies MobileNetV2 preprocessing.
- **Lightweight deployment:** MobileNetV2 is used as the transfer-learning backbone. Model file size: TODO.

## Quick start

```bash
git clone https://github.com/srijohnvikomanapalli/Traffic-Sign-Recognition-Using-CNN.git
cd Traffic-Sign-Recognition-Using-CNN
pip install -r requirements.txt && python app.py
```

`app.py` downloads the model from the existing GitHub Release on first launch. To train and evaluate, install the dependencies in `requirements-train.txt`, download GTSRB into `data/gtsrb/`, then run:

```bash
python src/train.py --data-dir data/gtsrb
python src/evaluate.py --data-dir data/gtsrb
```

## Project structure

```text
app.py
classes.py
requirements.txt
.gitignore
LICENSE
README.md
src/                 train.py, evaluate.py, data.py
notebooks/           training notebook
models/              model_info.md (weights are downloaded separately)
demo_images/         sample input images
results/             metrics, report, confusion matrix
screenshots/         demo screenshots
docs/                project summary, model card, GitHub About text
scripts/             download_model.py
```

## Limitations and future work

- GTSRB covers German signs; performance on other countries and real driving footage is unmeasured.
- Night, fog, rain, blur, occlusion, and camera-domain robustness need dedicated evaluation.
- The model classifies cropped signs and does not locate signs in a full image. A YOLO detector could provide localization.
- TFLite conversion and edge-device latency are future work.

## FAQ and troubleshooting

**Which Python version?** Python 3.11 is used for the badge; compatibility with other versions depends on the TensorFlow wheel available for your platform.

**The first app launch takes time.** It downloads `model.keras` from the GitHub Release and saves it under `models/`.

**TensorFlow installation fails.** Check that your Python version and operating system have a compatible TensorFlow package, then install from `requirements.txt` in a clean environment.

**Predictions look wrong in my own code.** Provide RGB pixel values to the model; preprocessing is already part of the model. Do not normalize the pixels a second time.

## Credits

- Dataset: [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html).
- Original base repository: TODO (add the exact source repository link).
- MIT License: see [LICENSE](LICENSE).

## Author

I built and maintain this project. Find me on LinkedIn: TODO. Contact email: TODO.
