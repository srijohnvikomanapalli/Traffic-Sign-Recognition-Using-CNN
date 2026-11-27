# Model Card: GTSRB MobileNetV2 Classifier

## Model details

- **Task:** classify one cropped traffic sign image into one of 43 classes.
- **Architecture:** ImageNet-pretrained MobileNetV2 with global average pooling, dropout, and a 43-way softmax head.
- **Input:** RGB image resized to 128 × 128. MobileNetV2 preprocessing is embedded in the model graph.
- **Unknown rejection:** the Gradio app returns unknown when maximum softmax confidence is below 0.60. This is a fixed threshold, not calibrated open-set recognition.
- **Artifact:** downloaded from the project's GitHub Release; see `models/model_info.md`.

## Intended use

Educational demonstration and experimentation with traffic sign image classification. Do not use as the sole basis for driving, navigation, enforcement, or safety-critical decisions. It classifies cropped signs and does not locate signs in a road scene.

## Data

Training and evaluation use the German Traffic Sign Recognition Benchmark (GTSRB): 39,209 training images, 12,630 official test images, and 43 classes. The training script reserves a 15% validation subset from the training directory. Dataset source and terms should be reviewed before reuse.

## Evaluation

Recorded metrics from `results/ours.json`:

| Metric | Value |
|---|---:|
| Official test accuracy | 0.9906 |
| Macro F1 | 0.9883368796845602 |
| Parameters | 2,313,067 |
| Single-image latency | 109.41081523895264 ms |
| Model file size | TODO |

Hardware/runtime used for latency: TODO. These metrics do not measure out-of-distribution rejection quality or performance in driving scenes.

## Limitations and risks

- GTSRB is limited in geography and capture conditions; performance on other sign systems is unknown.
- Night, fog, rain, blur, occlusion, motion, and camera-domain robustness have not been established.
- Softmax confidence may be high on unfamiliar images; threshold rejection does not guarantee safety.
- This is a classifier for sign crops, not an object detector or end-to-end driving system.
- Real-world safety and demographic or geographic subgroup analyses are TODO.

## Maintenance

Retraining and evaluation code is under `src/`. Future work includes broader robustness evaluation, calibration, full-frame detection, and TFLite edge deployment.
