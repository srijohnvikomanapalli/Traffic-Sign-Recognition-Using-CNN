# Model artifact

The trained Keras model is distributed through the repository's GitHub Release and downloaded by `app.py` or `scripts/download_model.py` when needed. The model file is intentionally not committed in this repository.

- Architecture: MobileNetV2 transfer learning, 43 GTSRB classes.
- Input: resized RGB image pixels; MobileNetV2 preprocessing is embedded in the graph.
- Release URL: see `MODEL_URL` in `app.py`.
- Artifact file size: TODO.
