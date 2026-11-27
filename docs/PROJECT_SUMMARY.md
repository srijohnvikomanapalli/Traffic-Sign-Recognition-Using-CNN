# Traffic Sign Recognition — Project Summary

## Purpose

This project classifies a cropped traffic sign into one of 43 German Traffic Sign Recognition Benchmark (GTSRB) classes. Traffic sign recognition supports road-scene understanding for road safety, advanced driver assistance systems, and autonomous vehicles. This project is a classifier demonstration, not a production road-safety system.

## Method

The model uses ImageNet-pretrained MobileNetV2 with global average pooling, dropout, and a 43-class softmax head. Images are resized to 128 × 128. Training applies rotation, zoom, translation, contrast, and brightness augmentation without horizontal flips because mirroring can reverse directional sign meaning. MobileNetV2 preprocessing is included in the model graph.

Training has two stages: train the new head with the backbone frozen, then fine-tune the backbone with BatchNormalization layers frozen and a cosine-decay learning-rate schedule. The original notebook is in `notebooks/`; scripts are in `src/`.

## Results

Recorded results on the official 12,630-image GTSRB test set: **99.06% accuracy**, **0.9883368796845602 macro F1**, **2,313,067 parameters**, and **109.41081523895264 ms** recorded single-image latency. Runtime and hardware details for latency are TODO.

## Demo

The Gradio app downloads the trained model from the GitHub Release, displays its top three class predictions, and rejects predictions below a 0.60 maximum-confidence threshold as unknown. This fixed threshold is not a calibrated open-set detector.

## Limitations and next steps

Evaluation is limited to GTSRB and cropped images. Night, fog, rain, blur, occlusion, geographic domain shift, and real camera footage need dedicated evaluation. Next steps include adding a YOLO detector for full-frame localization and evaluating TFLite edge deployment.
