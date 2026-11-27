"""Shared GTSRB dataset helpers used by training and evaluation."""

import os
from pathlib import Path

import pandas as pd
import tensorflow as tf


NUM_CLASSES = 43


def build_training_datasets(data_dir: str | Path, img_size: int = 128, batch_size: int = 64, seed: int = 42):
    """Return the notebook's 85/15 training and validation split."""
    train_dir = os.path.join(str(data_dir), "Train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Expected GTSRB Train directory at '{train_dir}'.")
    names = [str(i) for i in range(NUM_CLASSES)]
    common = dict(directory=train_dir, class_names=names, label_mode="int",
                  image_size=(img_size, img_size), batch_size=batch_size,
                  validation_split=0.15, seed=seed)
    train = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    valid = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)
    return train.prefetch(tf.data.AUTOTUNE), valid.prefetch(tf.data.AUTOTUNE)


def build_test_dataset(data_dir: str | Path, img_size: int = 128, batch_size: int = 64):
    """Load official GTSRB Test.csv images and their integer labels."""
    root = str(data_dir)
    csv_path = os.path.join(root, "Test.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Expected GTSRB Test.csv at '{csv_path}'.")
    frame = pd.read_csv(csv_path)
    paths = [os.path.join(root, path) for path in frame["Path"]]
    labels = frame["ClassId"].values

    def load(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, (img_size, img_size)), label

    return (tf.data.Dataset.from_tensor_slices((paths, labels))
            .map(load, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size).prefetch(tf.data.AUTOTUNE))
