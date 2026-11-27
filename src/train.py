"""Two-stage MobileNetV2 training script extracted from Traffic_Sign_Recognition_Using_CNN.ipynb."""

import argparse
import os
import time
from pathlib import Path
import tensorflow as tf
from data import build_training_datasets

NUM_CLASSES = 43
ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_IMG_SIZE = 128
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED = 42


class TimeLimit(tf.keras.callbacks.Callback):
    """Stop training gracefully after a wall-clock time budget in minutes."""

    def __init__(self, minutes: float):
        super().__init__()
        self.limit = minutes * 60.0
        self.t0 = 0.0

    def on_train_begin(self, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        if self.limit > 0 and (time.time() - self.t0) > self.limit:
            print(f"\nTime limit reached after epoch {epoch + 1}")
            self.model.stop_training = True


def build_model(img_size: int):
    """Build MobileNetV2 classifier with in-graph augmentation and preprocessing."""
    # Horizontal flip is intentionally omitted to preserve left/right sign meaning.
    aug = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomContrast(0.3),
            tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
        ],
        name="data_augmentation",
    )

    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inp = tf.keras.Input((img_size, img_size, 3))
    x = aug(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inp, out)
    return model, base


def train(args):
    """Run Stage 1 (frozen head) and Stage 2 (fine-tuning) training."""
    if args.mixed_precision or tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    train_ds, val_ds = build_training_datasets(
        args.data_dir, args.img_size, args.batch_size, args.seed
    )
    print(f"Ready: {len(train_ds)} train batches, {len(val_ds)} val batches")

    model, base = build_model(args.img_size)

    # Stage 1: train classification head with frozen MobileNetV2 backbone
    stage1_callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=1),
    ]
    if args.stage1_time_limit > 0:
        stage1_callbacks.append(TimeLimit(args.stage1_time_limit))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("Starting Stage 1 (frozen backbone)...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage1_epochs,
        callbacks=stage1_callbacks,
    )

    # Stage 2: fine-tune backbone while keeping BatchNormalization layers frozen
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_model) or ".", exist_ok=True)

    steps = len(train_ds) * args.stage2_epochs
    lr = tf.keras.optimizers.schedules.CosineDecay(3e-4, steps)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    stage2_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.checkpoint, monitor="val_accuracy", save_best_only=True
        ),
    ]
    if args.stage2_time_limit > 0:
        stage2_callbacks.append(TimeLimit(args.stage2_time_limit))

    print("Starting Stage 2 (fine-tuning with CosineDecay)...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage2_epochs,
        callbacks=stage2_callbacks,
    )

    best_model = tf.keras.models.load_model(args.checkpoint)
    best_model.save(args.output_model)
    print(f"Saved best fine-tuned model to {args.output_model}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 on GTSRB using two-stage transfer learning."
    )
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "data" / "gtsrb"), help="Path to GTSRB root directory")
    parser.add_argument("--output-model", default=str(ROOT_DIR / "models" / "model.keras"), help="Final saved Keras model path")
    parser.add_argument("--checkpoint", default=str(ROOT_DIR / "checkpoints" / "best.keras"), help="Best val_accuracy checkpoint path")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Square input image size")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Validation split random seed")
    parser.add_argument("--stage1-epochs", type=int, default=4, help="Stage 1 epochs")
    parser.add_argument("--stage2-epochs", type=int, default=12, help="Stage 2 epochs")
    parser.add_argument("--stage1-time-limit", type=float, default=6.0, help="Stage 1 wall-clock limit (min, 0=off)")
    parser.add_argument("--stage2-time-limit", type=float, default=12.0, help="Stage 2 wall-clock limit (min, 0=off)")
    parser.add_argument("--mixed-precision", action="store_true", help="Force mixed_float16 policy")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
