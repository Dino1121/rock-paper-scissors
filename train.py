import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from keras import layers, models, callbacks, optimizers


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp", default="exp01")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--filters", nargs="+", type=int,
                        default=[32, 64])
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dense", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pooling", choices=["flatten", "gap"],
                        default="flatten")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def build_model(args):
    model = models.Sequential()

    model.add(layers.Input(shape=(128, 128, 3)))

    # Preprocessing and augmentation
    model.add(layers.Rescaling(1.0 / 255))
    model.add(layers.RandomFlip(
        "horizontal", seed=args.seed
    ))

    # Convolutional layers
    for filters in args.filters:
        model.add(layers.Conv2D(
            filters,
            (args.kernel_size, args.kernel_size),
            activation="relu",
            padding="same"
        ))

        model.add(layers.MaxPooling2D((2, 2)))

    # Feature aggregation
    if args.pooling == "flatten":
        model.add(layers.Flatten())
    else:
        model.add(layers.GlobalAveragePooling2D())

    # Fully connected layer
    model.add(layers.Dense(
        args.dense,
        activation="relu"
    ))

    if args.dropout > 0:
        model.add(layers.Dropout(args.dropout))

    # Output layer
    model.add(layers.Dense(3, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(
            learning_rate=args.lr
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_graphs(history, result_dir):
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    # Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h["accuracy"], label="Train")
    plt.plot(epochs, h["val_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(result_dir / "accuracy.png", dpi=150)
    plt.close()

    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, h["loss"], label="Train")
    plt.plot(epochs, h["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(result_dir / "loss.png", dpi=150)
    plt.close()

    # Learning rate
    if "lr" in h:
        plt.figure(figsize=(8, 5))
        plt.step(epochs, h["lr"], where="post")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.yscale("log")
        plt.title("Learning Rate Schedule")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(result_dir / "learning_rate.png", dpi=150)
        plt.close()


def main():
    args = parse_args()

    # GPU configuration
    gpus = tf.config.list_physical_devices("GPU")

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    print("GPU:", gpus)

    tf.keras.utils.set_random_seed(args.seed)

    result_dir = Path("results") / args.exp
    result_dir.mkdir(parents=True, exist_ok=False)

    # Save experiment configuration
    with open(result_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=4)

    # Load dataset
    with np.load("data/processed/dataset.npz") as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_val = data["x_val"]
        y_val = data["y_val"]

    print("Train:", x_train.shape)
    print("Validation:", x_val.shape)

    # Build model
    model = build_model(args)
    model.summary()

    with open(result_dir / "model_summary.txt", "w") as f:
        model.summary(
            print_fn=lambda line: f.write(line + "\n")
        )

    callback_list = [
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
            verbose=1
        ),

        callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1
        ),

        callbacks.ModelCheckpoint(
            filepath=str(result_dir / "best_model.h5"),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),

        callbacks.CSVLogger(
            str(result_dir / "training_log.csv")
        )
    ]

    # Training
    start_time = time.perf_counter()

    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_val, y_val),
        callbacks=callback_list,
        verbose=1
    )

    elapsed = time.perf_counter() - start_time

    save_graphs(history, result_dir)

    # Evaluate best checkpoint
    best_model = models.load_model(
        str(result_dir / "best_model.h5")
    )

    val_loss, val_accuracy = best_model.evaluate(
        x_val, y_val, verbose=0
    )

    best_epoch = int(
        np.argmin(history.history["val_loss"])
    ) + 1

    summary = {
        "experiment": args.exp,
        "parameters": model.count_params(),
        "trained_epochs": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "training_time_seconds": round(elapsed, 2)
    }

    with open(result_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nExperiment completed")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
