import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from keras import models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp04")
    args = parser.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    result_dir = Path("results") / args.exp

    class_names = ["paper", "rock", "scissors"]

    # Load test dataset
    with np.load("data/processed/dataset.npz") as data:
        x_test = data["x_test"]
        y_test = data["y_test"]

    # Load best model
    model = models.load_model(
        str(result_dir / "best_model.h5")
    )

    # Test evaluation
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test,
        batch_size=32,
        verbose=1
    )

    # Prediction
    probabilities = model.predict(
        x_test, batch_size=32, verbose=0
    )

    predictions = np.argmax(probabilities, axis=1)

    # Save test results
    summary = {
        "experiment": args.exp,
        "test_samples": len(y_test),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "correct_predictions": int(
            np.sum(predictions == y_test)
        ),
        "incorrect_predictions": int(
            np.sum(predictions != y_test)
        )
    }

    with open(result_dir / "test_results.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1, 2]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Test Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        result_dir / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Test Results")
    print(json.dumps(summary, indent=4))

    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()
