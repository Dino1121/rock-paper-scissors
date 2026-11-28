from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
IMAGE_SIZE = (128, 128)

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

CLASSES = ["paper", "rock", "scissors"]


def load_data(root):
    images = []
    labels = []

    for label, class_name in enumerate(CLASSES):
        files = sorted((root / class_name).glob("*.png"))

        for path in files:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img = img.resize(IMAGE_SIZE)
                images.append(np.asarray(img, dtype=np.uint8))
                labels.append(label)

        print(f"{class_name}: {len(files)} images")

    return np.array(images), np.array(labels)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x, y = load_data(DATA_DIR / "rps/rps")

    x_test, y_test = load_data(
        DATA_DIR / "rps-test-set/rps-test-set"
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    np.savez_compressed(
        OUTPUT_DIR / "dataset.npz",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test
    )

    print("\nDataset shapes")
    print("Train:", x_train.shape, y_train.shape)
    print("Validation:", x_val.shape, y_val.shape)
    print("Test:", x_test.shape, y_test.shape)

    print("\nClass distribution")
    print("Train:", np.bincount(y_train))
    print("Validation:", np.bincount(y_val))
    print("Test:", np.bincount(y_test))


if __name__ == "__main__":
    main()
