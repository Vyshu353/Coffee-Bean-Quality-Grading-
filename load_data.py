
from pathlib import Path
import json

from torchvision import datasets
from torch.utils.data import DataLoader

from modules.preprocessing import (
    get_train_transforms,
    get_test_transforms
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "raw"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

IMAGE_SIZE = 128
BATCH_SIZE = 32

CLASSES = ["Dark", "Green", "Light", "Medium"]


# ==========================================
# LOAD DATASET
# ==========================================

def load_datasets():

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Training folder not found: {TRAIN_DIR}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Testing folder not found: {TEST_DIR}"
        )

    train_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=get_train_transforms()
    )

    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=get_test_transforms()
    )

    if train_dataset.classes != CLASSES:
        raise ValueError(
            f"Unexpected training classes: {train_dataset.classes}"
        )

    if test_dataset.classes != CLASSES:
        raise ValueError(
            f"Unexpected testing classes: {test_dataset.classes}"
        )

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and testing class mappings do not match.")

    return train_dataset, test_dataset


# ==========================================
# CREATE DATA LOADERS
# ==========================================

def create_data_loaders():

    train_dataset, test_dataset = load_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


# ==========================================
# DATASET INFORMATION
# ==========================================

def get_dataset_information(dataset):

    counts = {
        class_name: 0 for class_name in dataset.classes
    }

    for _, label in dataset.samples:
        counts[dataset.classes[label]] += 1

    return counts


# ==========================================
# SAVE DATASET INFORMATION
# ==========================================

def save_dataset_information(train_dataset, test_dataset):

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    information = {
        "classes": train_dataset.classes,
        "class_to_index": train_dataset.class_to_idx,
        "training_images": len(train_dataset),
        "testing_images": len(test_dataset),
        "training_distribution": get_dataset_information(train_dataset),
        "testing_distribution": get_dataset_information(test_dataset),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "normalization": {
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5]
        }
    }

    output_file = PROCESSED_DIR / "dataset.json"

    with open(output_file, "w") as file:
        json.dump(information, file, indent=4)

    print("Dataset information saved:", output_file)


# ==========================================
# MAIN TEST
# ==========================================

if __name__ == "__main__":

    train_dataset, test_dataset = load_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\n========== DATASET INFORMATION ==========")

    print("Training Images:", len(train_dataset))
    print("Testing Images:", len(test_dataset))

    print("\nTraining Distribution:")
    print(get_dataset_information(train_dataset))

    print("\nTesting Distribution:")
    print(get_dataset_information(test_dataset))

    images, labels = next(iter(train_loader))

    print("\nBatch Image Shape:", images.shape)
    print("Batch Label Shape:", labels.shape)

    print("\nImage Minimum Value:", images.min().item())
    print("Image Maximum Value:", images.max().item())

    save_dataset_information(train_dataset, test_dataset)

    print("\nPyTorch Data Loading and Preprocessing Completed Successfully!")
