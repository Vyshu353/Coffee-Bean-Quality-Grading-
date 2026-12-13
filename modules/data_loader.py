
import torch
import pandas as pd

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"

TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

CSV_PATH = DATA_DIR / "Coffee Bean.csv"


# ==========================================
# 2. CONFIGURATION
# ==========================================

IMAGE_SIZE = 128
BATCH_SIZE = 32

CLASSES = ["Dark", "Green", "Light", "Medium"]


# ==========================================
# 3. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ==========================================
# 4. LOAD DATASET
# ==========================================

def load_dataset():

    train_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=transform
    )

    return train_dataset, test_dataset


# ==========================================
# 5. CREATE DATA LOADERS
# ==========================================

def create_data_loaders():

    train_dataset, test_dataset = load_dataset()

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
# 6. DISPLAY DATASET INFORMATION
# ==========================================

def show_dataset_information():

    train_dataset, test_dataset = load_dataset()

    print("\n========== COFFEE BEAN DATASET ==========")

    print("\nTraining Images:", len(train_dataset))
    print("Testing Images:", len(test_dataset))

    print("\nClass Names:", train_dataset.classes)

    print("\nClass to Index:", train_dataset.class_to_idx)

    print("\nTraining Image Distribution:")

    for category in CLASSES:

        count = sum(
            1 for _, label in train_dataset.samples
            if train_dataset.classes[label] == category
        )

        print(category, ":", count)

    print("\nTesting Image Distribution:")

    for category in CLASSES:

        count = sum(
            1 for _, label in test_dataset.samples
            if test_dataset.classes[label] == category
        )

        print(category, ":", count)

    print("\n=========================================")

    # Check CSV file
    if CSV_PATH.exists():

        df = pd.read_csv(CSV_PATH)

        print("\nCSV File Loaded Successfully")
        print("CSV Shape:", df.shape)
        print("\nCSV Columns:")
        print(df.columns.tolist())

    else:

        print("\nCSV file not found:", CSV_PATH)



if __name__ == "__main__":

    train_loader, test_loader = create_data_loaders()

    show_dataset_information()

    images, labels = next(iter(train_loader))

    print("\nBatch Image Shape:", images.shape)
    print("Batch Label Shape:", labels.shape)

    print("\nData Loader Working Successfully!")
