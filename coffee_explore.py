
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets
from PIL import Image


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "raw"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

CSV_FILE = DATA_DIR / "Coffee Bean.csv"

CHART_DIR = BASE_DIR / "static" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Dark", "Green", "Light", "Medium"]


# ==========================================
# IMAGE DATASET ANALYSIS
# ==========================================

def analyze_image_dataset():

    train_dataset = datasets.ImageFolder(str(TRAIN_DIR))
    test_dataset = datasets.ImageFolder(str(TEST_DIR))

    train_counts = {
        class_name: 0 for class_name in CLASSES
    }

    test_counts = {
        class_name: 0 for class_name in CLASSES
    }

    for _, label in train_dataset.samples:
        class_name = train_dataset.classes[label]
        train_counts[class_name] += 1

    for _, label in test_dataset.samples:
        class_name = test_dataset.classes[label]
        test_counts[class_name] += 1

    print("\n========== IMAGE DATASET ANALYSIS ==========")

    print("\nTraining Images:")
    print(train_counts)

    print("\nTesting Images:")
    print(test_counts)

    print("\nTotal Training Images:", len(train_dataset))
    print("Total Testing Images:", len(test_dataset))

    return train_counts, test_counts


# ==========================================
# CLASS DISTRIBUTION CHART
# ==========================================

def plot_class_distribution(train_counts, test_counts):

    x = range(len(CLASSES))

    train_values = [
        train_counts[class_name] for class_name in CLASSES
    ]

    test_values = [
        test_counts[class_name] for class_name in CLASSES
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        [i - 0.2 for i in x],
        train_values,
        width=0.4,
        label="Training"
    )

    plt.bar(
        [i + 0.2 for i in x],
        test_values,
        width=0.4,
        label="Testing"
    )

    plt.xticks(list(x), CLASSES)
    plt.xlabel("Coffee Bean Class")
    plt.ylabel("Number of Images")
    plt.title("Coffee Bean Class Distribution")
    plt.legend()
    plt.tight_layout()

    output_file = CHART_DIR / "class_distribution.png"
    plt.savefig(output_file)
    plt.show()
    plt.close()

    print("\nClass distribution chart saved:", output_file)


# ==========================================
# DISPLAY SAMPLE IMAGES
# ==========================================

def display_sample_images():

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for index, class_name in enumerate(CLASSES):

        class_folder = TRAIN_DIR / class_name

        image_files = [
            file for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ]

        if not image_files:
            print(f"No images found for class: {class_name}")
            continue

        image = Image.open(image_files[0]).convert("RGB")

        axes[index].imshow(image)
        axes[index].set_title(class_name)
        axes[index].axis("off")

    plt.suptitle("Sample Coffee Bean Images")
    plt.tight_layout()

    output_file = CHART_DIR / "sample_images.png"
    plt.savefig(output_file)
    plt.show()
    plt.close()

    print("\nSample image chart saved:", output_file)


# ==========================================
# CSV DATASET ANALYSIS
# ==========================================

def analyze_csv_dataset():

    if not CSV_FILE.exists():
        print("\nCoffee Bean.csv not found. Skipping CSV analysis.")
        return

    df = pd.read_csv(CSV_FILE)

    print("\n========== CSV DATASET ANALYSIS ==========")

    print("\nFirst Five Rows:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nDataset Information:")
    df.info()

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    print("\nCSV analysis completed successfully!")


# ==========================================
# MAIN FUNCTION
# ==========================================

if __name__ == "__main__":

    train_counts, test_counts = analyze_image_dataset()

    plot_class_distribution(
        train_counts,
        test_counts
    )

    display_sample_images()

    analyze_csv_dataset()

    print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
