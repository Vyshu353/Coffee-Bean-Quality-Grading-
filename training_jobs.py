
from pathlib import Path
import json
import matplotlib.pyplot as plt


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
CHART_DIR = BASE_DIR / "static" / "charts"

HISTORY_FILE = RESULTS_DIR / "ann_history.json"

CHART_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD TRAINING HISTORY
# ==========================================

def load_training_history():

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(
            f"Training history not found: {HISTORY_FILE}"
        )

    with open(HISTORY_FILE, "r") as file:
        history = json.load(file)

    required_keys = [
        "train_accuracy",
        "test_accuracy",
        "train_loss",
        "test_loss"
    ]

    for key in required_keys:
        if key not in history:
            raise ValueError(
                f"Missing training history field: {key}"
            )

    return history


# ==========================================
# PLOT ACCURACY GRAPH
# ==========================================

def plot_accuracy(history):

    train_accuracy = history["train_accuracy"]
    test_accuracy = history["test_accuracy"]

    if len(train_accuracy) != len(test_accuracy):
        raise ValueError("Accuracy history lengths do not match.")

    epochs = range(1, len(train_accuracy) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        train_accuracy,
        marker="o",
        linewidth=2,
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        test_accuracy,
        marker="o",
        linewidth=2,
        label="Testing Accuracy"
    )

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")

    plt.title("ANN Training and Testing Accuracy")

    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    output_file = CHART_DIR / "ann_accuracy.png"

    plt.savefig(output_file, dpi=300)

    print("Accuracy graph saved:", output_file)

    plt.show()
    plt.close()


# ==========================================
# PLOT LOSS GRAPH
# ==========================================

def plot_loss(history):

    train_loss = history["train_loss"]
    test_loss = history["test_loss"]

    if len(train_loss) != len(test_loss):
        raise ValueError("Loss history lengths do not match.")

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        train_loss,
        marker="o",
        linewidth=2,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        test_loss,
        marker="o",
        linewidth=2,
        label="Testing Loss"
    )

    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.title("ANN Training and Testing Loss")

    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    output_file = CHART_DIR / "ann_loss.png"

    plt.savefig(output_file, dpi=300)

    print("Loss graph saved:", output_file)

    plt.show()
    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n========== ANN TRAINING VISUALIZATION ==========")

    history = load_training_history()

    print("\nGenerating ANN accuracy graph...")

    plot_accuracy(history)

    print("\nGenerating ANN loss graph...")

    plot_loss(history)

    print("\n========== GENERATED CHARTS ==========")

    print("1. ann_accuracy.png")
    print("2. ann_loss.png")

    print("\nANN Training Graphs Generated Successfully!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
