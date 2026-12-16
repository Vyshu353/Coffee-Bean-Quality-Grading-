
from pathlib import Path
import json
import matplotlib.pyplot as plt


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
CHART_DIR = BASE_DIR / "static" / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD TRAINING HISTORY
# ==========================================

def load_training_history(model_name):

    history_file = RESULTS_DIR / f"{model_name}_history.json"

    if not history_file.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_file}"
        )

    with open(history_file, "r") as file:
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
                f"Missing history field: {key}"
            )

    return history


# ==========================================
# PLOT ACCURACY
# ==========================================

def plot_accuracy(history, model_name):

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

    plt.title(
        f"{model_name.upper()} Training and Testing Accuracy"
    )

    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    output_file = CHART_DIR / f"{model_name}_accuracy.png"

    plt.savefig(output_file, dpi=300)

    print("Accuracy graph saved:", output_file)

    plt.close()


# ==========================================
# PLOT LOSS
# ==========================================

def plot_loss(history, model_name):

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

    plt.title(
        f"{model_name.upper()} Training and Testing Loss"
    )

    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    output_file = CHART_DIR / f"{model_name}_loss.png"

    plt.savefig(output_file, dpi=300)

    print("Loss graph saved:", output_file)

    plt.close()


# ==========================================
# PROCESS MODEL HISTORY
# ==========================================

def process_model(model_name):

    print(f"\n========== {model_name.upper()} VISUALIZATION ==========")

    history = load_training_history(model_name)

    plot_accuracy(history, model_name)

    plot_loss(history, model_name)

    print(f"{model_name.upper()} graphs generated successfully!")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n========== MODEL TRAINING VISUALIZATION ==========")

    # Generate ANN graphs
    process_model("ann")

    # Generate CNN graphs
    process_model("cnn")

    print("\n========== ALL GRAPHS GENERATED ==========")

    print("\nGenerated Files:")

    print("1. ann_accuracy.png")
    print("2. ann_loss.png")
    print("3. cnn_accuracy.png")
    print("4. cnn_loss.png")

    print("\nTraining Visualization Completed Successfully!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
