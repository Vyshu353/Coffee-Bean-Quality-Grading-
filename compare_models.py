
import json
import os
import torch
import matplotlib.pyplot as plt

from models.ann import create_ann_model
from models.cnn import create_cnn_model


# Project directories
RESULTS_DIR = "results"
CHARTS_DIR = "static/charts"

os.makedirs(CHARTS_DIR, exist_ok=True)


# Load training history
def load_history(model_name):
    file_path = os.path.join(
        RESULTS_DIR,
        f"{model_name}_history.json"
    )

    with open(file_path, "r") as file:
        return json.load(file)


# Count model parameters
def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


# Create model comparison
def compare_models():

    ann_history = load_history("ann")
    cnn_history = load_history("cnn")

    ann_model = create_ann_model()
    cnn_model = create_cnn_model()

    # Model parameter counts
    ann_params = count_parameters(ann_model)
    cnn_params = count_parameters(cnn_model)

    # Final training and testing metrics
    models = ["ANN", "CNN"]

    train_accuracy = [
        ann_history["train_accuracy"][-1],
        cnn_history["train_accuracy"][-1]
    ]

    test_accuracy = [
        ann_history["test_accuracy"][-1],
        cnn_history["test_accuracy"][-1]
    ]

    train_loss = [
        ann_history["train_loss"][-1],
        cnn_history["train_loss"][-1]
    ]

    test_loss = [
        ann_history["test_loss"][-1],
        cnn_history["test_loss"][-1]
    ]

    parameters = [
        ann_params,
        cnn_params
    ]

    print("\n========== ANN vs CNN MODEL COMPARISON ==========")

    print("\nModel Parameters:")
    for name, value in zip(models, parameters):
        print(f"{name}: {value:,}")

    print("\nFinal Training Accuracy:")
    for name, value in zip(models, train_accuracy):
        print(f"{name}: {value:.2f}%")

    print("\nFinal Testing Accuracy:")
    for name, value in zip(models, test_accuracy):
        print(f"{name}: {value:.2f}%")

    print("\nFinal Training Loss:")
    for name, value in zip(models, train_loss):
        print(f"{name}: {value:.4f}")

    print("\nFinal Testing Loss:")
    for name, value in zip(models, test_loss):
        print(f"{name}: {value:.4f}")

    # Accuracy comparison chart
    x = range(len(models))
    width = 0.35

    plt.figure(figsize=(8, 5))

    plt.bar(
        [i - width / 2 for i in x],
        train_accuracy,
        width,
        label="Training Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in x],
        test_accuracy,
        width,
        label="Testing Accuracy"
    )

    plt.xticks(list(x), models)
    plt.ylabel("Accuracy (%)")
    plt.title("ANN vs CNN Accuracy Comparison")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(CHARTS_DIR, "ann_cnn_accuracy_comparison.png")
    )
    plt.close()

    # Loss comparison chart
    plt.figure(figsize=(8, 5))

    plt.bar(
        [i - width / 2 for i in x],
        train_loss,
        width,
        label="Training Loss"
    )

    plt.bar(
        [i + width / 2 for i in x],
        test_loss,
        width,
        label="Testing Loss"
    )

    plt.xticks(list(x), models)
    plt.ylabel("Loss")
    plt.title("ANN vs CNN Loss Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(CHARTS_DIR, "ann_cnn_loss_comparison.png")
    )
    plt.close()

    # Parameter comparison chart
    plt.figure(figsize=(8, 5))

    plt.bar(models, parameters)

    plt.ylabel("Number of Parameters")
    plt.title("ANN vs CNN Parameter Comparison")
    plt.tight_layout()

    plt.savefig(
        os.path.join(CHARTS_DIR, "ann_cnn_parameter_comparison.png")
    )
    plt.close()

    print("\nComparison charts saved successfully!")
    print("1. ann_cnn_accuracy_comparison.png")
    print("2. ann_cnn_loss_comparison.png")
    print("3. ann_cnn_parameter_comparison.png")


if __name__ == "__main__":
    compare_models()
