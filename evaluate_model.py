
import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from load_data import create_data_loaders
from models.cnn import create_cnn_model


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "saved_models/cnn_model.pth"
CHARTS_DIR = "static/charts"

os.makedirs(CHARTS_DIR, exist_ok=True)


# ==========================================
# CNN MODEL EVALUATION
# ==========================================

def evaluate_model():

    print("\n========== CNN MODEL EVALUATION ==========")

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load test data
    train_loader, test_loader = create_data_loaders()

    # Get class names from ImageFolder
    class_names = train_loader.dataset.classes

    print("Classes:", class_names)
    print("Test Images:", len(test_loader.dataset))

    # Check model file
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"CNN model not found: {MODEL_PATH}"
        )

    # Create CNN model
    model = create_cnn_model().to(device)

    # Load saved model weights
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    print("\nCNN model loaded successfully!")

    # Store actual and predicted labels
    y_true = []
    y_pred = []

    # ======================================
    # MAKE PREDICTIONS
    # ======================================

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())

    # ======================================
    # OVERALL ACCURACY
    # ======================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    print("\n========== OVERALL TEST ACCURACY ==========")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # ======================================
    # CLASSIFICATION REPORT
    # ======================================

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print(report)

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("CNN Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    confusion_path = os.path.join(
        CHARTS_DIR,
        "cnn_confusion_matrix.png"
    )

    plt.savefig(confusion_path, dpi=300)
    plt.close()

    print("\nConfusion matrix saved:")
    print(confusion_path)

    # ======================================
    # PER-CLASS ACCURACY
    # ======================================

    print("\n========== PER-CLASS ACCURACY ==========")

    for index, class_name in enumerate(class_names):

        class_total = cm[index].sum()

        class_correct = cm[index][index]

        class_accuracy = (
            class_correct / class_total * 100
            if class_total > 0
            else 0
        )

        print(
            f"{class_name}: {class_accuracy:.2f}%"
        )

    # ======================================
    # COMPLETION
    # ======================================

    print("\n==========================================")
    print("CNN EVALUATION COMPLETED SUCCESSFULLY!")
    print("==========================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    evaluate_model()
