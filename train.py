
from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.optim as optim

from load_data import create_data_loaders
from models.ann import create_ann_model


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "saved_models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 20
LEARNING_RATE = 0.001


# ==========================================
# MODEL TRAINING FUNCTION
# ==========================================

def train_model(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# MODEL EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, test_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(test_loader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("\n========== COFFEE BEAN ANN TRAINING ==========")

    print("Device:", DEVICE)

    # Load datasets
    train_loader, test_loader = create_data_loaders()

    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    # Create ANN model
    model = create_ann_model().to(DEVICE)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training history
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": []
    }

    # Training loop
    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_model(
            model,
            train_loader,
            criterion,
            optimizer
        )

        test_loss, test_accuracy = evaluate_model(
            model,
            test_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_accuracy)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Accuracy: {train_accuracy:.2f}% "
            f"Test Loss: {test_loss:.4f} "
            f"Test Accuracy: {test_accuracy:.2f}%"
        )

    # Save trained model
    model_path = MODELS_DIR / "ann_model.pth"

    torch.save(model.state_dict(), model_path)

    # Save training history
    history_path = RESULTS_DIR / "ann_history.json"

    with open(history_path, "w") as file:
        json.dump(history, file, indent=4)

    print("\nTrained model saved:", model_path)
    print("Training history saved:", history_path)

    print("\n========== ANN TRAINING COMPLETED ==========")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
