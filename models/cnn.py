
import torch
import torch.nn as nn


# ==========================================
# CNN MODEL CONFIGURATION
# ==========================================

INPUT_CHANNELS = 3
NUM_CLASSES = 4
IMAGE_SIZE = 128


# ==========================================
# COFFEE BEAN CNN MODEL
# ==========================================

class CoffeeBeanCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super(CoffeeBeanCNN, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # Convolution block 1
            nn.Conv2d(INPUT_CHANNELS, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Convolution block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ==========================================
# MODEL CREATION FUNCTION
# ==========================================

def create_cnn_model(num_classes=NUM_CLASSES):

    model = CoffeeBeanCNN(num_classes=num_classes)

    return model


# ==========================================
# CNN MODEL TEST
# ==========================================

if __name__ == "__main__":

    model = create_cnn_model()

    sample_input = torch.randn(32, 3, 128, 128)

    output = model(sample_input)

    print("\n========== CNN MODEL SUMMARY ==========")

    print(model)

    print("\nInput Shape:", sample_input.shape)

    print("Output Shape:", output.shape)

    print(
        "Total Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("\nCoffee Bean Classes:")
    print(["Dark", "Green", "Light", "Medium"])

    print("\nCNN Model Created Successfully!")
