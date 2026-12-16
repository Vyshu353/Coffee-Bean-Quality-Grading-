
import torch
import torch.nn as nn


# ==========================================
# ANN MODEL CONFIGURATION
# ==========================================

INPUT_CHANNELS = 3
IMAGE_SIZE = 128
NUM_CLASSES = 4


# ==========================================
# ARTIFICIAL NEURAL NETWORK
# ==========================================

class CoffeeBeanANN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super(CoffeeBeanANN, self).__init__()

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(

            # Input layer
            nn.Linear(INPUT_CHANNELS * IMAGE_SIZE * IMAGE_SIZE, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Hidden layer 1
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Hidden layer 2
            nn.Linear(256, 128),
            nn.ReLU(),

            # Output layer
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.flatten(x)

        x = self.network(x)

        return x


# ==========================================
# MODEL CREATION FUNCTION
# ==========================================

def create_ann_model(num_classes=NUM_CLASSES):

    model = CoffeeBeanANN(num_classes=num_classes)

    return model


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    model = create_ann_model()

    sample_input = torch.randn(32, 3, 128, 128)

    output = model(sample_input)

    print("\n========== ANN MODEL SUMMARY ==========")

    print(model)

    print("\nInput Shape:", sample_input.shape)

    print("Output Shape:", output.shape)

    print("Total Parameters:",
          sum(p.numel() for p in model.parameters()))

    print("\nCoffee Bean Classes:")
    print(["Dark", "Green", "Light", "Medium"])

    print("\nANN Model Created Successfully!")
