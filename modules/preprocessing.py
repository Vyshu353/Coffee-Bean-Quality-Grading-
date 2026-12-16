
import torch
from torchvision import transforms


# Image size used throughout the project
IMAGE_SIZE = 128


def get_train_transforms():
    """
    Transformations applied to training images.
    Includes data augmentation.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])


def get_test_transforms():
    """
    Transformations applied to testing images.
    No data augmentation is used.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])


def preprocess_image(image, training=False):
    """
    Preprocess a single image.
    """
    if training:
        transform = get_train_transforms()
    else:
        transform = get_test_transforms()

    return transform(image)


def get_device():
    """
    Select GPU if available; otherwise use CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
