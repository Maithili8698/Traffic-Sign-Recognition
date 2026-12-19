"""Dataset utilities for the official GTSRB directory layout."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_IMAGES = PROJECT_ROOT / "dataset/raw/GTSRB_Final_Training_Images/GTSRB/Final_Training/Images"
TEST_IMAGES = PROJECT_ROOT / "dataset/raw/GTSRB_Final_Test_Images/GTSRB/Final_Test/Images"
TEST_LABELS = PROJECT_ROOT / "dataset/raw/GTSRB_Final_Test_GT/GT-final_test.csv"
IMAGE_SIZE = 48
NUM_CLASSES = 43


def image_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


class GTSRBFolderDataset(Dataset):
    """Read training images from class folders 00000 through 00042."""
    def __init__(self, root=TRAIN_IMAGES, transform=None):
        self.root = Path(root)
        self.transform = transform or image_transform()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Training image folder not found: {self.root}")
        self.samples = []
        for class_id in range(NUM_CLASSES):
            folder = self.root / f"{class_id:05d}"
            if not folder.is_dir():
                raise FileNotFoundError(f"Expected GTSRB class folder: {folder}")
            self.samples.extend((path, class_id) for path in sorted(folder.glob("*.ppm")))
        if not self.samples:
            raise RuntimeError(f"No .ppm training images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


class GTSRBTestDataset(Dataset):
    """Read test images and labels from the official test CSV."""
    def __init__(self, image_root=TEST_IMAGES, labels_csv=TEST_LABELS, transform=None):
        self.image_root = Path(image_root)
        labels_csv = Path(labels_csv)
        self.transform = transform or image_transform()
        if not self.image_root.is_dir():
            raise FileNotFoundError(f"Test image folder not found: {self.image_root}")
        if not labels_csv.is_file():
            raise FileNotFoundError(f"Test labels file not found: {labels_csv}")
        self.labels = pd.read_csv(labels_csv, sep=";")
        if not {"Filename", "ClassId"}.issubset(self.labels.columns):
            raise ValueError(f"Unexpected test label columns in {labels_csv}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        row = self.labels.iloc[index]
        with Image.open(self.image_root / row["Filename"]) as image:
            image = image.convert("RGB")
        return self.transform(image), int(row["ClassId"])
