import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASS_NAMES = [
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
IMG_SIZE = (160, 160)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class WasteImageDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = self.labels[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    # 先凍結骨幹特徵層，只訓練分類頭，速度較快且不易破壞預訓練特徵
    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置：{device}")

    paths = []
    labels = []

    for label_idx, folder_name in enumerate(CLASS_NAMES):
        folder_path = DATA_DIR / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(f"找不到資料夾：{folder_path}")

        for file_path in sorted(folder_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTS:
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    paths.append(file_path)
                    labels.append(label_idx)
                except Exception as exc:
                    print(f"略過損毀或無法讀取的檔案 {file_path.name}：{exc}")

    print(f"共載入 {len(paths)} 張圖片，分為 {len(CLASS_NAMES)} 個類別。")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    train_dataset = WasteImageDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = WasteImageDataset(val_paths, val_labels, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

    train_losses = []
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for bx, by in train_loader:
            bx = bx.to(device)
            by = torch.tensor(by, dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(by)

        epoch_loss = running_loss / len(train_dataset)
        train_losses.append(epoch_loss)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = torch.tensor(by, dtype=torch.long, device=device)
                preds = torch.argmax(model(bx), dim=1)
                correct += (preds == by).sum().item()
                total += len(by)

        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), BASE_DIR / "garbage_mobilenet.pt")

        print(f"Epoch {epoch:02d}/{EPOCHS:02d} - loss: {epoch_loss:.4f} - val_acc: {val_acc:.4f}")

    with open(BASE_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, ensure_ascii=False, indent=2)

    print(f"\n最佳驗證集準確率：{best_acc:.4f}")
    print("已儲存 garbage_mobilenet.pt 與 labels.json")

    plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, "bo-", label="Training Loss")
    plt.title("MobileNetV2 Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
