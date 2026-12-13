import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "garbage_mobilenet.pt"
LABELS_PATH = BASE_DIR / "labels.json"
IMG_SIZE = (160, 160)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

infer_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def predict_garbage(image_path: str):
    target_path = Path(image_path)
    if not target_path.is_absolute() and not target_path.exists():
        candidate = BASE_DIR / target_path
        if candidate.exists():
            target_path = candidate

    if not target_path.exists():
        raise FileNotFoundError(f"找不到圖片：{image_path}")

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with Image.open(target_path) as img:
        rgb_img = img.convert("RGB")

    tensor = infer_transform(rgb_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = float(probs[pred_idx]) * 100

    print(f"圖片：{target_path}")
    print(f"辨識結果：{pred_label}（信心度：{confidence:.2f}%）")
    print("-" * 35)
    for idx in np.argsort(probs)[::-1]:
        print(f"  {class_names[idx]}: {probs[idx] * 100:.2f}%")

    plt.figure(figsize=(5, 5))
    plt.imshow(np.asarray(rgb_img))
    plt.title(f"{pred_label} ({confidence:.1f}%)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("輸入：python predict.py <垃圾圖片路徑>")
        sys.exit(1)

    predict_garbage(sys.argv[1])
