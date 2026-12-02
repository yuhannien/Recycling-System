import json
from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "garbage_model.joblib"
LABELS_PATH = BASE_DIR / "labels.json"
IMG_SIZE = (64, 64)


def predict_garbage(image_path: str):
    target_path = Path(image_path)
    if not target_path.is_absolute() and not target_path.exists():
        candidate = BASE_DIR / target_path
        if candidate.exists():
            target_path = candidate

    if not target_path.exists():
        raise FileNotFoundError(f"找不到圖片：{image_path}")

    clf = joblib.load(MODEL_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    with Image.open(target_path) as img:
        rgb_img = img.convert("RGB")
        resized_img = rgb_img.resize(IMG_SIZE)
        vec = (np.asarray(resized_img, dtype=np.float32) / 255.0).flatten().reshape(1, -1)

    probs = clf.predict_proba(vec)[0]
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