from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import sys

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
MODEL = HERE / "course_model.joblib"
URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
LABELS = {
    "Paper": "紙類", "Cardboard": "紙類", "Metal": "金屬",
    "Glass": "玻璃", "Plastic": "塑膠",
}


def describe(image):
    # 48 個顏色特徵：色相、飽和度、亮度各分 16 組
    hsv = np.asarray(image.resize((128, 128)).convert("HSV"))
    features = []
    for channel in hsv.transpose(2, 0, 1):
        counts, _ = np.histogram(channel, bins=16, range=(0, 256))
        features.extend(counts / channel.size)

    # 128 個邊緣特徵：16 個區域，各統計 8 個方向
    gray = np.asarray(image.convert("L").resize((128, 128)), dtype=float) / 255
    dy, dx = np.gradient(gray)
    strength = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx) % np.pi
    for top in range(0, 128, 32):
        for left in range(0, 128, 32):
            block = np.s_[top:top + 32, left:left + 32]
            counts, _ = np.histogram(
                angle[block], bins=8, range=(0, np.pi), weights=strength[block]
            )
            features.extend(counts / (counts.sum() + 1e-8))
    return np.asarray(features, dtype=np.float32)


def build():
    dataset = HERE / "realwaste.zip"
    if not dataset.exists():
        print("正在從 UCI 下載圖片，約 657 MB，請保持終端機開啟。", flush=True)
        partial = HERE / "realwaste.download"
        urlretrieve(URL, partial)
        partial.replace(dataset)

    rows, labels, seen = [], [], {}
    with ZipFile(dataset) as archive:
        for folder, label in LABELS.items():
            names = sorted(
                n for n in archive.namelist()
                if Path(n).parent.name == folder
                and Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            if not names:
                raise ValueError(f"資料集中找不到 {folder} 圖片")
            print(f"正在整理 {folder}，共 {len(names)} 張", flush=True)
            for name in names:
                with archive.open(name) as f, Image.open(f) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    key = (image.size, hashlib.sha256(image.tobytes()).digest())
                    if key in seen:
                        if seen[key] != label:
                            raise ValueError(f"同一張圖片有不同標籤：{name}")
                        continue
                    seen[key] = label
                    rows.append(describe(image))
                    labels.append(label)

    x, y = np.asarray(rows), np.asarray(labels)
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    print("圖片整理完成，開始訓練模型。", flush=True)
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=40, random_state=42
    )
    model.fit(x[train], y[train])
    pred = model.predict(x[test])
    joblib.dump(model, MODEL)

    report = (
        f"答對 {np.sum(pred == y[test])} / {len(test)} 張\n"
        f"準確率：{np.mean(pred == y[test]):.2%}\n\n"
        + classification_report(y[test], pred, digits=3, zero_division=0)
        + "\n混淆矩陣（列為實際，欄為預測）\n"
        + str(model.classes_) + "\n"
        + str(confusion_matrix(y[test], pred, labels=model.classes_))
    )
    print(report)
    output = HERE / "course-recycling.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as package:
        package.write(Path(__file__), "build_recycling.py")
        package.write(MODEL, MODEL.name)
        package.writestr("results.txt", report)
        package.writestr(
            "README.txt",
            '解壓縮後，執行 python build_recycling.py "你的照片.jpg" 進行辨識。\n'
        )
    with ZipFile(output) as package:
        if package.testzip() is not None:
            raise RuntimeError("ZIP 完整性檢查失敗")
    print(f"\nZIP 已建立並通過檢查：{output}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with Image.open(sys.argv[1]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            print("辨識結果：", joblib.load(MODEL).predict([describe(image)])[0])
    else:
        build()
