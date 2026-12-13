"""python improve_recycling.py 訓練兩組；加上照片路徑則直接辨識。"""
import hashlib
import sys
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
MODEL = HERE / "four_materials.joblib"
URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
LABELS = {"Paper": "紙類", "Cardboard": "紙類", "Metal": "金屬",
          "Glass": "玻璃", "Plastic": "塑膠"}
DISPLAY = {"紙類": "Paper + Cardboard", "金屬": "Metal", "玻璃": "Glass", "塑膠": "Plastic"}
SIZE = 64
METHODS = ("RGB", "HSV + Edges")


def prepare(source):
    return ImageOps.exif_transpose(source).convert("RGB")


def vectors(image):
    # 兩組共用同一張縮圖，只有轉成數字的方式不同。
    small = image.resize((SIZE, SIZE))
    pixels = np.asarray(small, dtype=np.float32).ravel() / 255
    features = []
    for channel in np.asarray(small.convert("HSV")).transpose(2, 0, 1):
        counts, _ = np.histogram(channel, bins=16, range=(0, 256))
        features.extend(counts / channel.size)

    gray = np.asarray(small.convert("L"), dtype=float) / 255
    dy, dx = np.gradient(gray)
    strength = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx) % np.pi
    step = SIZE // 4
    for top in range(0, SIZE, step):
        for left in range(0, SIZE, step):
            block = np.s_[top:top + step, left:left + step]
            counts, _ = np.histogram(angle[block], bins=8, range=(0, np.pi),
                                     weights=strength[block])
            features.extend(counts / (counts.sum() + 1e-8))
    return pixels, np.asarray(features, dtype=np.float32)


def load_data(dataset):
    if not dataset.exists():
        print("下載 RealWaste，約 657 MB…", flush=True)
        partial = dataset.with_suffix(".download")
        urlretrieve(URL, partial)
        partial.replace(dataset)
    rows, labels, names, seen = [], [], [], {}
    with ZipFile(dataset) as archive:
        for folder, label in LABELS.items():
            files = sorted(n for n in archive.namelist() if Path(n).parent.name == folder
                           and Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
            if not files:
                raise ValueError(f"缺少 {folder} 圖片")
            print(folder, len(files), flush=True)
            for name in files:
                with archive.open(name) as stream, Image.open(stream) as source:
                    image = prepare(source)
                key = (image.size, hashlib.sha256(image.tobytes()).digest())
                if key in seen:
                    if seen[key] != label:
                        raise ValueError(f"標籤衝突：{name}")
                    continue
                seen[key] = label
                rows.append(vectors(image))
                labels.append(label)
                names.append(name)
    return rows, np.array(labels), names


def train():
    dataset = HERE / "realwaste.zip"
    rows, y, names = load_data(dataset)
    train_ids, test_ids = train_test_split(np.arange(len(y)), test_size=0.2,
                                           random_state=42, stratify=y)
    report = [f"訓練 {len(train_ids)} 張，保留測試 {len(test_ids)} 張，共四類"]
    models = []
    fig, ax = plt.subplots(figsize=(8, 5))
    for index, method in enumerate(METHODS):
        x = np.array([row[index] for row in rows])
        print(method, x.shape, flush=True)
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=40,
                            random_state=42, verbose=True)
        clf.fit(x[train_ids], y[train_ids])
        answer = y[test_ids]
        correct = clf.predict(x[test_ids]) == answer
        report.append(f"{method} 準確率：{correct.mean():.2%} ({correct.sum()}/{len(answer)})")
        for label in clf.classes_:
            mask = answer == label
            report.append(f"  {DISPLAY[label]}：{correct[mask].sum()}/{mask.sum()}")
        models.append(clf)
        ax.plot(range(1, len(clf.loss_curve_) + 1), clf.loss_curve_, 'o-', ms=3, label=method)
    print("\n".join(report))
    (HERE / "results.txt").write_text("\n".join(report), encoding="utf-8")
    joblib.dump(models, MODEL, compress=3)
    ax.set(title="Training Loss", xlabel="Iterations", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "training_loss.png", dpi=160)
    # 固定挑第一張保留測試照展示，兩組都用同一張。
    with ZipFile(dataset) as archive, archive.open(names[test_ids[0]]) as stream:
        with Image.open(stream) as source:
            sample = prepare(source)
        predict_garbage(sample, Path(names[test_ids[0]]).name, models)


def predict_garbage(image, name, models):
    inputs = vectors(image)
    fig = plt.figure(figsize=(11, 5.6), facecolor="white")
    photo = fig.add_axes([.025, .065, .45, .84])
    photo.imshow(image)
    photo.axis("off")
    for index, (method, clf) in enumerate(zip(METHODS, models)):
        probabilities = clf.predict_proba([inputs[index]])[0]
        order = np.argsort(-probabilities)
        labels = [DISPLAY[label] for label in clf.classes_]
        best = order[0]
        title = f"{labels[best]} ({probabilities[best]:.1%})"
        if index == 1:
            photo.set_title(title, fontsize=15)
        print(f"圖片：{name}  [{method}]\n辨識結果：{labels[best]}（信心度：{probabilities[best]:.2%}）")
        print("-" * 35)
        top = .91 - index * .46
        fig.text(.51, top, method, weight="bold", size=13, color="#48627c")
        fig.text(.51, top - .07, title, size=17, weight="bold")
        for rank, k in enumerate(order):
            print(f"  {labels[k]}: {probabilities[k]:.2%}")
            ypos = top - .145 - rank * .069
            color = "#086c63" if rank == 0 else "#415165"
            fig.text(.51, ypos, labels[k], size=12, color=color)
            fig.text(.96, ypos, f"{probabilities[k]:.2%}", ha="right", size=12, color=color)
    output = HERE / f"{Path(name).stem}_prediction.png"
    fig.savefig(output, dpi=180)
    print("結果圖：", output)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        train()
    else:
        if not MODEL.exists():
            sys.exit("請先執行 python improve_recycling.py 訓練，或將 four_materials.joblib 放在程式旁。")
        path = Path(sys.argv[1])
        if not path.exists() and not path.is_absolute():
            path = HERE / path
        with Image.open(path) as source:
            predict_garbage(prepare(source), path.name, joblib.load(MODEL))
    plt.show()
