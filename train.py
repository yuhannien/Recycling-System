import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

CLASS_NAMES = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (64, 64)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def img_to_vector(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as img:
        img = img.convert("RGB").resize(IMG_SIZE)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.flatten()


# 1. 讀取 9 個類別資料夾的圖片
X_list = []
y_list = []

for label_idx, folder_name in enumerate(CLASS_NAMES):
    folder_path = BASE_DIR / folder_name
    if not folder_path.exists():
        raise FileNotFoundError(f"找不到資料夾：{folder_path}")

    for file_path in sorted(folder_path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in VALID_EXTS:
            try:
                X_list.append(img_to_vector(file_path))
                y_list.append(label_idx)
            except Exception as exc:
                print(f"略過損毀或無法讀取的檔案 {file_path.name}：{exc}")

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int64)
print(f"共載入 {len(X)} 張圖片，分為 {len(CLASS_NAMES)} 個類別。")

# 2. 切分 80% 訓練集、20% 驗證集
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. 建立並訓練神經網路分類器
clf = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    max_iter=40,
    random_state=42,
    verbose=True,
)
clf.fit(X_train, y_train)

# 4. 評估驗證集準確率
val_pred = clf.predict(X_val)
val_acc = accuracy_score(y_val, val_pred)
print(f"\n驗證集準確率：{val_acc:.4f}")

# 5. 繪製訓練損失曲線
plt.figure()
plt.plot(range(1, len(clf.loss_curve_) + 1), clf.loss_curve_, "bo-", label="Training Loss")
plt.title("Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

# 6. 儲存模型與類別名稱
joblib.dump(clf, BASE_DIR / "garbage_model.joblib")
with open(BASE_DIR / "labels.json", "w", encoding="utf-8") as f:
    json.dump(CLASS_NAMES, f, ensure_ascii=False, indent=2)

print("已儲存 garbage_model.joblib 與 labels.json")