"""垃圾影像辨識（改自 predict.py：回傳結果，不再 print / 畫圖）"""
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "garbage_model.joblib"
LABELS_PATH = BASE_DIR / "labels.json"
IMG_SIZE = (64, 64)  # 必須與 train.py 相同

LABEL_ZH = {
    "Cardboard": "紙板",
    "Food Organics": "廚餘",
    "Glass": "玻璃",
    "Metal": "金屬",
    "Miscellaneous Trash": "其他雜物",
    "Paper": "紙類",
    "Plastic": "塑膠",
    "Textile Trash": "紡織品",
    "Vegetation": "植物",
}

_clf = None
_labels = None


def _load():
    global _clf, _labels
    if _clf is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("找不到 garbage_model.joblib，請先執行 train.py 並把模型放到網站資料夾")
        _clf = joblib.load(MODEL_PATH)
        _labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return _clf, _labels


def predict_image(file_obj):
    clf, labels = _load()
    with Image.open(file_obj) as img:
        img = img.convert("RGB").resize(IMG_SIZE)
        vec = (np.asarray(img, dtype=np.float32) / 255.0).flatten().reshape(1, -1)
    probs = clf.predict_proba(vec)[0]
    order = np.argsort(probs)[::-1]
    return [
        {
            "label": labels[i],
            "label_zh": LABEL_ZH.get(labels[i], labels[i]),
            "probability": float(probs[i]),
        }
        for i in order
    ]