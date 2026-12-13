"""垃圾辨識：同時使用
   - predict.py 的 9 類模型（garbage_model.joblib + labels.json，64x64 像素）
   - improve_recycling.py 的 4 類模型（course_model.joblib，顏色＋邊緣特徵）
   兩個模型各預測一次，回傳信心度最高的那一個的結果。"""
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps

import importlib.util

def _load_describe():
    path = Path(__file__).resolve().parent / "影像辨識改善工程最高%數.py"
    spec = importlib.util.spec_from_file_location("improve_recycling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # 檔案內的下載與訓練只在直接執行時才會跑
    return module.describe

describe = _load_describe()

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "models"]
IMG_SIZE = (64, 64)

LABEL_ZH = {
    "Cardboard": "紙板", "Food Organics": "廚餘", "Glass": "玻璃",
    "Metal": "金屬", "Miscellaneous Trash": "其他垃圾", "Paper": "紙類",
    "Plastic": "塑膠", "Textile Trash": "紡織品", "Vegetation": "植物",
}

_cache = {}


def _find(name):
    for d in SEARCH_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def _load(name):
    if name not in _cache:
        path = _find(name)
        _cache[name] = joblib.load(path) if path else None
    return _cache[name]


def _labels9():
    path = _find("labels.json")
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rank(classes, probs, translate):
    order = np.argsort(probs)[::-1]
    return [
        {
            "label": str(classes[i]),
            "label_zh": translate(str(classes[i])),
            "probability": float(probs[i]),
        }
        for i in order
    ]


def predict_image(stream):
    with Image.open(stream) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")

    candidates = []

    # 模型 A：predict.py 的 9 類模型
    clf9, names9 = _load("garbage_model.joblib"), _labels9()
    if clf9 is not None and names9 is not None:
        vec = (np.asarray(image.resize(IMG_SIZE), dtype=np.float32) / 255.0).reshape(1, -1)
        probs = clf9.predict_proba(vec)[0]
        candidates.append(("9 類辨識模型", _rank(names9, probs, lambda s: LABEL_ZH.get(s, s))))

    # 模型 B：improve_recycling.py 的 4 類模型（類別名稱本身就是中文）
    clf4 = _load("course_model.joblib")
    if clf4 is not None:
        probs = clf4.predict_proba([describe(image)])[0]
        candidates.append(("4 類回收模型", _rank(clf4.classes_, probs, lambda s: s)))

    if not candidates:
        raise FileNotFoundError("找不到模型檔（garbage_model.joblib 或 course_model.joblib）")

    # 選出最高信心度的模型結果
    name, results = max(candidates, key=lambda c: c[1][0]["probability"])
    for r in results:
        r["model"] = name
    return results