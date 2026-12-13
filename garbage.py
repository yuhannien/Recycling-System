"""垃圾辨識：同時比較三個模型，顯示信心度最高的結果
   - predict.py 的 9 類模型（garbage_model.joblib + labels.json）
   - 影像辨識改善工程最高%數.py 的兩個 4 類模型（four_materials.joblib：RGB、HSV + Edges）"""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "models"]
IMG_SIZE = (64, 64)
IMPROVE_FILE = "影像辨識改善工程最高%數.py"  # 檔名含 %，只能用路徑載入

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


def _improve_module():
    if "improve" not in _cache:
        path = _find(IMPROVE_FILE)
        if path is None:
            _cache["improve"] = None
        else:
            spec = importlib.util.spec_from_file_location("improve_recycling", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # 下載與訓練只在直接執行時才會跑
            _cache["improve"] = module
    return _cache["improve"]


def _labels9():
    path = _find("labels.json")
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rank(names_en, names_zh, probs, model_name):
    order = np.argsort(probs)[::-1]
    return [
        {
            "label": names_en[i],
            "label_zh": names_zh[i],
            "probability": float(probs[i]),
            "model": model_name,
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
        zh = [LABEL_ZH.get(n, n) for n in names9]
        candidates.append(_rank(names9, zh, probs, "9 類辨識模型"))

    # 模型 B、C：改善版的 RGB 與 HSV + Edges（4 類）
    improve, models = _improve_module(), _load("four_materials.joblib")
    if improve is not None and models is not None:
        inputs = improve.vectors(image)  # (像素向量, 顏色＋邊緣特徵)
        for method, clf, x in zip(improve.METHODS, models, inputs):
            probs = clf.predict_proba([x])[0]
            zh = [str(c) for c in clf.classes_]
            en = [improve.DISPLAY[c] for c in zh]
            candidates.append(_rank(en, zh, probs, f"4 類模型（{method}）"))

    if not candidates:
        raise FileNotFoundError("找不到模型檔（garbage_model.joblib 或 four_materials.joblib）")

    # 取信心度最高的那一組結果
    return max(candidates, key=lambda c: c[0]["probability"])