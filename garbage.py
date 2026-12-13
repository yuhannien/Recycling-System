"""垃圾辨識：使用「影像辨識改善工程最高%數.py」訓練出的 four_materials.joblib
   內含兩個 4 類模型（RGB、HSV + Edges），取信心度最高的結果顯示。"""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # 網站不需要彈出視窗

import joblib
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "models"]
IMPROVE_FILE = "影像辨識改善工程最高%數.py"  # 檔名含 %，只能用路徑載入
MODEL_FILE = "four_materials.joblib"

_cache = {}


def _find(name):
    for d in SEARCH_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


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


def _models():
    if "models" not in _cache:
        path = _find(MODEL_FILE)
        _cache["models"] = joblib.load(path) if path else None
    return _cache["models"]


def predict_image(stream):
    improve, models = _improve_module(), _models()
    if improve is None:
        raise FileNotFoundError(f"找不到 {IMPROVE_FILE}")
    if models is None:
        raise FileNotFoundError("找不到 four_materials.joblib，請先執行一次「影像辨識改善工程最高%數.py」訓練模型")

    with Image.open(stream) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")

    inputs = improve.vectors(image)  # (RGB 像素向量, HSV＋邊緣特徵)
    candidates = []
    for method, clf, x in zip(improve.METHODS, models, inputs):
        probs = clf.predict_proba([x])[0]
        order = np.argsort(probs)[::-1]
        zh = [str(c) for c in clf.classes_]            # 紙類 / 金屬 / 玻璃 / 塑膠
        en = [improve.DISPLAY[c] for c in zh]
        candidates.append([
            {"label": en[i], "label_zh": zh[i],
             "probability": float(probs[i]), "model": f"辨識方式：{method}"}
            for i in order
        ])

    # 取信心度最高的那一組
    return max(candidates, key=lambda c: c[0]["probability"])