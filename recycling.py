"""回收量預測：改寫自 ML2.0_new.py，供網站呼叫（不再用 input()/print，改成回傳 dict）。"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

BASE_DIR = Path(__file__).resolve().parent
CSV_CANDIDATES = ["回收量的數據2.0.csv", "回收量預測的數據.csv"]  # 優先用 2.0
VALUE_COLS = ["value1", "value2", "value3", "value4", "value5"]
LAG_COLS = ["lag1", "lag2", "lag3", "lag12"]
EXTRA_COLS = ["days_in_month", "avg_temp_c", "holiday_days", "population", "rainfall_mm"]
# 下個月沒有實際資料時：這幾欄用「去年同月」代入（氣溫、降雨、假日有季節性）
SEASONAL_EXTRA = {"avg_temp_c", "holiday_days", "rainfall_mm"}


def _csv_path():
    for name in CSV_CANDIDATES:
        for folder in (BASE_DIR, BASE_DIR / "data"):
            if (folder / name).exists():
                return folder / name
    raise FileNotFoundError("找不到 回收量的數據2.0.csv")


@lru_cache(maxsize=1)
def _load():
    return pd.read_csv(_csv_path(), encoding="utf-8-sig")


def get_cities():
    data = _load()
    return sorted(data["item2"].dropna().unique().tolist())


def prepare_data(city, value_col):
    data = _load()
    city_data = data[data["item2"] == city].copy()
    # 只保留月份資料，排除年度統計
    city_data = city_data[city_data["item1"].str.contains("月", na=False)].copy()
    if len(city_data) == 0:
        raise ValueError(f"{city} 沒有月資料")

    # 民國年月 → 西元日期（"110年 8月" → 2021-08-01）
    year = city_data["item1"].str.split("年").str[0].str.strip().astype(int)
    month = city_data["item1"].str.split("年").str[1].str.replace("月", "").str.strip().astype(int)
    city_data["date"] = pd.to_datetime({"year": year + 1911, "month": month, "day": 1})
    city_data = city_data.sort_values("date").reset_index(drop=True)
    city_data[value_col] = pd.to_numeric(city_data[value_col])

    if city_data["date"].duplicated().any():
        raise ValueError(f"{city} 有重複月份")
    expected = pd.date_range(city_data["date"].iloc[0], city_data["date"].iloc[-1], freq="MS")
    if len(city_data) != len(expected):
        raise ValueError(f"{city} 有缺漏月份")
    if city_data[value_col].isna().any():
        raise ValueError(f"{city} 的 {value_col} 有缺值")

    # 當月天數由日期直接算，不依賴 CSV
    city_data["days_in_month"] = city_data["date"].dt.days_in_month

    # 該縣市整欄沒有資料（或 CSV 沒這欄）的特徵 → 不使用，並回報給網頁
    extra_cols, dropped = [], []
    for col in EXTRA_COLS:
        if col in city_data.columns:
            city_data[col] = pd.to_numeric(city_data[col], errors="coerce")
        if col in city_data.columns and city_data[col].notna().any():
            city_data[col] = city_data[col].ffill().bfill()
            extra_cols.append(col)
        else:
            dropped.append(col)

    for n in (1, 2, 3, 12):
        city_data[f"lag{n}"] = city_data[value_col].shift(n)

    feature_cols = LAG_COLS + extra_cols
    city_data = city_data.dropna(subset=feature_cols)
    if len(city_data) <= 24:
        raise ValueError(f"{city} 的資料太少，無法預測")
    return city_data, feature_cols, dropped


def predict_one(city, value_col):
    data, feature_cols, dropped = prepare_data(city, value_col)

    # 最後 12 個月當測試集
    train, test = data.iloc[:-12], data.iloc[-12:]
    model = LinearRegression().fit(train[feature_cols], train[value_col])
    predictions = model.predict(test[feature_cols])
    r2 = float(r2_score(test[value_col], predictions))

    # 用全部資料重新訓練，預測下一個月
    model = LinearRegression().fit(data[feature_cols], data[value_col])
    next_month = data["date"].iloc[-1] + pd.DateOffset(months=1)
    nxt = {
        "lag1": data[value_col].iloc[-1],
        "lag2": data[value_col].iloc[-2],
        "lag3": data[value_col].iloc[-3],
        "lag12": data[value_col].iloc[-12],
    }
    for col in feature_cols:
        if col in LAG_COLS:
            continue
        if col == "days_in_month":
            nxt[col] = next_month.days_in_month
        elif col in SEASONAL_EXTRA:
            nxt[col] = data[col].iloc[-12]
        else:  # population 等：沿用最新一筆
            nxt[col] = data[col].iloc[-1]
    next_pred = float(model.predict(pd.DataFrame([nxt], columns=feature_cols))[0])

    rows = [
        {
            "month": d.strftime("%Y-%m"),
            "actual": float(a),
            "predicted": float(p),
            "lag1": float(l1),
            "lag12": float(l12),
        }
        for d, a, p, l1, l12 in zip(
            test["date"], test[value_col], np.round(predictions), test["lag1"], test["lag12"]
        )
    ]
    return {
        "city": city,
        "value_col": value_col,
        "next_month": next_month.strftime("%Y-%m"),
        "next_prediction": next_pred,
        "r2": r2,
        "months": int(len(data)),
        "rows": rows,
        "coefficients": [
            {"feature": f, "coef": float(c)} for f, c in zip(feature_cols, model.coef_)
        ],
        "dropped_features": dropped,
    }