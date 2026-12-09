"""回收量預測（改自 ML2.0_new.py：回傳結果，不再 print / 畫圖）"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

CSV_PATH = Path(__file__).resolve().parent / "data" / "回收量的數據2.0.csv"
LAG_COLS = ["lag1", "lag2", "lag3", "lag12"]
EXTRA_COLS = ["days_in_month", "avg_temp_c", "holiday_days", "population", "rainfall_mm"]
VALUE_COLS = ["value1", "value2", "value3", "value4", "value5"]

_df = None


def _load():
    global _df
    if _df is None:
        _df = pd.read_csv(CSV_PATH)
    return _df


def get_cities():
    return sorted(_load()["item2"].unique().tolist())


def prepare_data(city, value_col):
    data = _load()
    city_data = data[data["item2"] == city].copy()
    # 只保留月份資料，排除年度統計
    city_data = city_data[city_data["item1"].str.contains("月", na=False)].copy()
    if city_data.empty:
        raise ValueError(f"{city} 沒有月資料")

    year = city_data["item1"].str.split("年").str[0].astype(int)
    month = city_data["item1"].str.split("年").str[1].str.replace("月", "").astype(int)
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

    # 額外特徵：先前後填補；整欄都沒資料的特徵（例如苗栗縣的降雨量）直接不用
    extra = city_data[EXTRA_COLS].ffill().bfill()
    dropped = [c for c in EXTRA_COLS if extra[c].isna().all()]
    used_extra = [c for c in EXTRA_COLS if c not in dropped]
    city_data[EXTRA_COLS] = extra

    for k in (1, 2, 3, 12):
        city_data[f"lag{k}"] = city_data[value_col].shift(k)

    feature_cols = LAG_COLS + used_extra
    city_data = city_data.dropna(subset=feature_cols)
    return city_data, feature_cols, used_extra, dropped


def predict_one(city, value_col):
    data, feature_cols, used_extra, dropped = prepare_data(city, value_col)

    train, test = data.iloc[:-12], data.iloc[-12:]
    model = LinearRegression().fit(train[feature_cols], train[value_col])
    predictions = model.predict(test[feature_cols])
    score = r2_score(test[value_col], predictions)

    # 用全部資料重新訓練，預測下一個月
    model = LinearRegression().fit(data[feature_cols], data[value_col])
    nxt = {
        "lag1": data[value_col].iloc[-1],
        "lag2": data[value_col].iloc[-2],
        "lag3": data[value_col].iloc[-3],
        "lag12": data[value_col].iloc[-12],
    }
    for col in used_extra:
        nxt[col] = data[col].iloc[-1]
    nxt = pd.DataFrame([nxt], columns=feature_cols)
    next_month = data["date"].iloc[-1] + pd.DateOffset(months=1)
    next_pred = float(model.predict(nxt)[0])

    rows = [
        {
            "month": d.strftime("%Y-%m"),
            "actual": int(a),
            "predicted": int(round(p)),
            "lag1": int(l1),
            "lag12": int(l12),
        }
        for d, a, p, l1, l12 in zip(
            test["date"], test[value_col], predictions, test["lag1"], test["lag12"]
        )
    ]
    return {
        "city": city,
        "value": value_col,
        "months": int(len(data)),
        "train": int(len(train)),
        "test": int(len(test)),
        "r2": float(score),
        "rows": rows,
        "next_month": next_month.strftime("%Y-%m"),
        "next_prediction": round(next_pred),
        "coefficients": [
            {"feature": f, "coef": float(c)} for f, c in zip(feature_cols, model.coef_)
        ],
        "dropped_features": dropped,
    }