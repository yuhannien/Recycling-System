##回收量預測，用回收量的數據2.0.csv

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


LAG_COLS = ["lag1", "lag2", "lag3", "lag12"]
EXTRA_COLS = [
    "days_in_month",
    "avg_temp_c",
    "holiday_days",
    "population",
    "rainfall_mm",
]

### 資料處理，傳入ex.: "台北市", "value1"
def prepare_data(city, value_col):
    data = pd.read_csv('回收量的數據2.0.csv')

    # 只保留指定縣市和所需欄位
    city_data = data[data["item2"] == city].copy()
    # 只保留月份資料，排除年度統計資料
    city_data = city_data[city_data["item1"].str.contains("月", na=False)].copy()

    # 民國年月轉西元日期
    year = city_data["item1"].str.split("年").str[0].astype(int)
    month = city_data["item1"].str.split("年").str[1].str.replace("月", "").astype(int)

    city_data["date"] = pd.to_datetime({
        "year": year + 1911,
        "month": month,
        "day": 1
    })
    # 按日期排序
    city_data = city_data.sort_values("date").reset_index(drop=True)

    # 將回收量轉換為數值
    city_data[value_col] = pd.to_numeric(city_data[value_col])

    ##檢查資料有沒有錯誤
    if len(city_data) == 0:
        raise ValueError(f"{city} 沒有月資料")
    if city_data["date"].duplicated().any():
        raise ValueError(f"{city} 有重複月份")

    expected = pd.date_range(
        city_data["date"].iloc[0],
        city_data["date"].iloc[-1],
        freq="MS",
    )
    #城市和value有缺值直接回報
    if len(city_data) != len(expected):
        raise ValueError(f"{city} 有缺漏月份")
    if city_data[value_col].isna().any():
        raise ValueError(f"{city} 的 {value_col} 有缺值")
    ##填補缺值
    city_data[EXTRA_COLS] = city_data[EXTRA_COLS].ffill().bfill()

    ##建立lag1, lag2, lag3, lag12 四個欄位
    city_data["lag1"] = city_data[value_col].shift(1)
    city_data["lag2"] = city_data[value_col].shift(2)
    city_data["lag3"] = city_data[value_col].shift(3)
    city_data["lag12"] = city_data[value_col].shift(12)

    feature_cols = LAG_COLS + EXTRA_COLS
    #刪除有缺值的資料(因為lag1, lag2, lag3, lag12會造成前12個月的資料有缺值，其實就是刪除前12列)
    city_data = city_data.dropna(subset=feature_cols)

    return city_data, feature_cols

###訓練模型、預測單一縣市單一value，並輸出結果
def predict_one(city, value_col, show_plot=False):
    try:
        #data=city_data, feature_cols=feature_cols
        data, feature_cols = prepare_data(city, value_col)

        #切割訓練集和測試集，最後12個月為測試集
        train = data.iloc[:-12]
        test = data.iloc[-12:]
        train_x = train[feature_cols]
        train_y = train[value_col]
        test_x = test[feature_cols]
        test_y = test[value_col]

        #####第一次：預測最後十二個月
        model = LinearRegression()
        # 訓練模型
        model.fit(train_x, train_y)
        predictions = model.predict(test_x)
        #####第二次：預測下一個月
        model = LinearRegression()
        model.fit(data[feature_cols], data[value_col])
        #建立lag1、lag2、lag3、lag12的欄位，並將最後一筆資料的lag1、lag2、lag3、lag12值放入next_features字典中
        next_features = {}

        next_features["lag1"] = data[value_col].iloc[-1]
        next_features["lag2"] = data[value_col].iloc[-2]
        next_features["lag3"] = data[value_col].iloc[-3]
        next_features["lag12"] = data[value_col].iloc[-12]
        for col in EXTRA_COLS:
            next_features[col] = data[col].iloc[-1]
        #將next_features轉換為DataFrame資料型態，並指定欄位名稱為feature_cols
        next_features = pd.DataFrame([next_features], columns=feature_cols)
        
        next_month = data["date"].iloc[-1] + pd.DateOffset(months=1)
        ##預測下個月回收量
        next_prediction = model.predict(next_features)[0]
        score = r2_score(test_y, predictions)

        ## 計算迴歸係數
        importance = pd.DataFrame({
            "特徵": feature_cols,
            "係數": model.coef_,
        })

        #############
        #輸出
        print(f"\n{'=' * 70}")
        print("縣市：", city)
        print("指標：", value_col)
        print(f"{'=' * 70}")
        print(f"資料期間：{len(data)} 個月")
        print(f"訓練 {len(train)} 筆，測試 {len(test)} 筆")
        print("R2：", round(score, 3))

        print("\n特徵重要性（迴歸係數）：")
        print(importance.to_string(index=False))

        comparison = pd.DataFrame({
            "月份": test["date"].dt.strftime("%Y-%m").to_numpy(),
            "實際": test_y.to_numpy(),
            "預測": np.round(predictions).astype(int),
            "沿用上月": test_x["lag1"].to_numpy(),
            "沿用去年同月": test_x["lag12"].to_numpy(),
        })
        print("\n最後 12 個月測試結果：")
        print(comparison.to_string(index=False))

        print(
            f"\n下一個月預測（{next_month:%Y-%m}）"
        )
        print(f"{value_col} 預測值：{next_prediction:,.0f}")

        #####畫圖
        if show_plot:
            import matplotlib.pyplot as plt

            plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei"]
            plt.rcParams["axes.unicode_minus"] = False

            # 圖一：實際值與預測值散點圖
            plt.figure()
            plt.scatter(test_y, predictions, color="orange", alpha=0.7)
            plt.xlabel("實際值")
            plt.ylabel("預測值")
            plt.title(f"{city}－預測值與實際值")

            # 圖二：按月份比較的折線圖
            plt.figure()
            plt.plot(test["date"], test_y, marker="o", label="實際值")
            plt.plot(test["date"], predictions, marker="o", label="預測值")
            plt.xlabel("月份")
            plt.ylabel(value_col)
            plt.title(f"{city}－最後 12 個月")
            plt.legend()
            plt.xticks(test["date"], test["date"].dt.strftime("%Y-%m"), rotation=45)
            plt.tight_layout()

            plt.show()

        return {
            "city": city,
            "value_col": value_col,
            "score": score,
            "next_prediction": next_prediction,
        }

    except Exception as error:
        print(f"預測 {city} - {value_col} 時發生錯誤：{error}")
        return None

##預測多個縣市和多個指標
def predict_many(cities, value_cols):
    results = []

    for city in cities:
        for value_col in value_cols:
            ###呼叫predict_one函數，並將show_plot設為False
            result = predict_one(city, value_col, show_plot=False)
            if result:
                results.append(result)

    print(f"\n\n{'=' * 70}")
    print("彙總報告")
    print(f"{'=' * 70}")

    if results:
        summary_list = []

    for result in results: 
        row = {
        "縣市": result["city"],
        "指標": result["value_col"],
        "R2": f'{result["score"]:.3f}',
        "下月預測": f'{result["next_prediction"]:,.0f}'
        }
        summary_list.append(row)

    summary = pd.DataFrame(summary_list)
    print(summary.to_string(index=False))

    return results

#####
#如果預測單一城市單一value，則畫圖；如果預測多個城市或多個value，則不畫圖
def main():
    all_cities = [
        "南投縣", "嘉義市", "嘉義縣", "基隆市", "宜蘭縣", "屏東縣",
        "彰化縣", "新北市", "新竹市", "新竹縣", "桃園市", "澎湖縣",
        "臺中市", "臺北市", "臺南市", "臺東縣", "花蓮縣", "苗栗縣",
        "連江縣", "金門縣", "雲林縣", "高雄市"
    ]
    all_values = ["value1", "value2", "value3", "value4", "value5"]

    # 接收使用者輸入
    user_input = input("你要預測的城市和value是(如果是全部請輸入all)：")

    # 將輸入的字串拆開
    parts = user_input.split()

    if parts == ["all"]:
        target_cities = all_cities
        target_values = all_values

    elif len(parts) == 2:
        city = parts[0]
        value = parts[1]

        # 判斷縣市
        if city == "all":
            target_cities = all_cities
        elif city in all_cities:
            target_cities = [city]
        else:
            print("找不到這個縣市")
            return

        # 判斷指標
        if value == "all":
            target_values = all_values
        elif value in all_values:
            target_values = [value]
        else:
            print("指標必須是 value1-5 或 all")
            return

    else:
        print("輸入格式錯誤")
        return

    # 單一預測：輸出結果並畫圖
    if len(target_cities) == 1 and len(target_values) == 1:
        predict_one(target_cities[0], target_values[0], show_plot=True)

    # 批次預測：輸出結果，不畫圖
    else:
        predict_many(target_cities, target_values)


if __name__ == "__main__":
    main()
