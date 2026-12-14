
"""
用回收量預測的數據.csv

使用方式：
1. 預測單一縣市的單一指標：
   python flexible_prediction.py --city 桃園市 --value value1

2. 預測單一縣市的所有指標：
   python flexible_prediction.py --city 桃園市 --value all

3. 預測所有縣市的單一指標：
   python flexible_prediction.py --city all --value value1

4. 預測所有縣市的所有指標（預設）：
   python flexible_prediction.py

5. 顯示圖表：
   python flexible_prediction.py --city 桃園市 --value value1 --plot
"""

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd

from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error


class RecyclingPredictor:
    """回收量預測器：為特定縣市和指標建立預測模型"""

    def __init__(
        self,
        city: str,
        value_col: str,
        csv_path: str = "執行機關資源回收量.csv"
    ):
        self.city = city
        self.value_col = value_col
        self.csv_path = csv_path
        self.monthly_data = None
        self.model = None

        self.feature_cols = [
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_12"
        ]

    def load_and_prepare_data(self) -> pd.DataFrame:
        """讀取並準備特定縣市的月資料"""

        df = pd.read_csv(self.csv_path)

        city_data = df.loc[
            df["item2"].eq(self.city),
            ["item1", self.value_col]
        ].copy()

        # 民國年月轉西元日期
        date_parts = city_data["item1"].astype(str).str.extract(
            r"^\s*(\d{2,3})年\s*(\d{1,2})月\s*$"
        )

        monthly = city_data.loc[
            date_parts.notna().all(axis=1)
        ].copy()

        if monthly.empty:
            raise ValueError(f"{self.city} 沒有月資料")

        date_parts = date_parts.loc[monthly.index].astype(int)

        monthly["date"] = pd.to_datetime({
            "year": date_parts[0] + 1911,
            "month": date_parts[1],
            "day": 1
        })

        monthly[self.value_col] = pd.to_numeric(
            monthly[self.value_col],
            errors="raise"
        )

        monthly = monthly.sort_values("date").reset_index(drop=True)

        # 資料驗證
        if monthly["date"].duplicated().any():
            raise ValueError(f"{self.city} 有重複月份")

        expected = pd.date_range(
            monthly["date"].iloc[0],
            monthly["date"].iloc[-1],
            freq="MS"
        )

        if not monthly["date"].equals(
            pd.Series(expected, name="date")
        ):
            raise ValueError(f"{self.city} 有缺漏月份")

        if monthly[self.value_col].isna().any():
            raise ValueError(
                f"{self.city} 的 {self.value_col} 有缺值"
            )

        self.monthly_data = monthly

        return monthly

    def create_features(self) -> pd.DataFrame:
        """建立時間序列特徵（前 1、2、3、12 個月）"""

        if self.monthly_data is None:
            raise ValueError("請先執行 load_and_prepare_data()")

        data = self.monthly_data.copy()

        data["lag_1"] = data[self.value_col].shift(1)
        data["lag_2"] = data[self.value_col].shift(2)
        data["lag_3"] = data[self.value_col].shift(3)
        data["lag_12"] = data[self.value_col].shift(12)

        data = data.dropna(
            subset=self.feature_cols
        ).reset_index(drop=True)

        if len(data) <= 12 + len(self.feature_cols):
            raise ValueError(
                f"{self.city} 可訓練的月份太少"
            )

        return data

    def train_and_evaluate(self) -> Dict:
        """訓練模型並評估（最後 12 個月作測試）"""

        data = self.create_features()

        # 時序切分
        train = data.iloc[:-12]
        test = data.iloc[-12:]

        X_train = train[self.feature_cols]
        y_train = train[self.value_col]

        X_test = test[self.feature_cols]
        y_test = test[self.value_col]

        # 訓練模型
        model = make_pipeline(
            StandardScaler(),
            SVR(
                kernel="rbf",
                C=1.0,
                epsilon=0.1,
                gamma="scale"
            )
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # 用全部資料重新訓練最終模型
        final_model = make_pipeline(
            StandardScaler(),
            SVR(
                kernel="rbf",
                C=1.0,
                epsilon=0.1,
                gamma="scale"
            )
        )

        final_model.fit(
            data[self.feature_cols],
            data[self.value_col]
        )

        self.model = final_model

        # 預測下一個月
        next_features = pd.DataFrame([{
            "lag_1": self.monthly_data[self.value_col].iloc[-1],
            "lag_2": self.monthly_data[self.value_col].iloc[-2],
            "lag_3": self.monthly_data[self.value_col].iloc[-3],
            "lag_12": self.monthly_data[self.value_col].iloc[-12],
        }], columns=self.feature_cols)

        next_month = (
            self.monthly_data["date"].iloc[-1]
            + pd.DateOffset(months=1)
        )

        next_prediction = final_model.predict(
            next_features
        )[0]

        return {
            "city": self.city,
            "value_col": self.value_col,
            "total_months": len(self.monthly_data),
            "train_size": len(train),
            "test_size": len(test),

            # 評估指標
            "r2_score": r2_score(y_test, predictions),
            "mae": mean_absolute_error(y_test, predictions),

            "test_actual": y_test.to_numpy(),
            "test_predicted": predictions,
            "test_dates": (
                test["date"]
                .dt.strftime("%Y-%m")
                .to_numpy()
            ),

            "next_month": next_month,
            "next_prediction": next_prediction,
            "X_test": X_test,
        }


def get_all_cities(
    csv_path: str = "執行機關資源回收量.csv"
) -> List[str]:
    """取得所有縣市名稱"""

    df = pd.read_csv(csv_path)

    cities = df["item2"].unique().tolist()

    return sorted(cities)


def predict_single(
    city: str,
    value_col: str,
    show_plot: bool = False,
    show_r2_list: bool = True
) -> Dict:
    """預測單一縣市的單一指標"""

    try:
        predictor = RecyclingPredictor(
            city,
            value_col
        )

        predictor.load_and_prepare_data()

        result = predictor.train_and_evaluate()

        # 顯示結果
        print(f"\n{'='*70}")
        print(f"縣市：{city}  |  指標：{value_col}")
        print(f"{'='*70}")

        print(f"資料期間：{result['total_months']} 個月")

        print(
            f"訓練 {result['train_size']} 筆，"
            f"測試 {result['test_size']} 筆"
        )

        print(f"SVR R²：{result['r2_score']:.6f}")
        print(f"MAE：{result['mae']:,.2f}")

        comparison = pd.DataFrame({
            "月份": result["test_dates"],
            "實際": result["test_actual"],
            "預測": np.round(
                result["test_predicted"]
            ).astype(int),
            "沿用上月": result["X_test"]["lag_1"].to_numpy(),
            "沿用去年同月": result["X_test"]["lag_12"].to_numpy(),
        })

        print("\n最後 12 個月測試結果：")
        print(comparison.to_string(index=False))

        next_month = result["next_month"]

        print(
            f"\n下一個月預測（{next_month:%Y-%m}，"
            f"民國 {next_month.year - 1911} 年 "
            f"{next_month.month} 月）"
        )

        print(
            f"{value_col} 預測值："
            f"{result['next_prediction']:,.0f}"
        )

        # 繪圖
        if show_plot:
            import matplotlib.pyplot as plt

            plt.rcParams["font.sans-serif"] = [
                "Microsoft JhengHei",
                "Arial"
            ]

            plt.rcParams["axes.unicode_minus"] = False

            plt.figure(figsize=(8, 6))

            plt.scatter(
                result["test_actual"],
                result["test_predicted"],
                color="orange",
                alpha=0.7
            )

            low = min(
                result["test_actual"].min(),
                result["test_predicted"].min()
            )

            high = max(
                result["test_actual"].max(),
                result["test_predicted"].max()
            )

            plt.plot(
                [low, high],
                [low, high],
                "k--",
                label="完美預測線"
            )

            plt.xlabel(f"實際 {value_col}")
            plt.ylabel(f"預測 {value_col}")

            plt.title(
                f"{city} - {value_col} 預測結果（最後 12 個月）"
            )

            plt.legend()
            plt.tight_layout()
            plt.show()

        # 收集單次預測的 R²
        r2_values = [
            float(result["r2_score"])
        ]

        if show_r2_list:
            print("\nR² list：")
            print(r2_values)

        return result

    except Exception as e:
        print(
            f"預測 {city} - {value_col} 時發生錯誤：{e}"
        )

        return None


def predict_multiple(
    cities: List[str],
    value_cols: List[str],
    show_plot: bool = False
):
    """批量預測多個縣市和指標，並計算平均評估指標"""

    results = {}

    # 收集所有成功預測的 R²
    r2_values = []

    for city in cities:

        for value_col in value_cols:

            key = f"{city}_{value_col}"

            # 批量預測時不逐筆輸出 R² list
            result = predict_single(
                city,
                value_col,
                show_plot=False,
                show_r2_list=False
            )

            if result is not None:

                results[key] = result

                # 只收集 R² 數值
                r2_values.append(
                    float(result["r2_score"])
                )

    # 沒有成功的預測結果
    if not results:

        print(
            "\n沒有任何成功的預測結果，"
            "無法計算平均指標。"
        )

        print("\n所有成功預測的 R² list：")
        print(r2_values)

        return results

    # ==========================================
    # 建立彙總資料
    # ==========================================

    summary_data = []

    for key, result in results.items():

        summary_data.append({
            "縣市": result["city"],
            "指標": result["value_col"],
            "R²": result["r2_score"],
            "MAE": result["mae"],
            "下月預測": result["next_prediction"],
        })

    summary_df = pd.DataFrame(summary_data)

    # ==========================================
    # 第一部分：各縣市、各指標的評估結果
    # ==========================================

    print(f"\n\n{'='*80}")
    print("SVR 各縣市預測結果")
    print(f"{'='*80}")

    display_df = summary_df.copy()

    display_df["R²"] = display_df["R²"].map(
        lambda x: f"{x:.3f}"
    )

    display_df["MAE"] = display_df["MAE"].map(
        lambda x: f"{x:,.2f}"
    )

    display_df["下月預測"] = display_df["下月預測"].map(
        lambda x: f"{x:,.0f}"
    )

    print(display_df.to_string(index=False))

    # ==========================================
    # 第二部分：各指標平均 R²、MAE
    # ==========================================

    print(f"\n\n{'='*80}")
    print("各指標平均評估結果")
    print(f"{'='*80}")

    value_summary = summary_df.groupby("指標").agg(
        成功預測縣市數=("縣市", "nunique"),
        平均_R2=("R²", "mean"),
        平均_MAE=("MAE", "mean")
    ).reset_index()

    display_value_summary = value_summary.copy()

    display_value_summary["平均_R2"] = (
        display_value_summary["平均_R2"]
        .map(lambda x: f"{x:.3f}")
    )

    display_value_summary["平均_MAE"] = (
        display_value_summary["平均_MAE"]
        .map(lambda x: f"{x:,.2f}")
    )

    print(display_value_summary.to_string(index=False))

    # ==========================================
    # 第三部分：所有縣市、所有指標的整體平均
    # ==========================================

    print(f"\n\n{'='*80}")
    print("整體平均評估結果")
    print(f"{'='*80}")

    overall_r2 = summary_df["R²"].mean()
    overall_mae = summary_df["MAE"].mean()

    print(f"成功預測組合數：{len(summary_df)}")
    print(f"整體平均 R²：{overall_r2:.3f}")
    print(f"整體平均 MAE：{overall_mae:,.2f}")

    print(
        "\n注意：整體平均 MAE 是跨縣市、"
        "跨指標的算術平均。"
    )

    print(
        "由於不同指標可能具有不同數值尺度，"
        "建議主要參考各指標的平均 MAE。"
    )

    # ==========================================
    # 第四部分：輸出純 R² list
    # ==========================================

    print(f"\n\n{'='*80}")
    print("所有成功預測的 R² list")
    print(f"{'='*80}")

    print(r2_values)

    return results


def main():

    parser = argparse.ArgumentParser(
        description="彈性回收量預測系統"
    )

    parser.add_argument(
        "--city",
        type=str,
        default="all",
        help="縣市名稱，或 'all' 預測所有縣市"
    )

    parser.add_argument(
        "--value",
        type=str,
        default="all",
        help="指標名稱 (value1-5)，或 'all' 預測所有指標"
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="顯示圖表（僅單一預測時有效）"
    )

    args = parser.parse_args()

    # 取得所有縣市
    all_cities = get_all_cities()

    # 決定要預測的縣市
    if args.city == "all":

        target_cities = all_cities

    elif args.city in all_cities:

        target_cities = [args.city]

    else:

        print(f"錯誤：找不到縣市 '{args.city}'")

        print(
            f"可用的縣市：{', '.join(all_cities)}"
        )

        return

    # 決定要預測的指標
    all_values = [
        "value1",
        "value2",
        "value3",
        "value4",
        "value5"
    ]

    if args.value == "all":

        target_values = all_values

    elif args.value in all_values:

        target_values = [args.value]

    else:

        print(
            f"錯誤：指標必須是 value1-5 或 'all'，"
            f"你輸入的是 '{args.value}'"
        )

        return

    # 執行預測
    if (
        len(target_cities) == 1
        and len(target_values) == 1
    ):

        # 單一預測，可顯示圖表
        predict_single(
            target_cities[0],
            target_values[0],
            args.plot
        )

    else:

        # 批量預測
        predict_multiple(
            target_cities,
            target_values,
            args.plot
        )


if __name__ == "__main__":
    main()
