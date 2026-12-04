"""用回收量的數據2.0.csv

使用方式：
1. 預測單一縣市的單一指標：
   python final.py --city 桃園市 --value value1
   
2. 預測單一縣市的所有指標：
   python final.py --city 桃園市 --value all
   
3. 預測所有縣市的單一指標：
   python final.py --city all --value value1
   
4. 預測所有縣市的所有指標（預設）：
   python final.py

5. 顯示圖表：
   python final.py --city 桃園市 --value value1 --plot
"""

import sys
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


class RecyclingPredictorFinal:
    """回收量預測器：使用額外特徵建立預測模型"""
    
    def __init__(self, city: str, value_col: str, csv_path: str = "回收量的數據2.0.csv"):
        self.city = city
        self.value_col = value_col
        self.csv_path = csv_path
        self.monthly_data = None
        self.model = None
        # 擴充特徵：lag features + 額外特徵
        self.lag_cols = ["lag_1", "lag_2", "lag_3", "lag_12"]
        self.extra_cols = ["days_in_month", "avg_temp_c", "holiday_days", "population", "rainfall_mm"]
        self.feature_cols = self.lag_cols + self.extra_cols
        
    def load_and_prepare_data(self) -> pd.DataFrame:
        """讀取並準備特定縣市的月資料"""
        df = pd.read_csv(self.csv_path)
        
        # 選擇該縣市的資料，包含所有欄位
        all_cols = ["item1", self.value_col] + self.extra_cols
        city_data = df.loc[df["item2"].eq(self.city), all_cols].copy()
        
        # 民國年月轉西元日期
        date_parts = city_data["item1"].astype(str).str.extract(
            r"^\s*(\d{2,3})年\s*(\d{1,2})月\s*$"
        )
        monthly = city_data.loc[date_parts.notna().all(axis=1)].copy()
        
        if monthly.empty:
            raise ValueError(f"{self.city} 沒有月資料")
            
        date_parts = date_parts.loc[monthly.index].astype(int)
        monthly["date"] = pd.to_datetime(
            {"year": date_parts[0] + 1911, "month": date_parts[1], "day": 1}
        )
        monthly[self.value_col] = pd.to_numeric(monthly[self.value_col], errors="raise")
        monthly = monthly.sort_values("date").reset_index(drop=True)
        
        # 資料驗證
        if monthly["date"].duplicated().any():
            raise ValueError(f"{self.city} 有重複月份")
            
        expected = pd.date_range(monthly["date"].iloc[0], monthly["date"].iloc[-1], freq="MS")
        if not monthly["date"].equals(pd.Series(expected, name="date")):
            raise ValueError(f"{self.city} 有缺漏月份")
            
        if monthly[self.value_col].isna().any():
            raise ValueError(f"{self.city} 的 {self.value_col} 有缺值")
        
        # 處理額外特徵的缺值：用前向填補（forward fill）
        for col in self.extra_cols:
            if col in monthly.columns:
                monthly[col] = monthly[col].ffill().bfill()
            
        self.monthly_data = monthly
        return monthly
    
    def create_features(self) -> pd.DataFrame:
        """建立時間序列特徵 + 額外特徵"""
        if self.monthly_data is None:
            raise ValueError("請先執行 load_and_prepare_data()")
            
        data = self.monthly_data.copy()
        
        # 建立 lag features
        data["lag_1"] = data[self.value_col].shift(1)
        data["lag_2"] = data[self.value_col].shift(2)
        data["lag_3"] = data[self.value_col].shift(3)
        data["lag_12"] = data[self.value_col].shift(12)
        
        # 只刪除 lag features 有缺值的列（額外特徵已經填補過了）
        data = data.dropna(subset=self.lag_cols).reset_index(drop=True)
        
        # 再次確保額外特徵沒有缺值（以防萬一）
        for col in self.extra_cols:
            if col in data.columns and data[col].isna().any():
                data[col] = data[col].fillna(data[col].mean())
        
        if len(data) <= 12 + len(self.feature_cols):
            raise ValueError(f"{self.city} 可訓練的月份太少")
            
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
        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        # 用全部資料重新訓練最終模型
        final_model = LinearRegression()
        final_model.fit(data[self.feature_cols], data[self.value_col])
        self.model = final_model
        
        # 預測下一個月（需要下個月的額外特徵）
        # 這裡我們使用最後一個月的額外特徵作為估計
        next_features_dict = {
            "lag_1": self.monthly_data[self.value_col].iloc[-1],
            "lag_2": self.monthly_data[self.value_col].iloc[-2],
            "lag_3": self.monthly_data[self.value_col].iloc[-3],
            "lag_12": self.monthly_data[self.value_col].iloc[-12],
        }
        
        # 加入額外特徵（使用最後一個月的值）
        for col in self.extra_cols:
            next_features_dict[col] = self.monthly_data[col].iloc[-1]
        
        next_features = pd.DataFrame([next_features_dict], columns=self.feature_cols)
        next_month = self.monthly_data["date"].iloc[-1] + pd.DateOffset(months=1)
        next_prediction = final_model.predict(next_features)[0]
        
        # 取得特徵重要性（迴歸係數）
        feature_importance = pd.DataFrame({
            "特徵": self.feature_cols,
            "係數": final_model.coef_
        }).sort_values("係數", key=abs, ascending=False)
        
        return {
            "city": self.city,
            "value_col": self.value_col,
            "total_months": len(self.monthly_data),
            "train_size": len(train),
            "test_size": len(test),
            "r2_score": r2_score(y_test, predictions),
            "test_actual": y_test.to_numpy(),
            "test_predicted": predictions,
            "test_dates": test["date"].dt.strftime("%Y-%m").to_numpy(),
            "next_month": next_month,
            "next_prediction": next_prediction,
            "X_test": X_test,
            "feature_importance": feature_importance,
        }


def get_all_cities(csv_path: str = "回收量的數據2.0.csv") -> List[str]:
    """取得所有縣市名稱"""
    df = pd.read_csv(csv_path)
    cities = df["item2"].unique().tolist()
    return sorted(cities)


def predict_single(city: str, value_col: str, show_plot: bool = False) -> Dict:
    """預測單一縣市的單一指標"""
    try:
        predictor = RecyclingPredictorFinal(city, value_col)
        predictor.load_and_prepare_data()
        result = predictor.train_and_evaluate()
        
        # 顯示結果
        print(f"\n{'='*70}")
        print(f"縣市：{city}  |  指標：{value_col}")
        print(f"{'='*70}")
        print(f"資料期間：{result['total_months']} 個月")
        print(f"訓練 {result['train_size']} 筆，測試 {result['test_size']} 筆")
        print(f"線性迴歸 R²：{result['r2_score']:.3f}")
        
        # 顯示特徵重要性
        print(f"\n特徵重要性（迴歸係數）：")
        print(result['feature_importance'].to_string(index=False))
        
        comparison = pd.DataFrame({
            "月份": result['test_dates'],
            "實際": result['test_actual'],
            "預測": np.round(result['test_predicted']).astype(int),
            "沿用上月": result['X_test']['lag_1'].to_numpy(),
            "沿用去年同月": result['X_test']['lag_12'].to_numpy(),
        })
        print("\n最後 12 個月測試結果：")
        print(comparison.to_string(index=False))
        
        next_month = result['next_month']
        print(f"\n下一個月預測（{next_month:%Y-%m}，民國 {next_month.year - 1911} 年 {next_month.month} 月）")
        print(f"{value_col} 預測值：{result['next_prediction']:,.0f}")
        
        # 繪圖
        if show_plot:
            import matplotlib.pyplot as plt
            plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial']
            plt.rcParams['axes.unicode_minus'] = False
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            
            # 左圖：預測效果散佈圖
            ax1.scatter(result['test_actual'], result['test_predicted'], color="orange", alpha=0.7, s=100)
            low = min(result['test_actual'].min(), result['test_predicted'].min())
            high = max(result['test_actual'].max(), result['test_predicted'].max())
            ax1.plot([low, high], [low, high], "k--", label="完美預測線")
            ax1.set_xlabel(f"實際 {value_col}", fontsize=12)
            ax1.set_ylabel(f"預測 {value_col}", fontsize=12)
            ax1.set_title(f"{city} - {value_col} 預測結果", fontsize=14)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 右圖：特徵重要性
            importance = result['feature_importance'].head(10)
            colors = ['red' if x < 0 else 'green' for x in importance['係數']]
            ax2.barh(importance['特徵'], importance['係數'], color=colors, alpha=0.7)
            ax2.set_xlabel("迴歸係數", fontsize=12)
            ax2.set_title("特徵重要性（前 10 名）", fontsize=14)
            ax2.axvline(0, color='black', linewidth=0.8)
            ax2.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            plt.show()
            
        return result
        
    except Exception as e:
        print(f"預測 {city} - {value_col} 時發生錯誤：{e}")
        return None


def predict_multiple(cities: List[str], value_cols: List[str], show_plot: bool = False):
    """批量預測多個縣市和指標的組合"""
    results = {}
    
    for city in cities:
        for value_col in value_cols:
            key = f"{city}_{value_col}"
            result = predict_single(city, value_col, show_plot=False)
            if result:
                results[key] = result
    
    # 彙總報告
    print(f"\n\n{'='*70}")
    print("彙總報告")
    print(f"{'='*70}")
    
    summary_data = []
    for key, result in results.items():
        if result:
            summary_data.append({
                "縣市": result['city'],
                "指標": result['value_col'],
                "R²": f"{result['r2_score']:.3f}",
                "下月預測": f"{result['next_prediction']:,.0f}",
            })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
    
    return results


def main():
    parser = argparse.ArgumentParser(description="最終回收量預測系統（使用額外特徵）")
    parser.add_argument("--city", type=str, default="all", help="縣市名稱，或 'all' 預測所有縣市")
    parser.add_argument("--value", type=str, default="all", help="指標名稱 (value1-5)，或 'all' 預測所有指標")
    parser.add_argument("--plot", action="store_true", help="顯示圖表（僅單一預測時有效）")
    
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
        print(f"可用的縣市：{', '.join(all_cities)}")
        return
    
    # 決定要預測的指標
    all_values = ["value1", "value2", "value3", "value4", "value5"]
    if args.value == "all":
        target_values = all_values
    elif args.value in all_values:
        target_values = [args.value]
    else:
        print(f"錯誤：指標必須是 value1-5 或 'all'，你輸入的是 '{args.value}'")
        return
    
    # 執行預測
    if len(target_cities) == 1 and len(target_values) == 1:
        # 單一預測，可顯示圖表
        predict_single(target_cities[0], target_values[0], args.plot)
    else:
        # 批量預測
        predict_multiple(target_cities, target_values, args.plot)


if __name__ == "__main__":
    main()
