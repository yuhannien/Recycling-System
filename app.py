import sys
print(sys.executable)
from flask import Flask, jsonify, render_template, request

import garbage
import recycling

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 上傳上限 8 MB

VALUE_LABELS = {
    "value1": "value1",
    "value2": "value2",
    "value3": "value3",
    "value4": "value4",
    "value5": "value5",
}


@app.route("/")
def home():
    # 主頁：系統介紹
    return render_template("home.html", page="home")


@app.route("/garbage")
def garbage_page():
    # 垃圾辨識（原本在 "/"，現在搬到 /garbage）
    return render_template("garbage.html", page="garbage")


@app.route("/forecast")
def forecast():
    return render_template("forecast.html", page="forecast")


@app.get("/api/options")
def options():
    try:
        cities = recycling.get_cities()
    except FileNotFoundError:
        return jsonify(error="找不到 data/回收量的數據2.0.csv"), 500
    return jsonify(
        cities=cities,
        values=[{"id": v, "name": VALUE_LABELS.get(v, v)} for v in recycling.VALUE_COLS],
    )


@app.get("/api/forecast")
def api_forecast():
    city = request.args.get("city", "")
    value = request.args.get("value", "")
    if value not in recycling.VALUE_COLS:
        return jsonify(error="指標必須是 value1 到 value5"), 400
    try:
        if city not in recycling.get_cities():
            return jsonify(error="找不到這個縣市"), 400
        return jsonify(recycling.predict_one(city, value))
    except Exception as exc:
        return jsonify(error=f"預測失敗：{exc}"), 500


@app.post("/api/garbage")
def api_garbage():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify(error="請選擇一張圖片"), 400
    try:
        return jsonify(results=garbage.predict_image(file.stream))
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 500
    except Exception:
        return jsonify(error="無法讀取這個檔案，請換一張 JPG、PNG 或 WebP 圖片"), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="圖片超過 8 MB，請壓縮後再上傳"), 413


if __name__ == "__main__":
    app.run(debug=True)