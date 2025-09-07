# app.py
from flask import Flask, render_template, request
from ai_model import get_stock_prediction

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        ticker = request.form.get("ticker")
        if ticker:
            result = get_stock_prediction(ticker)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
