from flask import Flask, render_template, request
import pandas as pd

from predict import predict_credit

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        form_data = request.form.to_dict()

        # Remove accidental spaces
        for key in form_data:
            if isinstance(form_data[key], str):
                form_data[key] = form_data[key].strip()

        numeric_columns = [
            "Cdur",
            "Camt",
            "InRate",
            "age",
            "NumCred",
            "Ndepend"
        ]

        for col in numeric_columns:
            form_data[col] = int(form_data[col])

        df = pd.DataFrame([form_data])

        prediction, probability = predict_credit(df)

        return render_template(
            "result.html",
            prediction=prediction,
            probability=round(probability * 100, 2)
        )

    return render_template("predict.html")


if __name__ == "__main__":
    app.run(debug=True)