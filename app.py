from pathlib import Path

from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"
model = joblib.load(MODEL_PATH)


def get_prediction_category(prediction):
    if prediction >= 16:
        return "Excellent"
    if prediction >= 12:
        return "Good"
    if prediction >= 10:
        return "Average"
    return "Needs Improvement"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        studytime = int(request.form["studytime"])
        failures = int(request.form["failures"])
        absences = int(request.form["absences"])
        G1 = float(request.form["G1"])
        G2 = float(request.form["G2"])
    except (KeyError, TypeError, ValueError):
        return render_template(
            "index.html",
            error="Please enter valid values for every field.",
        ), 400

    if not 1 <= studytime <= 4:
        error = "Weekly study time must be between 1 and 4."
    elif not 0 <= failures <= 20:
        error = "Past failures must be between 0 and 20."
    elif not 0 <= absences <= 93:
        error = "Absences must be between 0 and 93."
    elif not 0 <= G1 <= 20 or not 0 <= G2 <= 20:
        error = "Grades G1 and G2 must be between 0 and 20."
    else:
        error = None

    if error:
        return render_template("index.html", error=error), 400

    input_data = pd.DataFrame(
        [[studytime, failures, absences, G1, G2]],
        columns=["studytime", "failures", "absences", "G1", "G2"]
    )

    prediction = round(float(model.predict(input_data)[0]), 2)
    prediction = max(0.0, min(20.0, prediction))
    result = get_prediction_category(prediction)

    return render_template(
        "result.html",
        prediction=prediction,
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)