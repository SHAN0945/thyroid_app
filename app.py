from flask import Flask, render_template, request
import numpy as np
import joblib

from fuzzy_logic import get_fuzzy_result, get_borderline_status

app = Flask(__name__)

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def prepare_input(sex, pregnant, tumor, on_thyroxine, tsh, t3):
    return np.array([[sex, pregnant, tumor, on_thyroxine, tsh, t3]], dtype=float)


# def decode_prediction(pred):
#     label_map = {
#         0: "euthyroid",
#         1: "hypothyroid",
#         2: "hyperthyroid"
#     }
#     return label_map.get(int(pred), str(pred))
def decode_prediction(pred):
    # If model already returns string labels
    if isinstance(pred, str):
        return pred

    # If model returns numpy string type
    if hasattr(pred, "item"):
        pred = pred.item()
        if isinstance(pred, str):
            return pred

    # Fallback for numeric labels
    label_map = {
        0: "euthyroid",
        1: "hypothyroid",
        2: "hyperthyroid"
    }
    return label_map.get(int(pred), str(pred))

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        sex = int(request.form["sex"])
        pregnant = int(request.form["pregnant"])
        tumor = int(request.form["tumor"])
        on_thyroxine = int(request.form["on_thyroxine"])
        tsh = float(request.form["tsh"])
        t3 = float(request.form["t3"])

        X = prepare_input(sex, pregnant, tumor, on_thyroxine, tsh, t3)
        X_scaled = scaler.transform(X)

        pred_encoded = model.predict(X_scaled)[0]
        probs = model.predict_proba(X_scaled)[0]

        confidence = float(np.max(probs))
        sorted_probs = np.sort(probs)
        second_best = float(sorted_probs[-2]) if len(sorted_probs) > 1 else 0.0
        probability_gap = confidence - second_best

        prediction_label = decode_prediction(pred_encoded)

        fuzzy_label, fuzzy_score = get_fuzzy_result(tsh, t3)

        borderline = get_borderline_status(
            prediction_label=prediction_label,
            fuzzy_label=fuzzy_label,
            confidence=confidence,
            probability_gap=probability_gap
        )

        return render_template(
            "index.html",
            prediction=prediction_label,
            confidence=round(confidence * 100, 2),
            probability_gap=round(probability_gap, 4),
            fuzzy_label=fuzzy_label,
            fuzzy_score=round(fuzzy_score, 2),
            borderline="Yes" if borderline else "No",
            sex=sex,
            pregnant=pregnant,
            tumor=tumor,
            on_thyroxine=on_thyroxine,
            tsh=tsh,
            t3=t3
        )

    except Exception as e:
        return render_template("index.html", error=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)