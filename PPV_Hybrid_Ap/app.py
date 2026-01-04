from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("ppv_model.pkl")


def classify_ppv(ppv: float):
    """
    Classify PPV value into category + suggestion.
    You can change the ranges and text to match your project report.
    """
    if ppv < 5:
        return (
            "Very Low",
            "Vibration level is very low. Safe for all types of construction and normal activities.",
            "safe",
        )
    elif ppv < 10:
        return (
            "Low",
            "Vibration level is low. Generally safe for residential and commercial buildings.",
            "ok",
        )
    elif ppv < 20:
        return (
            "Moderate",
            "Moderate vibration. Recommended only for industrial / non-sensitive structures with monitoring.",
            "warning",
        )
    else:
        return (
            "High",
            "Vibration level is high. Not recommended for construction near sensitive structures.",
            "danger",
        )


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    category_name = None
    category_text = None
    category_tag = None

    if request.method == "POST":
        try:
            burden = float(request.form["burden"])
            stemming = float(request.form["stemming"])
            spacing = float(request.form["spacing"])
            hole_nos = float(request.form["hole_nos"])
            explosive = float(request.form["explosive"])
            total_drill = float(request.form["total_drill"])
            seis_dist = float(request.form["seis_dist"])

            X = np.array(
                [[burden, stemming, spacing, hole_nos, explosive, total_drill, seis_dist]]
            )
            ppv_pred = float(model.predict(X)[0])
            prediction = round(ppv_pred, 2)

            category_name, category_text, category_tag = classify_ppv(prediction)

        except ValueError:
            prediction = None
            category_name = "Input Error"
            category_text = "Please enter only numeric values in all fields."
            category_tag = "danger"

    return render_template(
        "index.html",
        prediction=prediction,
        category_name=category_name,
        category_text=category_text,
        category_tag=category_tag,
    )


if __name__ == "__main__":
    app.run(debug=True)
