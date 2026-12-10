
from flask import Flask, render_template, request, session
import numpy as np
import joblib
import json
import os
from datetime import datetime

app = Flask(__name__)

# Secret key for session management
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "iris-project-development-secret-key"
)

# Load trained model
model = joblib.load("models/iris_model.pkl")

# Load flower class names
class_names = joblib.load("models/class_names.pkl")

# Load evaluation metrics
with open("models/model_metrics.json", "r") as file:
    metrics = json.load(file)

# Flower illustrations (no downloads required)
flower_icons = {
    "setosa": "🌸",
    "versicolor": "🌺",
    "virginica": "🌷"
}


@app.route("/")
def home():

    history = session.get("history", [])

    return render_template(
        "index.html",
        metrics=metrics,
        history=history,
        prediction=None,
        values=None
    )


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Read input measurements
        values = [
            float(request.form["sepal_length"]),
            float(request.form["sepal_width"]),
            float(request.form["petal_length"]),
            float(request.form["petal_width"])
        ]

        # Validate values
        if not np.all(np.isfinite(values)):
            raise ValueError("Invalid measurements")

        if any(value <= 0 or value > 10 for value in values):
            raise ValueError("Measurements must be between 0 and 10")

        # Convert input into NumPy array
        input_data = np.array([values])

        # Predict species
        prediction = model.predict(input_data)[0]

        # Calculate probabilities
        probabilities = model.predict_proba(input_data)[0]

        # Get species name
        result = str(class_names[int(prediction)])

        # Prediction confidence
        confidence = round(
            float(probabilities[int(prediction)]) * 100, 2
        )

        # Prepare probability information
        probability_data = []

        for index, name in enumerate(class_names):

            probability_data.append({
                "name": str(name).title(),
                "probability": round(
                    float(probabilities[index]) * 100, 2
                )
            })

        # Get flower illustration
        flower_icon = flower_icons.get(
            result.lower(), "🌼"
        )

        # Create prediction history record
        record = {
            "species": result.title(),
            "confidence": confidence,
            "date": datetime.now().strftime(
                "%d %b %Y, %I:%M %p"
            ),
            "measurements": [round(v, 2) for v in values]
        }

        # Save latest five predictions in session
        history = session.get("history", [])
        history.insert(0, record)
        session["history"] = history[:5]

        return render_template(
            "index.html",
            prediction=result.title(),
            confidence=confidence,
            probabilities=probability_data,
            flower_icon=flower_icon,
            metrics=metrics,
            history=session["history"],
            values=values,
            error=None
        )

    except (ValueError, TypeError, KeyError):

        return render_template(
            "index.html",
            prediction=None,
            metrics=metrics,
            history=session.get("history", []),
            values=None,
            error="Please enter valid measurements between 0 and 10 cm."
        )


@app.route("/clear-history", methods=["POST"])
def clear_history():

    session["history"] = []

    return render_template(
        "index.html",
        metrics=metrics,
        history=[],
        prediction=None,
        values=None
    )


if __name__ == "__main__":
    app.run(debug=True)
