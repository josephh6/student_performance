from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load reduced models + reduced scaler
reg_model = joblib.load(os.path.join(BASE_DIR, "math_regression_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "feature_scaler.pkl"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # ✅ TOP 8 feature list MUST match training order
        feature_names = [
            "Attendance",
            "Hours_Studied",
            "Previous_Scores",
            "Tutoring_Sessions",
            "Parental_Involvement",
            "Access_to_Resources",
            "Physical_Activity",
            "Sleep_Hours"
        ]

        # Check missing
        missing = [f for f in feature_names if f not in data]
        if missing:
            return jsonify({"error": f"Missing features: {missing}"}), 400

        # Build input row in SAME order
        features = np.array([[float(data[f]) for f in feature_names]])

        # Scale using reduced scaler
        features_scaled = scaler.transform(features)

        # predict score
        reg_pred = reg_model.predict(features_scaled)[0]

        # ✅ binary category from predicted score
        category = "Fail" if reg_pred < 60 else "Pass"

        return jsonify({
            "exam_score_prediction": round(float(reg_pred), 2),
            "grade_category": category
        })


    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=False, port=5001)
