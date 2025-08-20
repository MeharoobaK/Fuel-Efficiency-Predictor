from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained pipeline
with open("model_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        # Get uploaded CSV file
        file = request.files["file"]
        if not file:
            return "No file uploaded!"

        # Read CSV into DataFrame
        data = pd.read_csv(file)

        # Make predictions
        predictions = model.predict(data)

        # Add predictions as new column
        data["Efficiency_Category_Prediction"] = predictions

        # Convert predictions to HTML table
        result_html = data.to_html(classes="table table-striped", index=False)

        return render_template("result.html", tables=[result_html], titles="Predictions")

if __name__ == "__main__":
    app.run(debug=True)
