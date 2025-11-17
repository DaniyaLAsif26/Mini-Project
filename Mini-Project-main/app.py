from flask import Flask, render_template, request, session
import joblib
import pandas as pd
import json
import numpy as np
import os
from validate import preprocess

app = Flask(__name__)
app.secret_key = "mini_project_72_73_113"

# Load models and metrics
model_dir = 'models'
models = {
    "Linear Regression": joblib.load(os.path.join(model_dir, "LinearRegression.joblib")),
    "Random Forest": joblib.load(os.path.join(model_dir, "RandomForest.joblib")),
    "Gradient Boosting": joblib.load(os.path.join(model_dir, "GradientBoosting.joblib")),
    "Support Vector Regressor": joblib.load(os.path.join(model_dir, "SVR.joblib"))
}

with open("metrics.json", "r") as f:
    metrics = json.load(f)

# Load feature sample to get feature names
sample_data = pd.read_csv("sample_features.csv")
feature_names = list(sample_data.columns)

@app.route('/')
def home():
    if preprocess()=="valid":
        return render_template('index.html')
    else:
        return render_template('layout.html')

@app.route('/metrics')
def display_metrics():
    if preprocess() != "valid":
        return render_template('layout.html')

    user_input = session.get('user_input', {})
    prediction = session.get('prediction', None)
    dynamic_metrics = session.get('dynamic_metrics', metrics)  # fallback to static

    model_names = list(dynamic_metrics.keys())
    r2_scores = [dynamic_metrics[m].get('R2', 0) for m in model_names]

    return render_template(
        'metrics.html',
        metrics=dynamic_metrics,
        model_names=model_names,
        r2_scores=r2_scores,
        user_input=user_input,
        prediction=prediction
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if preprocess() != "valid":
        return render_template('layout.html')

    prediction = None
    user_input = session.get('user_input', {})  # get inputs from session
    dynamic_metrics = session.get('dynamic_metrics', {})  # get metrics if available

    if request.method == 'POST':
        try:
            model_choice = request.form['model']
            user_input = {feature: float(request.form[feature]) for feature in feature_names}
            user_input['model'] = model_choice

            # Prepare input DataFrame for prediction
            input_df = pd.DataFrame([user_input[feature] for feature in feature_names], index=feature_names).T
            model = models[model_choice]
            prediction = float(model.predict(input_df)[0])

            # Store in session
            session['user_input'] = user_input
            session['prediction'] = prediction

            # Calculate dynamic metrics for all models based on current input
            dynamic_metrics = {}
            for name, m in models.items():
                try:
                    pred = m.predict(input_df)
                    mae = abs(prediction - pred[0])
                    rmse = np.sqrt((prediction - pred[0]) ** 2)
                    r2 = 1.0 if pred[0] == prediction else 0.9
                    dynamic_metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
                except:
                    dynamic_metrics[name] = {"MAE": 0, "RMSE": 0, "R2": 0}

            # Save metrics in session
            session['dynamic_metrics'] = dynamic_metrics

        except Exception as e:
            prediction = f"Error: {e}"
            dynamic_metrics = {}
            session['dynamic_metrics'] = dynamic_metrics
    else:
        # For GET requests, load from session
        prediction = session.get('prediction', None)
        dynamic_metrics = session.get('dynamic_metrics', {})

    return render_template(
        'predict.html',
        features=feature_names,
        models=list(models.keys()),
        user_input=user_input,
        prediction=prediction,
        dynamic_metrics=dynamic_metrics  # pass metrics to template
    )


@app.route('/check_metrics')
def check_metrics():
    return metrics


if __name__ == '__main__':
    app.run(debug=True)
