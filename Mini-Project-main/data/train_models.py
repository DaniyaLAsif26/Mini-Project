# ------------------------------------------------------------
# train_models.py
# Train and save regression models to predict EV battery health
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import os, json, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# 1️⃣ Load Dataset
# ------------------------------------------------------------
DATA_PATH = "../ev_battery_health_data.csv"   # Path to your dataset
df = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded successfully. Shape:", df.shape)

# Define target column
TARGET = "battery_health_%"
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in dataset.")

# Drop rows with missing target or features
df = df.dropna(subset=[TARGET])
df = df.dropna(axis=0)

# Split into features and target
X = df.drop(columns=[TARGET])
y = df[TARGET].values

# Identify numeric and categorical columns
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

print("Numeric features:", num_cols)
print("Categorical features:", cat_cols if cat_cols else "None")

# ------------------------------------------------------------
# 2️⃣ Train/Test Split
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# 3️⃣ Preprocessing
# ------------------------------------------------------------
numeric_transformer = StandardScaler()

if cat_cols:
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols)
        ],
        remainder="drop"
    )
else:
    preprocessor = ColumnTransformer(transformers=[("num", numeric_transformer, num_cols)])

# ------------------------------------------------------------
# 4️⃣ Define Models
# ------------------------------------------------------------
models = {
    "LinearRegression": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]),
    "RandomForest": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
    ]),
    "GradientBoosting": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(n_estimators=100, random_state=42))
    ]),
    "SVR": Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", SVR())
    ]),
}

# ------------------------------------------------------------
# 5️⃣ Train, Evaluate, and Save Models
# ------------------------------------------------------------
OUTPUT_DIR = Path("../models")
OUTPUT_DIR.mkdir(exist_ok=True)

metrics = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    r2 = r2_score(y_test, y_pred)

    metrics[name] = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4)
    }

    joblib.dump(model, OUTPUT_DIR / f"{name}.joblib")
    print(f"✅ {name} saved. MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")

# ------------------------------------------------------------
# 6️⃣ Save Metrics
# ------------------------------------------------------------
with open("../metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n📊 Model Performance Metrics:")
print(json.dumps(metrics, indent=4))

# ------------------------------------------------------------
# 7️⃣ Save a sample input CSV for Flask form generation
# ------------------------------------------------------------
sample_features = X_train.iloc[:1]
sample_features.to_csv("../sample_features.csv", index=False)
print("\n💾 Sample features saved for Flask app form.")
