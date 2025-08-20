import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load dataset
train = pd.read_csv("Train.csv")

# ✅ Change target column name to your dataset's target (example: "Mileage" or "MPG")
target_column = "fuel_efficiency_kmpl"   # 🔴 Replace with actual target column name
X = train.drop(columns=[target_column])
y = train[target_column]

# Identify categorical and numeric columns
categorical_cols = X.select_dtypes(include=["object"]).columns
numeric_cols = X.select_dtypes(exclude=["object"]).columns

# Preprocessor: scale numeric + one-hot encode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# Pipeline with preprocessing + RandomForest
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
pipeline.fit(X_train, y_train)

# Save model to pickle
with open("model_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model trained successfully and saved as model_pipeline.pkl")
