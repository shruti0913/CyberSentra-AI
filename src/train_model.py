
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import joblib

# Paths
DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train_df = pd.read_csv(DATA_DIR / "UNSW_NB15_training-set.csv")
test_df = pd.read_csv(DATA_DIR / "UNSW_NB15_testing-set.csv")

# Target and features
target = "label"
drop_cols = ["label", "attack_cat", "id"]

X_train = train_df.drop(columns=drop_cols)
y_train = train_df[target]

X_test = test_df.drop(columns=drop_cols)
y_test = test_df[target]

# Identify categorical and numerical columns
categorical_cols = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_cols = X_train.select_dtypes(
    exclude=["object"]
).columns.tolist()

# Preprocess features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numerical_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols,
        ),
    ]
)

# Build model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
    ),
])

# Train
print("Training CyberSentra AI model...")
model.fit(X_train, y_train)

# Evaluate on separate testing dataset
predictions = model.predict(X_test)

print("\n===== MODEL RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Attack"],
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
model_path = MODEL_DIR / "cybersentra_model.joblib"
joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")
